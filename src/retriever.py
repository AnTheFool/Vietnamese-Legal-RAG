import gc
import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, List

import bm25s
import faiss
import numpy as np
import pandas as pd
import torch
from langchain_huggingface import HuggingFaceEmbeddings
import yaml

from .query_parser import ParsedQuery, parse_query, retrieval_query
from .reranker import LegalReranker


_DOC_CODE_RE = re.compile(
    r"\d{1,4}(?:-[\w]+)?/\d{4}/[\w]+(?:-[\w]+)*"
    r"|\d{1,4}(?:-[\w]+)?/[\w]+(?:-[\w]+)*",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"(?im)^\s*Điều\s+(\d+[a-zđ]?)(?!\w)")
_ARTICLE_ANY_RE = re.compile(r"(?i)(?<!\w)Điều\s+(\d+[a-zđ]?)(?!\w)")
_CLAUSE_RE = re.compile(r"(?i)(?<!\w)Khoản\s+(\d+)(?!\w)")
_POINT_RE = re.compile(r"(?i)(?<!\w)Điểm\s+([a-zđ])(?:\s*\(([ivxlcdm]+)\))?(?!\w)")
_NUMBERED_CLAUSE_RE = re.compile(r"(?m)^\s*(?!(?:Điều|Chương|Mục)\b)(\d{1,3})[.)]\s+")
_LETTER_POINT_RE = re.compile(r"(?m)^\s*([a-zđ])[./)]\s+")


def _normalized_reference(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _point_value(match: re.Match[str]) -> str:
    value = match.group(1).casefold()
    subpoint = match.group(2) if match.lastindex and match.lastindex >= 2 else None
    if subpoint:
        value += f"({subpoint.casefold()})"
    return value


def _chunk_location(contextual_text: str) -> Dict[str, str | None]:
    text = contextual_text or ""
    if text.startswith("[") and "\n" in text:
        text = text.split("\n", 1)[1]
    article_match = _ARTICLE_RE.search(text) or _ARTICLE_ANY_RE.search(text[:1500])
    clause_match = _CLAUSE_RE.search(text[:2000])
    if not clause_match:
        clause_match = _NUMBERED_CLAUSE_RE.search(text[:2000])
    point_match = _POINT_RE.search(text[:2000])
    if not point_match:
        point_match = _LETTER_POINT_RE.search(text[:2000])
    return {
        "article": article_match.group(1).casefold() if article_match else None,
        "clause": clause_match.group(1) if clause_match else None,
        "point": _point_value(point_match) if point_match else None,
    }


def _read_faiss_index(index_path: Path) -> faiss.Index:
    """Read FAISS normally, with a Unicode-path fallback for Windows builds."""
    try:
        return faiss.read_index(str(index_path))
    except RuntimeError:
        if not index_path.is_file():
            raise
        # Some Windows FAISS wheels pass a UTF-8 path to narrow-character fopen.
        # Python can open the Unicode path, so deserialize the bytes as a fallback.
        index_bytes = np.fromfile(str(index_path), dtype=np.uint8)
        return faiss.deserialize_index(index_bytes)


class HybridLegalRetriever:
    def __init__(
        self,
        chunks_file: str,
        faiss_dir: str,
        bm25_dir: str,
        embedding_model_name: str = "intfloat/multilingual-e5-base",
        preferred_device: str = "cuda",
        use_fp16: bool = True,
        rrf_k: int = 60,
    ):
        self.rrf_k = rrf_k

        # Chỉ đọc đúng các cột cần thiết để tiết kiệm RAM tối đa
        needed_cols = [
            "chunk_id",
            "doc_id",
            "so_hieu",
            "loai_van_ban",
            "linh_vuc_nganh",
            "tinh_trang",
            "contextual_text",
        ]
        self.df_chunks = pd.read_parquet(chunks_file, columns=needed_cols)

        device = "cuda" if (preferred_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        if device == "cuda" and use_fp16:
            self.embeddings._client.half()
            self.embeddings._client.max_seq_length = 512

        # Đọc trực tiếp file C++ index.faiss (bỏ qua index.pkl gây tràn RAM)
        faiss_index_path = str(Path(faiss_dir) / "index.faiss")
        self.index = _read_faiss_index(Path(faiss_index_path))
        self.bm25_retriever = bm25s.BM25.load(bm25_dir, load_corpus=False)

    def retrieve(
        self,
        query: str,
        top_k_dense: int = 25,
        top_k_bm25: int = 25,
        top_k_out: int = 25,
        parse_references: bool = True,
    ) -> List[Dict]:
        """Truy xuất ứng viên từ cả FAISS và BM25S, sau đó hợp nhất bằng RRF."""
        rrf_scores: Dict[int, float] = {}
        search_query = retrieval_query(query) if parse_references else query

        # 1. Dense Retrieval (FAISS)
        q_vec = np.array([self.embeddings.embed_query(search_query)], dtype=np.float32)
        _, dense_indices = self.index.search(q_vec, top_k_dense)
        for rank, row_idx in enumerate(dense_indices[0], start=1):
            idx = int(row_idx)
            if idx >= 0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 2. Sparse Lexical Retrieval (BM25S)
        query_tokens = bm25s.tokenize([search_query], stopwords=None, show_progress=False)
        bm25_indices, _ = self.bm25_retriever.retrieve(
            query_tokens, k=top_k_bm25, show_progress=False
        )
        for rank, row_idx in enumerate(bm25_indices[0], start=1):
            idx = int(row_idx)
            if idx >= 0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 3. Lấy top ứng viên theo điểm RRF
        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k_out]
        results = []
        for idx in sorted_indices:
            item = self.df_chunks.iloc[idx].to_dict()
            item["rrf_score"] = rrf_scores[idx]
            results.append(item)
        return results

    def unload(self) -> None:
        """Giải phóng RAM/VRAM sau khi hoàn tất bước truy xuất."""
        del self.index, self.embeddings, self.bm25_retriever, self.df_chunks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LegalRetriever:
    """Hybrid RRF retrieval, exact legal-reference preference, reranking and metadata."""

    def __init__(
        self,
        hybrid: HybridLegalRetriever,
        reranker: LegalReranker,
        manifest_file: str | Path,
        *,
        top_k_dense: int = 25,
        top_k_bm25: int = 25,
        candidate_k: int = 25,
    ) -> None:
        self.hybrid = hybrid
        self.reranker = reranker
        self.manifest_file = Path(manifest_file)
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25
        self.candidate_k = candidate_k
        if not self.manifest_file.is_file():
            raise FileNotFoundError(f"Manifest SQLite not found: {self.manifest_file}")

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "LegalRetriever":
        root = Path(__file__).resolve().parents[1]
        config_file = Path(config_path) if config_path else Path("configs/config.yaml")
        if not config_file.is_absolute():
            config_file = root / config_file
        with config_file.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        paths = config["paths"]
        models = config["models"]
        retrieval = config.get("retrieval", {})

        def project_path(key: str) -> Path:
            path = Path(paths[key])
            return path if path.is_absolute() else root / path

        hybrid = HybridLegalRetriever(
            chunks_file=str(project_path("chunks_file")),
            faiss_dir=str(project_path("faiss_dir")),
            bm25_dir=str(project_path("bm25_dir")),
            embedding_model_name=models["retrieval_embedding"],
            preferred_device=models.get("device", "cuda"),
            use_fp16=models.get("use_fp16", True),
            rrf_k=retrieval.get("rrf_k", 60),
        )
        reranker = LegalReranker(
            model_name=models["reranker"],
            preferred_device=models.get("device", "cuda"),
            use_fp16=models.get("use_fp16", True),
        )
        return cls(
            hybrid,
            reranker,
            project_path("manifest_file"),
            top_k_dense=retrieval.get("top_k_dense", 25),
            top_k_bm25=retrieval.get("top_k_bm25", 25),
            candidate_k=retrieval.get("top_k_rerank", 25),
        )

    @staticmethod
    def _matches_reference(chunk: Dict, query_info: ParsedQuery) -> bool:
        requested = any(
            query_info.get(field)
            for field in ("doc_ref", "article", "clause", "point")
        )
        if not requested:
            return False

        doc_ref = query_info.get("doc_ref")
        if doc_ref:
            match = _DOC_CODE_RE.search(doc_ref)
            expected_ref = match.group(0) if match else doc_ref
            actual_ref = str(chunk.get("so_hieu") or "")
            if _normalized_reference(expected_ref) not in _normalized_reference(actual_ref):
                return False

        text = str(chunk.get("contextual_text") or "")
        if text.startswith("[") and "\n" in text:
            text = text.split("\n", 1)[1]
        article_values = {
            match.group(1).casefold()
            for match in _ARTICLE_ANY_RE.finditer(text[:4000])
        }
        clause_values = {
            match.group(1)
            for match in _CLAUSE_RE.finditer(text[:4000])
        }
        clause_values.update(match.group(1) for match in _NUMBERED_CLAUSE_RE.finditer(text[:4000]))
        point_values = set()
        for match in _POINT_RE.finditer(text[:4000]):
            point_values.add(_point_value(match))
        point_values.update(match.group(1).casefold() for match in _LETTER_POINT_RE.finditer(text[:4000]))

        if query_info.get("article") and query_info["article"] not in article_values:
            return False
        if query_info.get("clause") and query_info["clause"] not in clause_values:
            return False
        if query_info.get("point") and query_info["point"] not in point_values:
            return False
        return True

    def retrieve_candidates(
        self,
        query: str,
        *,
        k: int = 5,
        mode: str = "hybrid",
        query_info: ParsedQuery | None = None,
    ) -> List[Dict]:
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode != "hybrid":
            raise ValueError("Only mode='hybrid' is currently supported")
        parsed = query_info or parse_query(query)
        has_reference = any(
            parsed.get(field) for field in ("doc_ref", "article", "clause", "point")
        )
        pool_size = max(self.candidate_k, k)
        candidates = self.hybrid.retrieve(
            query,
            top_k_dense=self.top_k_dense,
            top_k_bm25=self.top_k_bm25,
            top_k_out=pool_size,
            parse_references=has_reference,
        )

        if has_reference:
            exact = [candidate for candidate in candidates if self._matches_reference(candidate, parsed)]
            if exact:
                exact_ids = {candidate["chunk_id"] for candidate in exact}
                candidates = exact + [
                    candidate
                    for candidate in candidates
                    if candidate["chunk_id"] not in exact_ids
                ]
                for candidate in candidates:
                    candidate["exact_match"] = candidate["chunk_id"] in exact_ids
            else:
                # No citation-aligned hit: retry the original, unmodified hybrid query.
                candidates = self.hybrid.retrieve(
                    query,
                    top_k_dense=self.top_k_dense,
                    top_k_bm25=self.top_k_bm25,
                    top_k_out=pool_size,
                    parse_references=False,
                )
                # The raw-query fallback can surface an exact citation that was
                # absent from the cleaned-query pool. Prefer it when present;
                # otherwise preserve the original fallback order for recall.
                exact = [candidate for candidate in candidates if self._matches_reference(candidate, parsed)]
                exact_ids = {candidate["chunk_id"] for candidate in exact}
                if exact:
                    candidates = exact + [
                        candidate
                        for candidate in candidates
                        if candidate["chunk_id"] not in exact_ids
                    ]
                for candidate in candidates:
                    candidate["exact_match"] = candidate["chunk_id"] in exact_ids
        else:
            for candidate in candidates:
                candidate["exact_match"] = False
        return candidates

    def rerank_candidates(self, query: str, candidates: List[Dict], *, k: int = 5) -> List[Dict]:
        if k < 1:
            raise ValueError("k must be at least 1")
        if not candidates:
            return []
        ranked = self.reranker.rerank(
            query,
            candidates,
            top_k_final=len(candidates),
            reorder_lost_in_middle=False,
        )
        ranked.sort(
            key=lambda item: (
                bool(item.get("exact_match")),
                float(item.get("rerank_score", item.get("rrf_score", 0.0))),
            ),
            reverse=True,
        )
        for item in ranked:
            item["score"] = float(item.get("rerank_score", item.get("rrf_score", 0.0)))
        return ranked[:k]

    def attach_manifest_metadata(self, chunks: List[Dict]) -> List[Dict]:
        if not chunks:
            return []
        chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
        placeholders = ",".join("?" for _ in chunk_ids)
        connection = sqlite3.connect(str(self.manifest_file))
        try:
            rows = connection.execute(
                "SELECT c.chunk_id, c.chunk_hash, d.doc_hash, d.status, "
                "d.issued_date, d.effective_date, d.metadata_json "
                "FROM chunks c JOIN documents d USING (doc_id) "
                f"WHERE c.chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        finally:
            connection.close()
        manifest_by_id = {
            row[0]: {
                "chunk_hash": row[1],
                "doc_hash": row[2],
                "validity_status": row[3],
                "issued_date": row[4],
                "effective_date": row[5],
                "document_metadata": json.loads(row[6]),
            }
            for row in rows
        }

        enriched = []
        for original in chunks:
            chunk = dict(original)
            chunk.update(manifest_by_id.get(str(chunk["chunk_id"]), {}))
            chunk.update(_chunk_location(str(chunk.get("contextual_text") or "")))
            so_hieu = str(chunk.get("so_hieu") or "").strip()
            loai = str(chunk.get("loai_van_ban") or "").strip()
            chunk["doc_ref"] = (
                f"{loai} {so_hieu}".strip()
                if loai and so_hieu and loai.casefold() not in so_hieu.casefold()
                else (so_hieu or None)
            )
            enriched.append(chunk)
        return enriched

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid") -> List[Dict]:
        """Standalone convenience API returning reranked, manifest-enriched chunks."""
        query_info = parse_query(query)
        candidates = self.retrieve_candidates(query, k=k, mode=mode, query_info=query_info)
        ranked = self.rerank_candidates(query, candidates, k=k)
        return self.attach_manifest_metadata(ranked)

    def unload(self) -> None:
        self.hybrid.unload()
        self.reranker.unload()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Retrieve and rerank legal chunks")
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", default="hybrid", choices=("hybrid",))
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    retriever = LegalRetriever.from_config(args.config)
    try:
        print(json.dumps(retriever.retrieve(args.query, k=args.k, mode=args.mode), ensure_ascii=False, indent=2))
    finally:
        retriever.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
