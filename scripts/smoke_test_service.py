"""Run three real service queries and print their JSON responses."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.query_parser import parse_query  # noqa: E402
from src.rag_service import LegalRAGService  # noqa: E402
from src.retriever import LegalRetriever  # noqa: E402


SMOKE_QUERIES = (
    (
        "specific_reference",
        "Theo Luật 45/2019/QH14, Điều 2 khoản 1, người lao động nào thuộc đối tượng áp dụng?",
    ),
    (
        "natural_language",
        "Người lao động nước ngoài làm việc tại Việt Nam có thuộc đối tượng áp dụng của Bộ luật Lao động không?",
    ),
    (
        "out_of_scope",
        "Quy định pháp luật Việt Nam về thuế cho cư dân trên Sao Hỏa là gì?",
    ),
)


class _StubHybrid:
    """Offline candidate provider used to validate service wiring without model weights."""

    def __init__(self, chunks_file: Path) -> None:
        self.df_chunks = pd.read_parquet(
            chunks_file,
            columns=[
                "chunk_id",
                "doc_id",
                "so_hieu",
                "loai_van_ban",
                "linh_vuc_nganh",
                "tinh_trang",
                "contextual_text",
            ],
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k_dense: int,
        top_k_bm25: int,
        top_k_out: int,
        parse_references: bool = True,
    ) -> List[Dict]:
        del top_k_dense, top_k_bm25, parse_references
        parsed = parse_query(query)
        rows = self.df_chunks
        if parsed.get("doc_ref"):
            code_match = re.search(r"\d{1,4}(?:-[\w]+)?/[\w]+(?:-[\w]+)*", parsed["doc_ref"])
            if code_match:
                ref = code_match.group(0).casefold()
                rows = rows[
                    rows["so_hieu"].fillna("").astype(str).str.casefold().str.contains(ref, regex=False)
                ]
        return [
            {**row, "rrf_score": 1.0 / (rank + 60)}
            for rank, row in enumerate(rows.head(top_k_out).to_dict(orient="records"), start=1)
        ]

    def unload(self) -> None:
        self.df_chunks = pd.DataFrame()


class _StubReranker:
    def rerank(self, query: str, candidates: List[Dict], *, top_k_final: int, reorder_lost_in_middle: bool) -> List[Dict]:
        del query, reorder_lost_in_middle
        for rank, item in enumerate(candidates, start=1):
            item["rerank_score"] = 1.0 / rank
        return candidates[:top_k_final]

    def unload(self) -> None:
        return None


class _StubGenerator:
    def generate(self, query: str, contexts: List[Dict], **kwargs: object) -> str:
        del kwargs
        if "sao hỏa" in query.casefold():
            return "Kho dữ liệu hiện không có căn cứ phù hợp cho câu hỏi này."
        return "Căn cứ vào các đoạn trích được cung cấp, nội dung được quy định như trên [1]."

    def unload(self) -> None:
        return None


def _offline_service(config_path: str) -> LegalRAGService:
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    paths = config["paths"]

    def project_path(key: str) -> Path:
        path = Path(paths[key])
        return path if path.is_absolute() else PROJECT_ROOT / path

    retrieval = config.get("retrieval", {})
    retriever = LegalRetriever(
        _StubHybrid(project_path("chunks_file")),
        _StubReranker(),
        project_path("manifest_file"),
        top_k_dense=retrieval.get("top_k_dense", 25),
        top_k_bm25=retrieval.get("top_k_bm25", 25),
        candidate_k=retrieval.get("top_k_rerank", 25),
    )
    generation = config.get("generation", {})
    return LegalRAGService(
        retriever,
        _StubGenerator(),
        max_new_tokens=generation.get("max_new_tokens", 150),
        repetition_penalty=generation.get("repetition_penalty", 1.05),
    )


def _real_retrieval_service(config_path: str) -> LegalRAGService:
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    generation = config.get("generation", {})
    return LegalRAGService(
        LegalRetriever.from_config(config_file),
        _StubGenerator(),
        max_new_tokens=generation.get("max_new_tokens", 150),
        repetition_penalty=generation.get("repetition_penalty", 1.05),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--offline-stubs",
        action="store_true",
        help="Validate JSON/service wiring without loading embedding, reranker or LLM weights",
    )
    parser.add_argument(
        "--stub-generator",
        action="store_true",
        help="Run the configured FAISS/BM25/reranker with a stub answer generator",
    )
    args = parser.parse_args()
    if args.offline_stubs and args.stub_generator:
        parser.error("--offline-stubs and --stub-generator cannot be combined")

    service = (
        _offline_service(args.config)
        if args.offline_stubs
        else (
            _real_retrieval_service(args.config)
            if args.stub_generator
            else LegalRAGService.from_config(args.config)
        )
    )
    if args.offline_stubs:
        print("OFFLINE STUB MODE: validates parsing, exact-match path, manifest citations and JSON only.")
    elif args.stub_generator:
        print("REAL RETRIEVER/RERANKER MODE: generator is stubbed; no LLM output is evaluated.")
    failed = False
    try:
        for name, query in SMOKE_QUERIES:
            result = service.answer(query, top_k=args.top_k, mode="hybrid")
            print(f"=== {name} ===")
            print(json.dumps(result, ensure_ascii=False, indent=2))

            expected_keys = {
                "answer",
                "citations",
                "query_info",
                "trace",
                "missing_citations",
                "unused_citations",
            }
            if set(result) != expected_keys:
                raise AssertionError(f"Unexpected response keys for {name}: {set(result)}")
            latency_keys = {"parse_ms", "retrieve_ms", "rerank_ms", "generate_ms", "total_ms"}
            if not latency_keys.issubset(result["trace"]):
                raise AssertionError(f"Trace is missing a latency field for {name}")
            if name == "specific_reference":
                parsed = result["query_info"]
                first_citation = result["citations"].get("1", {})
                if (
                    parsed.get("doc_ref") != "Luật 45/2019/QH14"
                    or parsed.get("article") != "2"
                    or parsed.get("clause") != "1"
                    or first_citation.get("article") != "2"
                    or first_citation.get("clause") != "1"
                ):
                    raise AssertionError("Specific legal reference was not preserved in the top citation")
            if result["missing_citations"]:
                print(f"CITATION CHECK FAIL: dangling references {result['missing_citations']}")
                failed = True
            else:
                print("CITATION CHECK PASS")
            print(
                "citation_count=",
                len(result["citations"]),
                "unused_citations=",
                result["unused_citations"],
                "latency_ms=",
                result["trace"],
            )
    finally:
        service.unload()

    if failed:
        return 1
    if args.offline_stubs:
        print("SMOKE TEST PASS (offline stubs): 3 service queries returned valid JSON.")
    elif args.stub_generator:
        print("SMOKE TEST PASS (real retriever/reranker): 3 queries returned valid JSON.")
    else:
        print("SMOKE TEST PASS: 3 service queries completed with valid citation references.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
