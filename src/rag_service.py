"""Notebook-independent orchestration for retrieval-augmented legal answers."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .generator import LegalAnswerGenerator
from .query_parser import parse_query
from .retriever import LegalRetriever
from .schemas import Citation, Response, Trace


_CITATION_RE = re.compile(r"\[(\d+)\]")
_MAX_EXCERPT_CHARS = 700
_NO_CONTEXT_ANSWER = (
    "Mình chưa tìm thấy đoạn văn bản pháp luật phù hợp trong kho dữ liệu hiện có "
    "để trả lời câu hỏi này."
)


class LegalRAGService:
    """Run query parsing, hybrid retrieval, reranking and cited answer generation."""

    def __init__(
        self,
        retriever: LegalRetriever,
        generator: LegalAnswerGenerator,
        *,
        max_new_tokens: int = 150,
        repetition_penalty: float = 1.05,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "LegalRAGService":
        root = Path(__file__).resolve().parents[1]
        config_file = Path(config_path) if config_path else Path("configs/config.yaml")
        if not config_file.is_absolute():
            config_file = root / config_file
        with config_file.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        models = config["models"]
        generation = config.get("generation", {})
        retriever = LegalRetriever.from_config(config_file)
        generator = LegalAnswerGenerator(
            model_name=models["llm"],
            preferred_device=models.get("device", "cuda"),
            use_fp16=models.get("use_fp16", True),
            load_in_4bit=models.get("load_in_4bit", True),
        )
        return cls(
            retriever,
            generator,
            max_new_tokens=generation.get("max_new_tokens", 150),
            repetition_penalty=generation.get("repetition_penalty", 1.05),
        )

    @staticmethod
    def _excerpt(chunk: Dict[str, Any]) -> str:
        text = str(chunk.get("contextual_text") or "").strip()
        if text.startswith("[") and "\n" in text:
            text = text.split("\n", 1)[1].strip()
        if len(text) > _MAX_EXCERPT_CHARS:
            return text[:_MAX_EXCERPT_CHARS].rstrip() + "…"
        return text

    @staticmethod
    def _citation_checks(answer: str, citations: Dict[str, Citation]) -> tuple[list[str], list[str]]:
        used = set(_CITATION_RE.findall(answer))
        available = set(citations)
        return sorted(used - available, key=int), sorted(available - used, key=int)

    def answer(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        *,
        use_query_parser: bool = True,
    ) -> Dict[str, Any]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        trace = Trace()
        started = time.perf_counter()
        query_info = parse_query(query)
        trace.parse_ms = (time.perf_counter() - started) * 1000

        retrieval_info = query_info
        if not use_query_parser:
            retrieval_info = {
                "doc_ref": None,
                "article": None,
                "clause": None,
                "point": None,
                "detail_level": "general",
                "clean_query": query,
                "matched": False,
            }

        started = time.perf_counter()
        candidates = self.retriever.retrieve_candidates(
            query, k=top_k, mode=mode, query_info=retrieval_info
        )
        trace.retrieve_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        ranked = self.retriever.rerank_candidates(query, candidates, k=top_k)
        ranked = self.retriever.attach_manifest_metadata(ranked)
        trace.rerank_ms = (time.perf_counter() - started) * 1000

        citations: Dict[str, Citation] = {}
        for index, chunk in enumerate(ranked, start=1):
            doc_ref = chunk.get("doc_ref")
            article = chunk.get("article")
            clause = chunk.get("clause")
            if chunk.get("exact_match"):
                article = query_info.get("article") or article
                clause = query_info.get("clause") or clause
            citations[str(index)] = Citation(
                doc_ref=doc_ref,
                article=article,
                clause=clause,
                chunk_id=str(chunk["chunk_id"]),
                doc_hash=chunk.get("doc_hash"),
                chunk_hash=chunk.get("chunk_hash"),
                validity_status=chunk.get("validity_status"),
                excerpt=self._excerpt(chunk),
                score=chunk.get("score"),
            )

        started = time.perf_counter()
        if ranked:
            answer_text = self.generator.generate(
                query,
                ranked,
                max_new_tokens=self.max_new_tokens,
                repetition_penalty=self.repetition_penalty,
            )
        else:
            answer_text = _NO_CONTEXT_ANSWER
        trace.generate_ms = (time.perf_counter() - started) * 1000

        missing, unused = self._citation_checks(answer_text, citations)
        response = Response(
            answer=answer_text,
            citations=citations,
            query_info=query_info,
            trace=trace,
            missing_citations=missing,
            unused_citations=unused,
        )
        return response.to_dict()

    def answer_json(self, query: str, top_k: int = 5, mode: str = "hybrid", *, indent: Optional[int] = 2) -> str:
        """Return a JSON string for command-line or API callers."""
        import json

        return json.dumps(self.answer(query, top_k=top_k, mode=mode), ensure_ascii=False, indent=indent)

    def unload(self) -> None:
        self.retriever.unload()
        self.generator.unload()
