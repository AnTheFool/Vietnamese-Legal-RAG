"""Small JSON-serializable response schemas for the legal RAG service."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Citation:
    doc_ref: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    chunk_id: str
    doc_hash: Optional[str]
    chunk_hash: Optional[str]
    validity_status: Optional[str]
    excerpt: str
    score: Optional[float] = None


@dataclass
class Trace:
    parse_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.parse_ms + self.retrieve_ms + self.rerank_ms + self.generate_ms

    def to_dict(self) -> Dict[str, float]:
        return {**asdict(self), "total_ms": self.total_ms}


@dataclass
class Response:
    answer: str
    citations: Dict[str, Citation]
    query_info: Dict[str, Any]
    trace: Trace
    missing_citations: List[str] = field(default_factory=list)
    unused_citations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": {
                key: asdict(citation) for key, citation in self.citations.items()
            },
            "query_info": self.query_info,
            "trace": self.trace.to_dict(),
            "missing_citations": self.missing_citations,
            "unused_citations": self.unused_citations,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
