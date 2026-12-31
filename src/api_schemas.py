"""Pydantic schemas for the HTTP API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=10_000, description="Vietnamese legal question")
    top_k: int = Field(default=5, ge=1, le=25)
    mode: Literal["hybrid"] = "hybrid"
    stream: bool = False

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value:
            raise ValueError("query must not be blank")
        return value


class CitationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_ref: str | None = None
    article: str | None = None
    clause: str | None = None
    chunk_id: str
    doc_hash: str | None = None
    chunk_hash: str | None = None
    validity_status: str | None = None
    excerpt: str
    score: float | None = None


class QueryResponse(BaseModel):
    """Stable JSON response. ``latency_ms`` is service time, excluding network I/O."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: dict[str, CitationResponse]
    query_info: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service_loaded: bool
    model_load_count: int
    loaded_at: str

