"""Parse explicit Vietnamese legal references from a user query.

The parser only removes the first recognized document/article/clause/point
reference. When no supported reference is found, ``clean_query`` is returned
byte-for-byte as supplied so callers can preserve the existing retrieval path.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional, TypedDict


class ParsedQuery(TypedDict):
    doc_ref: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    point: Optional[str]
    detail_level: str
    clean_query: str
    matched: bool


_LEGAL_KIND = (
    r"(?:Nghị\s+định|Nghị\s+quyết|Thông\s+tư|Quyết\s+định|"
    r"Pháp\s+lệnh|Văn\s+bản\s+hợp\s+nhất|Luật|NĐ|NQ|TT|QĐ|VBHN)"
)
_DOC_CODE = (
    r"\d{1,4}(?:-[\w]+)?/\d{4}/[\w]+(?:-[\w]+)*"
    r"|\d{1,4}(?:-[\w]+)?/[\w]+(?:-[\w]+)*"
)
_DOC_REF_RE = re.compile(
    rf"(?<![\w/])(?:(?:{_LEGAL_KIND})\s+(?:số\s*)?)?(?:{_DOC_CODE})(?![\w/-])",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"(?<!\w)điều\s+(\d+[a-zđ]?)(?!\w)", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"(?<!\w)khoản\s+(\d+)(?!\w)", re.IGNORECASE)
_POINT_RE = re.compile(
    r"(?<!\w)điểm\s+([a-zđ])(?:\s*\(([ivxlcdm]+)\))?(?!\w)",
    re.IGNORECASE,
)
_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")
_ORPHAN_CONNECTOR_RE = re.compile(
    r"(?i)\btheo\s+tại\b|\b(?:theo|tại|căn cứ)\s*(?=[,;:])"
)
_DUPLICATE_PUNCT_RE = re.compile(r"\s*([,;:])(?:\s*[,;:])+\s*")


def _detail_level(doc_ref: Optional[str], article: Optional[str], clause: Optional[str], point: Optional[str]) -> str:
    if point is not None:
        return "point"
    if clause is not None:
        return "clause"
    if article is not None:
        return "article"
    if doc_ref is not None:
        return "document"
    return "general"


def parse_query(query: str) -> ParsedQuery:
    """Extract a legal citation and return the remaining natural-language query.

    ``article``, ``clause`` and ``point`` contain their identifiers (for
    example ``"74"``, ``"3"`` and ``"a"``). ``point`` preserves a nested
    subpoint as ``"b(iv)"`` when written that way. ``detail_level`` is one of
    ``general``, ``document``, ``article``, ``clause`` or ``point``.

    If no regex matches, the original query is returned unchanged in
    ``clean_query``. This makes the no-match path a direct fallback to the
    existing hybrid retrieval behavior.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    normalized = unicodedata.normalize("NFC", query)
    doc_match = _DOC_REF_RE.search(normalized)
    article_match = _ARTICLE_RE.search(normalized)
    clause_match = _CLAUSE_RE.search(normalized)
    point_match = _POINT_RE.search(normalized)

    doc_ref = doc_match.group(0).strip() if doc_match else None
    article = article_match.group(1).casefold() if article_match else None
    clause = clause_match.group(1) if clause_match else None
    point = None
    if point_match:
        point = point_match.group(1).casefold()
        if point_match.group(2):
            point += f"({point_match.group(2).casefold()})"

    matches = [match for match in (doc_match, article_match, clause_match, point_match) if match]
    if not matches:
        return {
            "doc_ref": None,
            "article": None,
            "clause": None,
            "point": None,
            "detail_level": "general",
            "clean_query": query,
            "matched": False,
        }

    clean_query = normalized
    for match in sorted(matches, key=lambda item: item.start(), reverse=True):
        clean_query = clean_query[: match.start()] + " " + clean_query[match.end() :]
    clean_query = _ORPHAN_CONNECTOR_RE.sub(" ", clean_query)
    clean_query = _DUPLICATE_PUNCT_RE.sub(r"\1 ", clean_query)
    clean_query = _SPACE_RE.sub(" ", clean_query).strip()
    clean_query = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", clean_query)
    clean_query = clean_query.lstrip(" ,;:").strip()

    return {
        "doc_ref": doc_ref,
        "article": article,
        "clause": clause,
        "point": point,
        "detail_level": _detail_level(doc_ref, article, clause, point),
        "clean_query": clean_query,
        "matched": True,
    }


def retrieval_query(query: str) -> str:
    """Return the cleaned query for recognized citations, else the input as-is."""
    parsed = parse_query(query)
    if parsed["matched"] and parsed["clean_query"].strip():
        return parsed["clean_query"]
    return query
