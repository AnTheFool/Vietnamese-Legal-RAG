"""Evaluate retrieval, citation grounding, stale-status exposure, and latency."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_service import LegalRAGService


DOC_CODE_RE = re.compile(
    r"\d{1,4}(?:-[\w]+)?/\d{4}/[\w]+(?:-[\w]+)*"
    r"|\d{1,4}(?:-[\w]+)?/[\w]+(?:-[\w]+)*",
    re.IGNORECASE,
)
CITATION_RE = re.compile(r"\[(\d+)\]")
STALE_STATUS_TERMS = (
    "hết hiệu lực",
    "không còn hiệu lực",
    "bãi bỏ",
    "không còn phù hợp",
    "thay thế",
)


def _canonical_doc_refs(value: Any) -> set[str]:
    text = str(value or "")
    matches = DOC_CODE_RE.findall(text)
    if not matches and text.strip():
        matches = [text.strip()]
    return {re.sub(r"\s+", "", item).casefold() for item in matches if item}


def _read_rss_mib() -> float | None:
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class ProcessMemoryCountersEx(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCountersEx),
                wintypes.DWORD,
            )
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            return counters.WorkingSetSize / (1024 * 1024) if ok else None
        except (AttributeError, OSError):
            return None

    status_file = Path("/proc/self/status")
    if status_file.is_file():
        try:
            text = status_file.read_text(encoding="ascii", errors="ignore")
            match = re.search(r"^VmRSS:\s+(\d+)\s+kB", text, re.MULTILINE)
            if match:
                return int(match.group(1)) / 1024
        except OSError:
            pass

    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    except (ImportError, OSError, ValueError):
        return None


class ProcessMemorySampler:
    """Sample process RSS so model loading and generation peaks are included."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = interval_seconds
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            current = _read_rss_mib()
            if current is not None:
                self.peak_mib = max(self.peak_mib or 0.0, current)
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        self.peak_mib = _read_rss_mib()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _manifest_coverage(config_path: Path) -> dict[str, int | None]:
    try:
        import yaml

        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        manifest = Path(config["paths"]["manifest_file"])
        if not manifest.is_absolute():
            manifest = ROOT / manifest
        with sqlite3.connect(str(manifest)) as connection:
            row = connection.execute(
                "SELECT COUNT(*), "
                "SUM(CASE WHEN status IS NULL OR trim(status) = '' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN effective_date IS NULL OR trim(effective_date) = '' THEN 1 ELSE 0 END) "
                "FROM documents"
            ).fetchone()
        return {
            "documents": int(row[0] or 0),
            "missing_validity_status": int(row[1] or 0),
            "missing_effective_date": int(row[2] or 0),
        }
    except (KeyError, OSError, sqlite3.Error, ValueError):
        return {"documents": None, "missing_validity_status": None, "missing_effective_date": None}


def _is_stale_status(status: Any) -> bool | None:
    value = str(status or "").strip().casefold()
    if not value:
        return None
    if any(term in value for term in STALE_STATUS_TERMS):
        return True
    if "còn hiệu lực" in value:
        return False
    return None


def _load_fixture(path: Path, limit: int | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        fixture = json.load(handle)
    cases = fixture.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Fixture has no cases: {path}")
    if limit is not None:
        cases = cases[:limit]
    for index, case in enumerate(cases, start=1):
        if not str(case.get("query", "")).strip():
            raise ValueError(f"Fixture case {index} has an empty query")
        if not case.get("expected_doc_refs"):
            raise ValueError(f"Fixture case {case.get('case_id', index)} has no expected_doc_refs")
    return fixture, cases


def _corpus_doc_refs(service: LegalRAGService) -> set[str]:
    values = service.retriever.hybrid.df_chunks["so_hieu"].dropna().astype(str)
    refs: set[str] = set()
    for value in values.unique():
        refs.update(_canonical_doc_refs(value))
    return refs


def _evaluate_case(
    service: LegalRAGService,
    case: dict[str, Any],
    *,
    max_k: int,
    use_query_parser: bool,
    variant: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    response = service.answer(
        case["query"],
        top_k=max_k,
        mode="hybrid",
        use_query_parser=use_query_parser,
    )
    wall_latency_ms = (time.perf_counter() - started) * 1000
    citation_map = response.get("citations") or {}
    citations = list(citation_map.values())
    expected_refs = set()
    for expected in case.get("expected_doc_refs", []):
        expected_refs.update(_canonical_doc_refs(expected))
    retrieval_expected_refs = set(case.get("_available_expected_doc_refs", expected_refs))

    retrieved_by_k: dict[str, list[str]] = {}
    recall_by_k: dict[str, float | None] = {}
    hit_by_k: dict[str, bool | None] = {}
    for k in sorted({int(max_k)}):
        current = citations[:k]
        refs: set[str] = set()
        for citation in current:
            refs.update(_canonical_doc_refs(citation.get("doc_ref")))
        key = str(k)
        retrieved_by_k[key] = sorted(refs)
        recall_by_k[key] = (
            len(retrieval_expected_refs & refs) / len(retrieval_expected_refs)
            if retrieval_expected_refs
            else None
        )
        hit_by_k[key] = bool(retrieval_expected_refs & refs) if retrieval_expected_refs else None

    markers = sorted(set(CITATION_RE.findall(str(response.get("answer") or ""))), key=int)
    available_ids = {str(key) for key in citation_map}
    missing = sorted(set(markers) - available_ids, key=int)
    stale_labels = [_is_stale_status(citation.get("validity_status")) for citation in citations]
    classified = [label for label in stale_labels if label is not None]

    return {
        "case_id": case.get("case_id"),
        "group": case.get("group"),
        "query": case["query"],
        "ground_truth": case.get("ground_truth", ""),
        "expected_doc_refs": sorted(expected_refs),
        "retrieval_expected_doc_refs": sorted(retrieval_expected_refs),
        "expected_doc_available": bool(retrieval_expected_refs),
        "retrieved_doc_refs_by_k": retrieved_by_k,
        "ranked_doc_refs": [str(citation.get("doc_ref") or "") for citation in citations],
        "recall_by_k": recall_by_k,
        "hit_by_k": hit_by_k,
        "answer": response.get("answer", ""),
        "citation_ids": markers,
        "missing_citations": missing,
        "service_missing_citations": response.get("missing_citations", []),
        "unused_citations": response.get("unused_citations", []),
        "validity_statuses": [citation.get("validity_status") for citation in citations],
        "stale_status_count": sum(label is True for label in classified),
        "classified_status_count": len(classified),
        "latency_ms": wall_latency_ms,
        "trace": response.get("trace", {}),
        "query_info": response.get("query_info", {}),
        "variant": variant,
    }


def _summarize_variant(
    rows: list[dict[str, Any]], ks: list[int], max_k: int
) -> dict[str, Any]:
    summaries: dict[str, Any] = {"successful_cases": len(rows), "retrieval": {}, "grounding": {}}
    eligible_rows = [row for row in rows if row.get("retrieval_expected_doc_refs")]
    label_coverage = {
        "eligible_cases": len(eligible_rows),
        "fixture_cases": len(rows),
        "rate": len(eligible_rows) / len(rows) if rows else None,
    }
    for k in ks:
        recalls: list[float] = []
        hits: list[bool] = []
        # A run retrieved at max_k; report each prefix to show the K trade-off.
        for row in eligible_rows:
            ranked = row.get("ranked_doc_refs", [])
            refs = set()
            for value in ranked[:k]:
                refs.update(_canonical_doc_refs(value))
            expected = set(row["retrieval_expected_doc_refs"])
            recalls.append(len(expected & refs) / len(expected) if expected else 0.0)
            hits.append(bool(expected & refs))
        summaries["retrieval"][str(k)] = {
            "recall_at_k": sum(recalls) / len(recalls) if recalls else None,
            "hit_at_k": sum(hits) / len(hits) if hits else None,
            "cases": len(eligible_rows),
            "excluded_missing_expected_doc": len(rows) - len(eligible_rows),
            "label_coverage": label_coverage,
        }

    latencies = [float(row["latency_ms"]) for row in rows]
    marker_count = sum(len(row["citation_ids"]) for row in rows)
    missing_count = sum(len(row["missing_citations"]) for row in rows)
    cited_answers = sum(bool(row["citation_ids"]) for row in rows)
    answers_with_missing = sum(bool(row["missing_citations"]) for row in rows)
    status_total = sum(row["classified_status_count"] for row in rows)
    stale_count = sum(row["stale_status_count"] for row in rows)

    summaries["grounding"] = {
        "answers_with_citations_rate": cited_answers / len(rows) if rows else None,
        "answers_with_citations": cited_answers,
        "answers": len(rows),
        "missing_citation_rate": missing_count / marker_count if marker_count else None,
        "missing_citation_markers": missing_count,
        "citation_markers": marker_count,
        "answers_with_missing_citations_rate": (
            answers_with_missing / len(rows) if rows else None
        ),
        "answers_with_missing_citations": answers_with_missing,
    }
    summaries["data_integrity"] = {
        "stale_matching_leakage": stale_count / status_total if status_total else None,
        "stale_retrieved_chunks": stale_count,
        "retrieved_chunks_with_classifiable_status": status_total,
        "note": (
            "Proxy: tỷ lệ chunk được truy xuất có status ghi rõ hết hiệu lực/bãi bỏ/không còn phù hợp; "
            "không thay thế đánh giá pháp lý theo thời điểm."
            if status_total
            else "N/A — metadata trạng thái hiệu lực chưa đầy đủ trong các citation được truy xuất."
        ),
    }
    summaries["systems"] = {
        "latency_mean_ms": sum(latencies) / len(latencies) if latencies else None,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
    }
    return summaries


def _gpu_memory_report() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"device": "CPU", "peak_allocated_mib": None, "peak_reserved_mib": None}
        torch.cuda.synchronize()
        return {
            "device": torch.cuda.get_device_name(0),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / (1024 * 1024),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / (1024 * 1024),
        }
    except (ImportError, RuntimeError):
        return {"device": "unavailable", "peak_allocated_mib": None, "peak_reserved_mib": None}


def _write_markdown(path: Path, result: dict[str, Any]) -> None:
    ks = result["run"]["k_values"]
    lines = [
        "# RAG evaluation summary",
        "",
        f"Fixture: `{result['run']['fixture']}` ({result['run']['case_count']} câu); "
        f"câu trả lời được sinh với `top_k={result['run']['generation_top_k']}`.",
        "",
        "Expected-document coverage trong index: "
        + _format_coverage(result.get("dataset_integrity", {}).get("expected_document_coverage"))
        + ". Recall/Hit chỉ dùng case có ít nhất một expected document trong corpus.",
        "",
        "## Retrieval",
        "",
        "| Cấu hình | " + " | ".join(f"Recall@{k} | Hit@{k}" for k in ks) + " |",
        "|---|" + "---:|---:|" * len(ks),
    ]
    for name, summary in result["configurations"].items():
        cells = [f"{name}"]
        for k in ks:
            metric = summary["retrieval"][str(k)]
            cells.extend(
                [
                    _format_percent(metric["recall_at_k"]),
                    _format_percent(metric["hit_at_k"]),
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            f"## Grounding and systems (answers generated with K={result['run']['generation_top_k']})",
            "",
            "| Cấu hình | Có citation `[N]` | Marker `[N]` thiếu nguồn | "
            "Stale leakage proxy | Latency mean / p50 / p95 (ms) | Peak RAM (MiB) | Peak VRAM allocated / reserved (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, summary in result["configurations"].items():
        grounding = summary["grounding"]
        data = summary["data_integrity"]
        systems = summary["systems"]
        ram = result["resources"].get("peak_process_rss_mib")
        gpu = result["resources"].get("gpu", {})
        vram = "N/A"
        if gpu.get("peak_allocated_mib") is not None:
            vram = (
                f"{gpu['peak_allocated_mib']:.0f} / "
                f"{gpu['peak_reserved_mib']:.0f}"
            )
        latency = " / ".join(
            _format_number(systems.get(key))
            for key in ("latency_mean_ms", "latency_p50_ms", "latency_p95_ms")
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _format_percent(grounding.get("answers_with_citations_rate")),
                    _format_percent(grounding.get("missing_citation_rate")),
                    _format_percent(data.get("stale_matching_leakage")),
                    latency,
                    _format_number(ram),
                    vram,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "`missing citation` = marker `[N]` trong câu trả lời không có khóa tương ứng trong citation map. "
            "`stale leakage` dùng status tường minh trong manifest làm proxy; 133/16.439 hồ sơ thiếu ngày hiệu lực, "
            "và nhãn status không xác nhận hiệu lực pháp lý tại một ngày truy vấn cụ thể.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_number(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.1f}"


def _format_percent(value: Any) -> str:
    return "N/A" if value is None else f"{float(value) * 100:.1f}%"


def _format_coverage(value: Any) -> str:
    if not isinstance(value, dict):
        return "N/A"
    return (
        f"{value.get('available_cases', 0)}/{value.get('fixture_cases', 0)} "
        f"({_format_percent(value.get('rate'))})"
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", default="data/eval_sample_30.json")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[3, 5, 10],
        metavar="K",
        help="K values for Recall/Hit; generation uses max(K). Default: 3 5 10.",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "hybrid", "hybrid_no_parser"),
        default="both",
        help="both compares hybrid with and without parser-based exact-reference prioritization.",
    )
    parser.add_argument("--limit", type=int, help="Run the first N fixture rows for a quick check.")
    parser.add_argument("--output", default="artifacts/eval_summary.json")
    parser.add_argument("--markdown", default="artifacts/eval_summary.md")
    parser.add_argument("--details", default="artifacts/eval_case_results.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ks = sorted(set(args.k))
    if not ks or ks[0] < 1:
        parser.error("--k values must all be positive integers")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    fixture_path = Path(args.fixture)
    config_path = Path(args.config)
    if not fixture_path.is_absolute():
        fixture_path = ROOT / fixture_path
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    fixture, cases = _load_fixture(fixture_path, args.limit)
    max_k = max(ks)
    variants = (
        ["hybrid_query_parser", "hybrid_no_parser"]
        if args.mode == "both"
        else ["hybrid_query_parser" if args.mode == "hybrid" else "hybrid_no_parser"]
    )

    sampler = ProcessMemorySampler()
    service: LegalRAGService | None = None
    details: dict[str, list[dict[str, Any]]] = {}
    resource_report: dict[str, Any] = {"peak_process_rss_mib": None, "gpu": {}}
    available_cases = 0
    unavailable_expected_docs: list[dict[str, Any]] = []
    sampler.start()
    try:
        print(f"Loading RAG service from {config_path} ...", flush=True)
        service = LegalRAGService.from_config(config_path)
        corpus_refs = _corpus_doc_refs(service)
        for case in cases:
            expected_refs: set[str] = set()
            for expected in case.get("expected_doc_refs", []):
                expected_refs.update(_canonical_doc_refs(expected))
            available = sorted(expected_refs & corpus_refs)
            case["_available_expected_doc_refs"] = available
            if available:
                available_cases += 1
            else:
                unavailable_expected_docs.append(
                    {"case_id": case.get("case_id"), "expected_doc_refs": sorted(expected_refs)}
                )
        print(
            f"Expected-document coverage: {available_cases}/{len(cases)} cases; "
            "unavailable labels are excluded from Recall/Hit denominators.",
            flush=True,
        )
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
        except (ImportError, RuntimeError):
            pass

        for variant in variants:
            use_parser = variant == "hybrid_query_parser"
            variant_rows: list[dict[str, Any]] = []
            details[variant] = variant_rows
            for index, case in enumerate(cases, start=1):
                try:
                    row = _evaluate_case(
                        service,
                        case,
                        max_k=max_k,
                        use_query_parser=use_parser,
                        variant=variant,
                    )
                    citations = row["citation_ids"]
                    variant_rows.append(row)
                    print(
                        f"[{variant}] {index}/{len(cases)} {case.get('case_id', '')} "
                        f"{row['latency_ms']:.0f} ms; citations={len(citations)}; "
                        f"missing={len(row['missing_citations'])}",
                        flush=True,
                    )
                except Exception as exc:  # retain failures in the artifact and continue
                    variant_rows.append(
                        {
                            "case_id": case.get("case_id"),
                            "group": case.get("group"),
                            "query": case["query"],
                            "expected_doc_refs": case.get("expected_doc_refs", []),
                            "variant": variant,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    print(
                        f"[{variant}] {index}/{len(cases)} {case.get('case_id', '')} ERROR {exc}",
                        flush=True,
                    )
        resource_report["gpu"] = _gpu_memory_report()
    finally:
        if service is not None:
            service.unload()
        sampler.stop()
        resource_report["peak_process_rss_mib"] = sampler.peak_mib

    successful_details: dict[str, list[dict[str, Any]]] = {
        name: [row for row in rows if "error" not in row]
        for name, rows in details.items()
    }
    configurations = {
        name: _summarize_variant(rows, ks, max_k)
        for name, rows in successful_details.items()
    }
    for name, config_summary in configurations.items():
        failures = [row for row in details[name] if "error" in row]
        config_summary["failed_cases"] = len(failures)
        config_summary["errors"] = [
            {"case_id": row.get("case_id"), "error": row.get("error")}
            for row in failures
        ]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": {
            "fixture": str(fixture_path.relative_to(ROOT)) if fixture_path.is_relative_to(ROOT) else str(fixture_path),
            "fixture_source": fixture.get("source"),
            "case_count": len(cases),
            "k_values": ks,
            "generation_top_k": max_k,
            "config": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
            "mode": args.mode,
        },
        "dataset_integrity": {
            **_manifest_coverage(config_path),
            "expected_document_coverage": {
                "available_cases": available_cases,
                "fixture_cases": len(cases),
                "rate": available_cases / len(cases) if cases else None,
                "unavailable_expected_documents": unavailable_expected_docs,
                "note": (
                    "Recall/Hit exclude cases whose reference document is absent from the indexed corpus; "
                    "this separates corpus coverage from retrieval quality."
                ),
            },
        },
        "resources": resource_report,
        "configurations": configurations,
    }

    output_path = Path(args.output)
    markdown_path = Path(args.markdown)
    details_path = Path(args.details)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    if not markdown_path.is_absolute():
        markdown_path = ROOT / markdown_path
    if not details_path.is_absolute():
        details_path = ROOT / details_path
    for path in (output_path, markdown_path, details_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(markdown_path, summary)
    details_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSummary JSON: {output_path}")
    print(f"Markdown table: {markdown_path}")
    print(f"Per-case details: {details_path}")
    if all(item["successful_cases"] == 0 for item in configurations.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
