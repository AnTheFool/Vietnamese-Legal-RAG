"""Smoke-test a running FastAPI service and print concise request metrics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


QUERIES = (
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


def _request(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | str | None = None,
    timeout: float,
) -> tuple[int, Any, float]:
    if isinstance(body, str):
        data = body.encode("utf-8")
    else:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json; charset=utf-8"} if data is not None else {}
    request = Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            status = response.status
    except HTTPError as exc:
        raw = exc.read()
        status = exc.code
    except URLError as exc:
        raise RuntimeError(f"Could not connect to {url}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        parsed: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = raw.decode("utf-8", errors="replace")
    return status, parsed, elapsed_ms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request client timeout in seconds")
    parser.add_argument("--check-stream", action="store_true", help="Also verify retrieval → answer → done SSE event order")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        health_status, health, _ = _request(f"{base_url}/health", timeout=args.timeout)
        if health_status != 200:
            raise AssertionError(f"GET /health returned {health_status}: {health}")
        if not isinstance(health, dict) or health.get("service_loaded") is not True:
            raise AssertionError(f"Unexpected health payload: {health}")
        load_count = health.get("model_load_count")
        loaded_at = health.get("loaded_at")

        print("request\tstatus\tmissing_citations\tlatency_ms")
        print(f"GET /health\t{health_status}\t-\t-")

        malformed_status, _, _ = _request(
            f"{base_url}/query", method="POST", body="{", timeout=args.timeout
        )
        blank_status, _, _ = _request(
            f"{base_url}/query",
            method="POST",
            body={"query": "   "},
            timeout=args.timeout,
        )
        if malformed_status != 400 or blank_status != 422:
            raise AssertionError(
                f"Validation status mismatch: malformed JSON={malformed_status}, blank query={blank_status}"
            )
        print(f"POST /query invalid JSON\t{malformed_status}\t-\t-")
        print(f"POST /query blank query\t{blank_status}\t-\t-")

        for name, question in QUERIES:
            status, response, client_ms = _request(
                f"{base_url}/query",
                method="POST",
                body={"query": question, "top_k": 5, "mode": "hybrid", "stream": False},
                timeout=args.timeout,
            )
            if status != 200:
                raise AssertionError(f"{name}: POST /query returned {status}: {response}")
            expected = {"answer", "citations", "query_info", "warnings", "latency_ms"}
            if not isinstance(response, dict) or set(response) != expected:
                raise AssertionError(f"{name}: unexpected response contract: {response}")
            if not isinstance(response["answer"], str) or not isinstance(response["citations"], dict):
                raise AssertionError(f"{name}: answer/citations have invalid types")
            if not isinstance(response["warnings"], list) or not isinstance(response["latency_ms"], (int, float)):
                raise AssertionError(f"{name}: warnings/latency_ms have invalid types")
            missing = next(
                (warning.removeprefix("missing_citations: ") for warning in response["warnings"] if warning.startswith("missing_citations:")),
                "none",
            )
            print(f"{name}\t{status}\t{missing}\t{response['latency_ms']:.1f} (client {client_ms:.1f})")

        health_after_status, health_after, _ = _request(f"{base_url}/health", timeout=args.timeout)
        if health_after_status != 200:
            raise AssertionError(f"Second GET /health returned {health_after_status}: {health_after}")
        if health_after.get("model_load_count") != load_count or health_after.get("loaded_at") != loaded_at:
            raise AssertionError("Service appears to have reloaded between requests")
        print(f"health stable: model_load_count={load_count}, loaded_at={loaded_at}")

        if args.check_stream:
            status, body, _ = _request(
                f"{base_url}/query",
                method="POST",
                body={"query": QUERIES[0][1], "top_k": 2, "mode": "hybrid", "stream": True},
                timeout=args.timeout,
            )
            if status != 200 or not isinstance(body, str):
                raise AssertionError(f"SSE request returned {status}: {body}")
            events = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
            if events != ["retrieval", "answer", "done"]:
                raise AssertionError(f"Unexpected SSE events: {events}")
            print("POST /query stream: retrieval -> answer -> done")
    except (AssertionError, RuntimeError) as exc:
        print(f"API SMOKE FAIL: {exc}", file=sys.stderr)
        return 1

    print("API SMOKE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

