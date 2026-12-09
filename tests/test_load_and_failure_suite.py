"""Regression tests for executable load and failure-injection validation suite."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import api.main as api_main
from api.middleware import ConcurrencyAndTimeoutMiddleware
from scripts.evaluation.run_load_and_failure_suite import run_load_and_failure_suite


def test_load_and_failure_injection_suite_passes(tmp_path: Path):
    """Execute the full load and failure-injection suite with compact request count and assert all pass."""
    out = tmp_path / "load_and_failure_report.json"
    rep = run_load_and_failure_suite(output_path=out, compact_requests=12)
    assert out.exists()
    assert rep["overall_status"] == "PASS", rep["failure_injection_checks"]
    assert len(rep["load_benchmarks"]) >= 6
    for row in rep["load_benchmarks"]:
        assert row["error_count"] == 0
        assert row["throughput_req_per_sec"] > 0.0
        assert row["p50_ms"] >= 0.0
        assert row["p95_ms"] >= row["p50_ms"]


def test_queue_overflow_middleware_returns_503_when_saturated():
    """Verify ConcurrencyAndTimeoutMiddleware rejects overflow cleanly with 503 CONCURRENCY_LIMIT_EXCEEDED."""
    import asyncio
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    mini = FastAPI()
    mini.add_middleware(ConcurrencyAndTimeoutMiddleware, timeout_seconds=5.0, max_concurrency=1)

    @mini.get("/slow")
    async def _slow():
        await asyncio.sleep(2.2)
        return JSONResponse({"ok": True})

    from concurrent.futures import ThreadPoolExecutor

    with TestClient(mini) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client.get, "/slow")
            f2 = pool.submit(client.get, "/slow")
            resps = [f1.result(), f2.result()]
            codes = sorted([r.status_code for r in resps])
            assert codes == [200, 503]
            rejected = next(r for r in resps if r.status_code == 503)
            assert rejected.json()["error_code"] == "CONCURRENCY_LIMIT_EXCEEDED"
    assert api_main.app is not None
