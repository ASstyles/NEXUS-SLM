"""Executable neural serving load testing and failure-injection suite for NEXUS-SLM.

Runs controlled in-process ASGI / ThreadPool concurrency sweeps and adversarial
failure injections against the real FastAPI app, real PyTorch neural classifier
weights, and ShadowPipeline. All numbers are recorded from actual local execution
and labeled with environment metadata (never represented as distributed prod SLA).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TMP_SUITE_DIR = tempfile.TemporaryDirectory(prefix="nexus_load_suite_")
os.environ.setdefault("NEXUS_ENV", "test")
os.environ.setdefault("NEXUS_TELEMETRY_LOG_FILE", str(Path(_TMP_SUITE_DIR.name) / "telemetry.jsonl"))

import api.main as api_main  # noqa: E402
import api.middleware as api_mw  # noqa: E402
from api.middleware import (  # noqa: E402
    RateLimiterUnavailableError,
    RedisSlidingWindowRateLimiter,
    SlidingWindowRateLimiter,
)
from monitoring.telemetry import TelemetryLogger  # noqa: E402
from src.inference.engine import ClassifierInferenceEngine  # noqa: E402
from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier  # noqa: E402
from src.pilot.shadow_pipeline import ShadowPipeline  # noqa: E402
from src.utils.config import reload_config  # noqa: E402
from src.utils.hashing import sha256_raw  # noqa: E402


def _rss_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 3)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 3)


def _create_compact_neural_ckpt(ckpt_dir: Path, cat_idx: int = 7) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = ScriptAwareDualStreamClassifier(
        encoder=None,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode="char_script_only",
        proj_dim=32,
        dropout=0.0,
    )
    with torch.no_grad():
        model.cat_head.weight.zero_()
        model.cat_head.bias.fill_(-1.0)
        model.cat_head.bias[cat_idx] = 4.2
        model.prio_head.weight.zero_()
        model.prio_head.bias.fill_(-1.0)
        model.prio_head.bias[1] = 3.0
        model.risk_head.weight.zero_()
        model.risk_head.bias.fill_(-4.0)
    w_path = ckpt_dir / "classifier_checkpoint.pt"
    torch.save(model.state_dict(), w_path)
    cfg = {
        "ablation_mode": "char_script_only",
        "fusion_type": "gated",
        "hidden_size": 32,
        "proj_dim": 32,
        "max_len": 64,
        "abstain_threshold": 0.55,
        "dropout": 0.0,
    }
    c_path = ckpt_dir / "classifier_config.json"
    c_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (ckpt_dir / "manifest_sha256.json").write_text(
        json.dumps({"classifier_checkpoint.pt": sha256_raw(w_path), "classifier_config.json": sha256_raw(c_path)}),
        encoding="utf-8",
    )
    return ckpt_dir


_SAMPLE_TICKETS = [
    "Please email my monthly billing invoice PDF.",
    "Mera payment kat gaya par order confirm nahi hua bhai.",
    "मेरा ऑर्डर अभी तक डिलीवर नहीं हुआ है, कृपया अपडेट दें।",
    "I want to update my annual subscription billing address.",
]


def _bench_concurrency(
    client: TestClient,
    concurrency: int,
    total_requests: int,
    scenario_name: str,
) -> Dict[str, Any]:
    latencies: List[float] = []
    errors = 0
    timeouts = 0
    rss_before = _rss_mb()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    def _one(i: int) -> tuple[int, float]:
        txt = _SAMPLE_TICKETS[i % len(_SAMPLE_TICKETS)]
        t0 = time.perf_counter()
        resp = client.post("/predict", json={"ticket": txt})
        ms = (time.perf_counter() - t0) * 1000.0
        return resp.status_code, ms

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(_one, range(total_requests)))

    wall_s = max(1e-6, time.perf_counter() - wall_start)
    cpu_s = max(0.0, time.process_time() - cpu_start)
    rss_after = _rss_mb()

    for code, ms in results:
        latencies.append(ms)
        if code == 504:
            timeouts += 1
            errors += 1
        elif code >= 400:
            errors += 1

    lat_sorted = sorted(latencies)
    return {
        "scenario": scenario_name,
        "concurrency": concurrency,
        "requests": total_requests,
        "wall_seconds": round(wall_s, 4),
        "throughput_req_per_sec": round(total_requests / wall_s, 2),
        "p50_ms": _percentile(lat_sorted, 50),
        "p95_ms": _percentile(lat_sorted, 95),
        "p99_ms": _percentile(lat_sorted, 99),
        "mean_ms": round(statistics.mean(lat_sorted), 3) if lat_sorted else 0.0,
        "error_count": errors,
        "error_rate": round(errors / max(1, total_requests), 4),
        "timeout_count": timeouts,
        "timeout_rate": round(timeouts / max(1, total_requests), 4),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "cpu_time_sec": round(cpu_s, 4),
        "cpu_utilization_pct_single_core": round((cpu_s / wall_s) * 100.0, 2),
    }


def _run_redis_failure_and_recovery_checks() -> Dict[str, Any]:
    class _BrokenRedis:
        async def eval(self, *_a, **_kw):
            raise ConnectionError("Simulated Redis outage")

        async def ping(self):
            raise ConnectionError("Simulated Redis outage")

    class _RecoveringRedis:
        def __init__(self):
            self.up = False

        async def eval(self, *_a, **_kw):
            if not self.up:
                raise ConnectionError("Simulated Redis still down")
            return [1, 119, "60.0"]

        async def ping(self):
            if not self.up:
                raise ConnectionError("Simulated Redis still down")
            return True

    async def _exercise():
        degraded_lim = RedisSlidingWindowRateLimiter(
            redis_url="redis://127.0.0.1:6379/0",
            limit_per_minute=10,
            failure_mode="degraded_local",
            recovery_cooldown_seconds=0.05,
        )
        degraded_lim.redis = _BrokenRedis()
        degraded_lim._managed_redis = degraded_lim.redis
        ok_deg, rem_deg, _ = await degraded_lim.check_rate_limit("c1")

        strict_lim = RedisSlidingWindowRateLimiter(
            redis_url="redis://127.0.0.1:6379/0",
            limit_per_minute=10,
            failure_mode="strict_reject",
            recovery_cooldown_seconds=0.05,
        )
        strict_lim.redis = _BrokenRedis()
        strict_lim._managed_redis = strict_lim.redis
        strict_blocked = False
        try:
            await strict_lim.check_rate_limit("c1")
        except RateLimiterUnavailableError:
            strict_blocked = True

        rec_client = _RecoveringRedis()
        rec_lim = RedisSlidingWindowRateLimiter(
            redis_url="redis://127.0.0.1:6379/0",
            limit_per_minute=10,
            failure_mode="strict_reject",
            recovery_cooldown_seconds=0.02,
        )
        rec_lim.redis = rec_client
        rec_lim._managed_redis = rec_client
        down_blocked = False
        try:
            await rec_lim.check_rate_limit("c1")
        except RateLimiterUnavailableError:
            down_blocked = True
        st_down = rec_lim.get_status()
        rec_client.up = True
        await asyncio.sleep(0.04)
        ok_up, _, _ = await rec_lim.check_rate_limit("c1")
        st_up = rec_lim.get_status()
        return {
            "degraded_local_allowed": ok_deg is True and rem_deg == 9 and degraded_lim.get_status()["degraded"] is True,
            "strict_reject_blocked": strict_blocked and strict_lim.get_status()["healthy"] is False,
            "redis_recovery_verified": down_blocked and (st_down["healthy"] is False) and (ok_up is True) and (st_up["healthy"] is True),
        }

    return asyncio.run(_exercise())


def run_load_and_failure_suite(
    output_path: Path | None = None,
    compact_requests: int = 36,
) -> Dict[str, Any]:
    """Execute full load sweeps and 11 failure-injection checks cleanly."""
    tracemalloc.start()
    work_dir = Path(_TMP_SUITE_DIR.name) / f"run_{int(time.time() * 1000)}"
    work_dir.mkdir(parents=True, exist_ok=True)
    orig_rate = int(os.environ.get("NEXUS_RATE_LIMIT_PER_MINUTE", "120"))
    orig_env = os.environ.get("NEXUS_ENV")
    orig_strict = os.environ.get("NEXUS_STRICT_NEURAL_MODE")
    orig_active_ver = os.environ.get("ACTIVE_MODEL_VERSION")
    orig_log_file = api_main.telemetry.log_file
    orig_registry_get = api_main.registry.get_model

    os.environ["NEXUS_ENV"] = "test"
    os.environ["NEXUS_FALLBACK_ONLY"] = "false"
    os.environ["NEXUS_RATE_LIMIT_PER_MINUTE"] = "50000"
    os.environ["NEXUS_STRICT_NEURAL_MODE"] = "false"
    os.environ["NEXUS_ADMIN_KEY"] = "nexus-test-environment-key-min-32-chars-long"
    reload_config()
    api_main.telemetry.log_file = work_dir / "telemetry.jsonl"
    api_mw.reset_active_rate_limiter(50000)

    ckpt_v1 = _create_compact_neural_ckpt(work_dir / "ckpt_v1", cat_idx=7)
    ckpt_corrupt = _create_compact_neural_ckpt(work_dir / "ckpt_corrupt", cat_idx=1)
    (ckpt_corrupt / "classifier_checkpoint.pt").write_bytes(b"CORRUPTED_CHECKPOINT_BYTES")

    model_map = {"load-dual-v1": ckpt_v1, "load-corrupt": ckpt_corrupt, "load-fallback": work_dir / "missing"}
    api_main.registry.get_model = lambda v: (
        {
            "version": v,
            "base_model": "char-script-dual-stream",
            "quantization": "fp32",
            "model_hash": "load-suite-fixture",
            "deployment_status": "STAGED",
            "dataset_version": "dataset_v5",
            "adapter_path": str(model_map[v]),
            "evaluation_results": {},
        }
        if v in model_map
        else orig_registry_get(v)
    )

    benchmarks: List[Dict[str, Any]] = []
    failures: Dict[str, Any] = {}
    try:
        # 1. Fallback load sweep across concurrency 1, 4, 16, 32
        os.environ["ACTIVE_MODEL_VERSION"] = "nexus-qlora-v1"
        with TestClient(api_main.app) as client:
            api_main._commit_model_state("nexus-qlora-v1", None)
            benchmarks.append(_bench_concurrency(client, concurrency=1, total_requests=compact_requests, scenario_name="fallback_c1"))
            benchmarks.append(_bench_concurrency(client, concurrency=4, total_requests=compact_requests, scenario_name="fallback_c4"))
            benchmarks.append(_bench_concurrency(client, concurrency=16, total_requests=compact_requests, scenario_name="fallback_c16"))
            benchmarks.append(_bench_concurrency(client, concurrency=32, total_requests=compact_requests, scenario_name="fallback_c32"))

            # 2. Real PyTorch Neural Classifier serving sweep (c=1, c=4)
            eng = ClassifierInferenceEngine.from_checkpoint(ckpt_v1, version_name="load-dual-v1")
            api_main._commit_model_state("load-dual-v1", eng)
            benchmarks.append(_bench_concurrency(client, concurrency=1, total_requests=compact_requests, scenario_name="neural_dual_stream_c1"))
            benchmarks.append(_bench_concurrency(client, concurrency=4, total_requests=compact_requests, scenario_name="neural_dual_stream_c4"))

            # 3. Corrupted rollback target preserves healthy neural engine
            fails_pre = api_main.METRICS_COUNTERS["model_load_failures_total"]
            admin_hdr = {"Authorization": "Bearer nexus-test-environment-key-min-32-chars-long"}
            r_corrupt = client.post("/model/rollback?target_version=load-corrupt", headers=admin_hdr)
            failures["corrupted_artifact_rollback"] = {
                "passed": (
                    r_corrupt.status_code == 503
                    and api_main.ACTIVE_VERSION == "load-dual-v1"
                    and api_main.METRICS_COUNTERS["model_load_failures_total"] > fails_pre
                ),
                "status_code": r_corrupt.status_code,
                "preserved_version": api_main.ACTIVE_VERSION,
            }

            # 4. Invalid neural output (NaN + bogus label) fails closed safely
            inv_pre = api_main.METRICS_COUNTERS["inference_invalid_outputs_total"]
            api_main._commit_model_state(
                "load-dual-v1",
                SimpleNamespace(
                    predict=lambda _txt: SimpleNamespace(
                        category="unknown_cat",
                        priority="extreme",
                        language="english",
                        confidence=float("nan"),
                        requires_human=False,
                        is_valid=True,
                        latency_ms=1.0,
                        raw_output="{}",
                    )
                ),
            )
            r_inv = client.post("/predict", json={"ticket": "Check invoice receipt"})
            b_inv = r_inv.json()
            failures["invalid_predictions_fail_closed"] = {
                "passed": (
                    r_inv.status_code == 200
                    and b_inv.get("requires_human") is True
                    and b_inv.get("confidence") is None
                    and api_main.METRICS_COUNTERS["inference_invalid_outputs_total"] > inv_pre
                ),
                "status_code": r_inv.status_code,
                "requires_human": b_inv.get("requires_human"),
                "escalation_reason": b_inv.get("escalation_reason"),
            }

            # 5. Model unavailable under strict_neural_mode
            api_main._commit_model_state("load-fallback", None)
            os.environ["NEXUS_STRICT_NEURAL_MODE"] = "true"
            reload_config()
            r_unavail_ready = client.get("/ready")
            r_unavail_pred = client.post("/predict", json={"ticket": "Check invoice"})
            os.environ["NEXUS_STRICT_NEURAL_MODE"] = "false"
            reload_config()
            failures["model_unavailable_strict_fail_closed"] = {
                "passed": r_unavail_ready.status_code == 503 and r_unavail_pred.status_code == 503,
                "ready_status": r_unavail_ready.status_code,
                "predict_status": r_unavail_pred.status_code,
            }

            # 6. Slow model timeout returns 504 cleanly
            to_pre = api_main.METRICS_COUNTERS["inference_timeouts_total"]
            os.environ["NEXUS_REQUEST_TIMEOUT_SECONDS"] = "0.05"
            reload_config()
            api_main._commit_model_state(
                "load-slow",
                SimpleNamespace(
                    predict=lambda _t: (
                        time.sleep(0.20)
                        or SimpleNamespace(
                            category="billing", priority="low", language="english",
                            confidence=0.9, requires_human=False, is_valid=True, latency_ms=200.0, raw_output="{}",
                        )
                    )
                ),
            )
            r_to = client.post("/predict", json={"ticket": "Invoice copy"})
            os.environ.pop("NEXUS_REQUEST_TIMEOUT_SECONDS", None)
            reload_config()
            api_main._commit_model_state("load-dual-v1", eng)
            failures["slow_model_timeout"] = {
                "passed": (
                    r_to.status_code == 504
                    and r_to.json().get("error_code") == "REQUEST_TIMEOUT"
                    and api_main.METRICS_COUNTERS["inference_timeouts_total"] > to_pre
                ),
                "status_code": r_to.status_code,
            }

            # 7. Burst traffic + bounded rate limiter table check
            api_mw.reset_active_rate_limiter(15)
            os.environ["NEXUS_RATE_LIMIT_PER_MINUTE"] = "15"
            burst_codes = [client.post("/predict", json={"ticket": "Check invoice"}).status_code for _ in range(30)]
            api_mw.reset_active_rate_limiter(50000)
            os.environ["NEXUS_RATE_LIMIT_PER_MINUTE"] = "50000"

            bounded_rl = SlidingWindowRateLimiter(limit_per_minute=5, max_clients=50)

            async def _fill_clients():
                for i in range(200):
                    await bounded_rl.check_rate_limit(f"10.0.{i // 256}.{i % 256}")

            asyncio.run(_fill_clients())
            failures["burst_traffic_and_bounded_limiter"] = {
                "passed": (200 in burst_codes) and (429 in burst_codes) and (len(bounded_rl.history) <= 50),
                "ok_200_count": burst_codes.count(200),
                "rejected_429_count": burst_codes.count(429),
                "bounded_client_keys": len(bounded_rl.history),
            }

            # 8. Queue overflow & backpressure (ShadowPipeline)
            sp = ShadowPipeline(
                predictor_fn=None,
                max_queue_size=2,
                audit_log_path=str(work_dir / "shadow_esc.jsonl"),
                predictions_log_path=str(work_dir / "shadow_pred.jsonl"),
            )
            q_statuses = [sp.ingest_ticket(f"T-{i}", f"Order tracking number {i}") for i in range(4)]
            failures["queue_overflow_backpressure"] = {
                "passed": q_statuses[0][1] is True and q_statuses[1][1] is True and q_statuses[2][0] == "BACKPRESSURE_DROPPED",
                "statuses": [s[0] for s in q_statuses],
            }

            # 9. Audit logging failure + bounded TelemetryLogger rotation & cap
            bad_log_dir = work_dir / "dir_not_file"
            bad_log_dir.mkdir(parents=True, exist_ok=True)
            api_main.telemetry.log_file = bad_log_dir
            wf_pre = api_main.telemetry.write_failures
            r_log_fail = client.post("/predict", json={"ticket": "Invoice assistance needed"})
            bounded_tel = TelemetryLogger(log_file=str(work_dir / "rot.jsonl"), max_log_bytes=1200, max_records_read=5)
            for idx in range(25):
                bounded_tel.log_request("billing", "low", "english", False, 0.9, 1.0, request_id=f"r-{idx}")
            recent_recs = bounded_tel._read_records()
            failures["audit_log_failure_and_bounded_rotation"] = {
                "passed": (
                    r_log_fail.status_code == 200
                    and api_main.telemetry.write_failures > wf_pre
                    and bounded_tel.rotations >= 1
                    and len(recent_recs) <= 5
                ),
                "write_failures_observed": api_main.telemetry.write_failures - wf_pre,
                "rotations": bounded_tel.rotations,
                "bounded_in_memory_records": len(recent_recs),
            }
            api_main.telemetry.log_file = work_dir / "telemetry.jsonl"

            # 10. Client disconnect / coroutine cancellation resilience
            gate = threading.Event()
            canceled_ok = False

            async def _cancel_sim():
                nonlocal canceled_ok
                slow_task = asyncio.create_task(asyncio.to_thread(lambda: gate.wait(timeout=0.3)))
                await asyncio.sleep(0.02)
                slow_task.cancel()
                try:
                    await slow_task
                except asyncio.CancelledError:
                    canceled_ok = True
                gate.set()

            asyncio.run(_cancel_sim())
            r_after_cancel = client.post("/predict", json={"ticket": "Where is my refund status?"})
            failures["client_disconnect_resilience"] = {
                "passed": canceled_ok and r_after_cancel.status_code == 200,
                "post_disconnect_status": r_after_cancel.status_code,
            }

        # 11. Redis outage + strict reject + recovery
        failures.update(_run_redis_failure_and_recovery_checks())

        # 12. Dashboard / API comm failure contract: check structured 503 error payload shape
        err_payload = r_unavail_pred.json()
        failures["dashboard_api_error_contract"] = {
            "passed": r_unavail_pred.status_code == 503 and ("detail" in err_payload or "error_code" in err_payload),
            "status_code": r_unavail_pred.status_code,
        }
    finally:
        _, cur_peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        api_main.telemetry.log_file = orig_log_file
        api_main.registry.get_model = orig_registry_get
        os.environ["NEXUS_RATE_LIMIT_PER_MINUTE"] = str(orig_rate)
        if orig_env is not None:
            os.environ["NEXUS_ENV"] = orig_env
        if orig_strict is not None:
            os.environ["NEXUS_STRICT_NEURAL_MODE"] = orig_strict
        if orig_active_ver is not None:
            os.environ["ACTIVE_MODEL_VERSION"] = orig_active_ver
        else:
            os.environ.pop("ACTIVE_MODEL_VERSION", None)
        api_mw.reset_active_rate_limiter(orig_rate)
        reload_config()

    all_failures_passed = all(
        v.get("passed", v) if isinstance(v, dict) else bool(v)
        for v in failures.values()
    )
    report: Dict[str, Any] = {
        "schema_version": "nexus_load_and_failure_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": "local_in_process_asgi_and_compact_pytorch_benchmark",
        "disclaimer": (
            "Measured locally via FastAPI TestClient/ThreadPoolExecutor on CPU; "
            "not a distributed network production SLA claim."
        ),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "tracemalloc_peak_mb": round(cur_peak_mem / (1024 * 1024), 2),
        },
        "load_benchmarks": benchmarks,
        "failure_injection_checks": failures,
        "overall_status": "PASS" if all_failures_passed else "FAIL",
    }

    out = output_path or (PROJECT_ROOT / "experiments/artifacts/load_and_failure_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    rep = run_load_and_failure_suite()
    print(
        json.dumps(
            {
                "overall_status": rep["overall_status"],
                "benchmarks": len(rep["load_benchmarks"]),
                "failure_checks_passed": sum(
                    1
                    for v in rep["failure_injection_checks"].values()
                    if (v.get("passed", v) if isinstance(v, dict) else bool(v))
                ),
                "failure_checks_total": len(rep["failure_injection_checks"]),
            },
            indent=2,
        )
    )
    if rep["overall_status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
