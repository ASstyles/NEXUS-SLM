"""Phase 6 Independent Performance & Reliability Benchmark Runner (CPU-only, zero downloads).

Measures actual runtime performance on local hardware using synthetic representative workloads
and locally cached artifacts (never triggering remote model downloads or training):
  1. Hardware / framework fingerprint
  2. Deterministic fallback + safety policy engine latency (cold vs warm, length & language split)
  3. Local cached Dual-Stream MuRIL component breakdown (only if local HF snapshot + .pt exist)
  4. FastAPI service endpoints (/health, /ready, /predict, /shadow/health, /shadow/ingest, /shadow/metrics)
  5. SQLite WAL persistence, online backup & restore recovery, and audit chain tamper detection
Outputs:
  - evidence/performance/phase6_benchmark_results.json
  - evidence/reliability/phase6_reliability_results.json
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sqlite3
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psutil
import torch

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import generate_secure_admin_key, reload_config
from src.utils.hardware import get_hardware_info

ROOT = Path(__file__).resolve().parents[2]


def _stats(vals_ms: List[float]) -> Dict[str, Any]:
    if not vals_ms:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None}
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "count": len(vals_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _build_corpus() -> List[Dict[str, str]]:
    seeds = [
        ("english", "short", "My order payment failed and money was debited from my card."),
        ("english", "long", "Customer reports urgent unauthorized card transaction on account and locked portal access after multiple login attempts; customer asks immediate freeze and refund status update across two linked subscriptions before billing cycle closes tonight."),
        ("hindi", "short", "मेरा रिफंड अभी तक बैंक खाते में नहीं आया है कृपया मदद करें।"),
        ("hindi", "long", "मेरा ऑर्डर दो दिन पहले डिलीवर दिखाया गया लेकिन पैकेट अभी तक नहीं मिला है और पेमेंट यूपीआई से दो बार कट गया है, कृपया तुरंत सहायता करें ताकि मेरा पैसा वापस मिल सके।"),
        ("hinglish", "short", "Mera order abhi tak deliver nahi hua aur tracking link broken hai."),
        ("hinglish", "long", "Bhai mera UPI payment twice deduct ho gaya checkout page crash hone ke baad aur app baar baar error 500 dikha raha hai, jaldi refund ya order confirm karao warna bank complaint raise karni padegi."),
    ]
    out: List[Dict[str, str]] = []
    for rep in range(25):
        for lang, length_bucket, txt in seeds:
            out.append({"lang": lang, "length_bucket": length_bucket, "text": f"{txt} [ref:{rep}]"})
    return out


def benchmark_fallback_engine(corpus: List[Dict[str, str]]) -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    tracemalloc.start()

    # Cold start
    t0_cold = time.perf_counter()
    fb0 = get_fallback_prediction(corpus[0]["text"])
    HumanEscalationPolicy.evaluate_escalation(
        text=corpus[0]["text"],
        category=fb0["category"],
        priority=fb0["priority"],
        language=fb0["language"],
        raw_confidence=fb0.get("confidence"),
        inference_mode="heuristic_fallback",
    )
    cold_ms = round((time.perf_counter() - t0_cold) * 1000.0, 3)

    all_lat: List[float] = []
    by_len: Dict[str, List[float]] = {"short": [], "long": []}
    by_lang: Dict[str, List[float]] = {"english": [], "hindi": [], "hinglish": []}
    t_wall0 = time.perf_counter()
    for item in corpus:
        t0 = time.perf_counter()
        fb = get_fallback_prediction(item["text"])
        HumanEscalationPolicy.evaluate_escalation(
            text=item["text"],
            category=fb["category"],
            priority=fb["priority"],
            language=fb["language"],
            raw_confidence=fb.get("confidence"),
            inference_mode="heuristic_fallback",
        )
        dt = (time.perf_counter() - t0) * 1000.0
        all_lat.append(dt)
        by_len[item["length_bucket"]].append(dt)
        by_lang[item["lang"]].append(dt)

    wall_s = time.perf_counter() - t_wall0
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = round(proc.memory_info().rss / (1024 * 1024), 2)

    return {
        "engine": "deterministic_heuristic_v3_plus_escalation_policy",
        "sample_count": len(corpus),
        "cold_start_ms": cold_ms,
        "warm_latency": _stats(all_lat),
        "throughput_req_per_sec": round(len(corpus) / max(1e-6, wall_s), 2),
        "by_length": {k: _stats(v) for k, v in by_len.items()},
        "by_language": {k: _stats(v) for k, v in by_lang.items()},
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "tracemalloc_peak_kb": round(peak_traced / 1024.0, 2),
        "failures": 0,
    }


def benchmark_local_dual_stream_muril(corpus: List[Dict[str, str]]) -> Dict[str, Any]:
    """Benchmark locally cached dual_stream_gated_muril CPU pass ONLY if snapshot & checkpoint exist locally."""
    ckpt_path = ROOT / "experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"
    hub_dir = Path.home() / ".cache/huggingface/hub/models--google--muril-base-cased/snapshots"
    snap_dir = None
    if hub_dir.exists():
        for d in sorted(hub_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "config.json").exists() and ((d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()):
                snap_dir = d
                break

    if not ckpt_path.exists() or snap_dir is None:
        return {
            "executed": False,
            "blocker": "Missing local MuRIL HF snapshot or checkpoint file (zero downloads permitted).",
        }

    from transformers import AutoModel, AutoTokenizer

    from nexus.research_runner import ScriptAwareDualStreamClassifier, _attach_fp32_lora
    from src.models.multilingual_dual_stream import (
        encode_unicode_chars_batch,
        encode_utf8_bytes_batch,
        extract_script_linguistic_features,
    )

    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    t_load0 = time.perf_counter()

    from src.models.loader import resolve_hf_revision

    muril_rev = resolve_hf_revision("google/muril-base-cased")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), revision=muril_rev, local_files_only=True, trust_remote_code=False)
    enc = AutoModel.from_pretrained(str(snap_dir), revision=muril_rev, local_files_only=True, trust_remote_code=False)
    adaptation_mode = str(state.get("adaptation_mode", "lora_r16")) if isinstance(state, dict) else "full_ft"
    if isinstance(state, dict) and "trainable_state_dict" in state:
        trainable_sd = state["trainable_state_dict"]
        if any(k.startswith("encoder.base_model.") for k in trainable_sd):
            r_val = 8 if adaptation_mode in ("lora", "lora_r8") else 16
            all_proj = adaptation_mode not in ("lora", "lora_r8")
            enc = _attach_fp32_lora(enc, str(state.get("encoder_repo", "google/muril-base-cased")), r=r_val, all_proj=all_proj)
    model = ScriptAwareDualStreamClassifier(
        enc,
        hidden_size=int(enc.config.hidden_size),
        num_categories=14,
        num_priorities=4,
        fusion_type=str(state.get("fusion_type", "gated")) if isinstance(state, dict) else "gated",
        ablation_mode=str(state.get("ablation_mode", "full")) if isinstance(state, dict) else "full",
    )
    if isinstance(state, dict) and "trainable_state_dict" in state:
        incompat = model.load_state_dict(state["trainable_state_dict"], strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint keys: {incompat.unexpected_keys[:5]}")
        if hasattr(model.encoder, "merge_and_unload"):
            model.encoder = model.encoder.merge_and_unload()
        if "temperature_cat" in state:
            model.get_buffer("temperature_cat").fill_(float(state["temperature_cat"]))
        if "temperature_prio" in state:
            model.get_buffer("temperature_prio").fill_(float(state["temperature_prio"]))
    else:
        sd = state.get("model_state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict(sd, strict=True)
    model.eval()
    load_sec = round(time.perf_counter() - t_load0, 3)

    # Take 18 balanced samples (EN/HI/HG short & long)
    sample_subset = corpus[:18]
    tok_ms_list: List[float] = []
    morph_ms_list: List[float] = []
    fwd_ms_list: List[float] = []
    total_ms_list: List[float] = []

    with torch.inference_mode():
        # 1 warmup call
        _ = tok([sample_subset[0]["text"]], padding=True, truncation=True, max_length=128, return_tensors="pt")
        for item in sample_subset:
            txt = item["text"]
            t_all0 = time.perf_counter()

            t_tok0 = time.perf_counter()
            enc_in = tok([txt], padding=True, truncation=True, max_length=128, return_tensors="pt")
            tok_dt = (time.perf_counter() - t_tok0) * 1000.0

            t_m0 = time.perf_counter()
            b_ids, b_mask = encode_utf8_bytes_batch([txt], max_bytes=512)
            c_ids, c_mask = encode_unicode_chars_batch([txt], max_chars=256)
            s_vec = torch.tensor(extract_script_linguistic_features([txt]), dtype=torch.float32)
            morph_dt = (time.perf_counter() - t_m0) * 1000.0

            t_f0 = time.perf_counter()
            _ = model(
                input_ids=enc_in["input_ids"],
                attention_mask=enc_in["attention_mask"],
                byte_ids=b_ids,
                byte_mask=b_mask,
                script_feats=s_vec,
                char_ids=c_ids,
                char_mask=c_mask,
            )
            fwd_dt = (time.perf_counter() - t_f0) * 1000.0

            total_dt = (time.perf_counter() - t_all0) * 1000.0
            tok_ms_list.append(tok_dt)
            morph_ms_list.append(morph_dt)
            fwd_ms_list.append(fwd_dt)
            total_ms_list.append(total_dt)

    rss_after = round(proc.memory_info().rss / (1024 * 1024), 2)
    total_stats = _stats(total_ms_list)
    mean_total = float(total_stats["mean_ms"] or 1.0)

    del model, enc
    return {
        "executed": True,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "checkpoint": str(ckpt_path.relative_to(ROOT).as_posix()),
        "hf_snapshot": snap_dir.name,
        "load_seconds": load_sec,
        "sample_count": len(sample_subset),
        "total_latency": total_stats,
        "component_breakdown": {
            "tokenizer": _stats(tok_ms_list),
            "morph_byte_char_script": _stats(morph_ms_list),
            "model_forward_pass": _stats(fwd_ms_list),
            "forward_share_pct": round((sum(fwd_ms_list) / len(fwd_ms_list)) / mean_total * 100.0, 2),
        },
        "g6_cpu_p95_gate_ms": 150.0,
        "passes_g6_cpu_gate": bool((total_stats["p95_ms"] or 9999.0) <= 150.0),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 2),
    }


def benchmark_api_and_shadow_endpoints(corpus: List[Dict[str, str]]) -> Dict[str, Any]:
    admin_key = generate_secure_admin_key()
    os.environ["NEXUS_ENV"] = "test"
    os.environ["NEXUS_ADMIN_KEY"] = admin_key
    os.environ["NEXUS_ENFORCE_ADMIN_AUTH"] = "true"
    os.environ["DISABLE_RATE_LIMIT"] = "1"
    reload_config()

    from fastapi.testclient import TestClient

    from api.main import app
    from api.shadow import reset_shadow_pipeline, set_shadow_pipeline

    tmp_dir = Path(tempfile.mkdtemp(prefix="phase6_api_bench_"))
    hdr = {"Authorization": f"Bearer {admin_key}"}
    salt = generate_secure_admin_key()
    pipe = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_dir / "esc.jsonl"),
        predictions_log_path=str(tmp_dir / "pred.jsonl"),
        reviews_log_path=str(tmp_dir / "rev.jsonl"),
        db_path=str(tmp_dir / "shadow.sqlite3"),
        pseudonymize=True,
        hmac_salt=salt,
        environment_mode="LOCAL_SIMULATION",
    )
    set_shadow_pipeline(pipe)
    results: Dict[str, Any] = {}
    try:
        with TestClient(app) as client:
            def _probe(method: str, path: str, n: int, json_fn=None, headers=None) -> Dict[str, Any]:
                lats: List[float] = []
                sizes: List[int] = []
                errs = 0
                for i in range(n):
                    t0 = time.perf_counter()
                    payload = json_fn(i) if json_fn else None
                    resp = client.request(method, path, json=payload, headers=headers)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    sizes.append(len(resp.content))
                    if resp.status_code >= 400:
                        errs += 1
                st = _stats(lats)
                st["mean_response_bytes"] = round(sum(sizes) / max(1, len(sizes)), 1)
                st["error_count"] = errs
                return st

            results["GET /health"] = _probe("GET", "/health", 60)
            results["GET /ready"] = _probe("GET", "/ready", 40)
            results["GET /shadow/health"] = _probe("GET", "/shadow/health", 60)
            results["POST /predict"] = _probe(
                "POST",
                "/predict",
                60,
                json_fn=lambda i: {"ticket": corpus[i]["text"]},
            )
            results["POST /shadow/ingest"] = _probe(
                "POST",
                "/shadow/ingest",
                40,
                json_fn=lambda i: {"ticket_id": f"P6-{i}", "text": corpus[i]["text"], "process_immediately": True},
                headers=hdr,
            )
            results["GET /shadow/metrics"] = _probe("GET", "/shadow/metrics", 40, headers=hdr)
            results["POST /shadow/review"] = _probe(
                "POST",
                "/shadow/review",
                20,
                json_fn=lambda i: {
                    "ticket_id": f"P6-{i}",
                    "reviewer_id": "bench_rev_1",
                    "agreed_with_prediction": True,
                },
                headers=hdr,
            )

            # Controlled low-concurrency burst on POST /predict (c=4, 24 calls)
            c_lats: List[float] = []

            def _one(i: int) -> float:
                t0 = time.perf_counter()
                r = client.post("/predict", json={"ticket": corpus[i]["text"]})
                assert r.status_code == 200
                return (time.perf_counter() - t0) * 1000.0

            with ThreadPoolExecutor(max_workers=4) as pool:
                c_lats = list(pool.map(_one, range(24)))
            results["POST /predict (concurrency=4, n=24)"] = _stats(c_lats)
    finally:
        reset_shadow_pipeline()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.environ.pop("DISABLE_RATE_LIMIT", None)

    return results


def benchmark_reliability_and_db_recovery() -> Dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="phase6_rel_bench_"))
    salt = generate_secure_admin_key()
    try:
        pipe = ShadowPipeline(
            predictor_fn=None,
            audit_log_path=str(tmp_dir / "esc.jsonl"),
            predictions_log_path=str(tmp_dir / "pred.jsonl"),
            reviews_log_path=str(tmp_dir / "rev.jsonl"),
            db_path=str(tmp_dir / "shadow.sqlite3"),
            pseudonymize=True,
            hmac_salt=salt,
            environment_mode="AUTHORIZED_STAGING",
        )

        # Ingest 40 records and time persistence
        import asyncio

        t0 = time.perf_counter()

        async def _run_batch() -> None:
            for i in range(40):
                st, ok = pipe.ingest_ticket(f"REL-{i}", f"Order issue number {i} double debit")
                if ok and st == "ENQUEUED":
                    item = await pipe.queue.get()
                    await pipe.process_item(item)
                    pipe.queue.task_done()

        asyncio.run(_run_batch())
        ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Online WAL backup
        t_b0 = time.perf_counter()
        backup_p = tmp_dir / "backup_shadow.sqlite3"
        b_res = pipe.backup_database(backup_p)
        backup_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)

        # Simulate primary corruption / loss & restore from backup
        (tmp_dir / "shadow.sqlite3").write_bytes(b"corrupted-header")
        shutil.copy2(backup_p, tmp_dir / "shadow.sqlite3")
        pipe_restored = ShadowPipeline(
            predictor_fn=None,
            audit_log_path=str(tmp_dir / "esc.jsonl"),
            predictions_log_path=str(tmp_dir / "pred.jsonl"),
            reviews_log_path=str(tmp_dir / "rev.jsonl"),
            db_path=str(tmp_dir / "shadow.sqlite3"),
            pseudonymize=True,
            hmac_salt=salt,
            environment_mode="AUTHORIZED_STAGING",
        )
        chain_after = pipe_restored.verify_audit_chain()
        dup_after_restore = pipe_restored.ingest_ticket("REL-0", "Order issue number 0 double debit")

        # Simulate audit chain tamper detection
        with sqlite3.connect(str(tmp_dir / "shadow.sqlite3")) as conn:
            conn.execute("UPDATE shadow_events SET ticket_id = 'tampered' WHERE seq = 1")
        tamper_detected = pipe_restored.verify_audit_chain()["valid"] is False

        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "batch_40_sqlite_wal_ms": ingest_ms,
            "online_wal_backup_ms": backup_ms,
            "backup_verification": b_res,
            "restored_processed_count": pipe_restored.metrics["processed_success"],
            "audit_chain_valid_after_restore": bool(chain_after["valid"]),
            "idempotent_replay_blocked_after_restore": dup_after_restore == ("DUPLICATE_DROPPED", False),
            "tamper_detected_after_mutation": tamper_detected,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    hw = get_hardware_info()
    corpus = _build_corpus()

    fallback_res = benchmark_fallback_engine(corpus)
    neural_res = benchmark_local_dual_stream_muril(corpus)
    api_res = benchmark_api_and_shadow_endpoints(corpus)
    rel_res = benchmark_reliability_and_db_recovery()

    perf_payload = {
        "schema_version": "nexus_phase6_benchmarks_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": "local_laptop_cpu_measured_not_production_sla",
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "hardware": hw,
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "fallback_engine": fallback_res,
        "local_dual_stream_muril_cpu": neural_res,
        "api_endpoints": api_res,
    }

    perf_out = ROOT / "evidence/performance/phase6_benchmark_results.json"
    rel_out = ROOT / "evidence/reliability/phase6_reliability_results.json"
    perf_out.parent.mkdir(parents=True, exist_ok=True)
    rel_out.parent.mkdir(parents=True, exist_ok=True)
    perf_out.write_text(json.dumps(perf_payload, indent=2) + "\n", encoding="utf-8")
    rel_out.write_text(json.dumps(rel_res, indent=2) + "\n", encoding="utf-8")

    print(
        f"Phase 6 Benchmarks DONE | FallbackP95={fallback_res['warm_latency']['p95_ms']}ms | "
        f"NeuralLocal={neural_res.get('executed')} (P95={neural_res.get('total_latency', {}).get('p95_ms')}ms) | "
        f"RestoreCount={rel_res['restored_processed_count']}"
    )


if __name__ == "__main__":
    main()
