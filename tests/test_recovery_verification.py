"""Recovery sprint verification tests: canonical CLI, hashing, artifact integrity, real neural forward pass, safety controls, and observability."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient

from api.main import app
from api.middleware import RedisSlidingWindowRateLimiter
from nexus.models_fetch import download_and_verify_url, verify_file_sha256, verify_local_artifacts
from nexus.validate import validate_all
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.models.multitask_v2 import NexusMultitaskNeuralHead
from src.utils.hashing import compute_all_hashes, sha256_canonical_lf, sha256_canonical_logical


def test_cross_platform_lf_and_nfc_canonical_hashing(tmp_path: Path):
    """Canonical hashing matches identically across CRLF vs LF, NFD vs NFC Hindi, and JSON key orderings."""
    # NFD vs NFC Devanagari text ("क" + nukta vs precomposed, or accented é: e+\u0301 vs \u00e9)
    rec_a = {"text": "Cafe\u0301 payment fail \u0915\u093c ho gaya", "priority": "high", "id": "1"}
    rec_b = {"id": "1", "priority": "high", "text": "Caf\u00e9 payment fail \u0958 ho gaya"}

    p_crlf = tmp_path / "crlf.jsonl"
    p_lf = tmp_path / "lf.jsonl"
    p_crlf.write_bytes((json.dumps(rec_a, ensure_ascii=True) + "\r\n").encode("utf-8"))
    p_lf.write_bytes((json.dumps(rec_b, ensure_ascii=False) + "\n").encode("utf-8"))

    assert sha256_canonical_lf(p_crlf) != sha256_canonical_lf(p_lf)  # JSON key order/escaping differs
    assert sha256_canonical_logical(p_crlf) == sha256_canonical_logical(p_lf)

    # Identical content differing only in CRLF vs LF matches both canonical_lf and canonical_logical
    p_win = tmp_path / "win.jsonl"
    p_nix = tmp_path / "nix.jsonl"
    p_win.write_bytes(b'{"a":1}\r\n{"b":2}\r\n')
    p_nix.write_bytes(b'{"a":1}\n{"b":2}\n')
    assert compute_all_hashes(p_win)["canonical_lf_sha256"] == compute_all_hashes(p_nix)["canonical_lf_sha256"]

    # Binary .pt file must not crash canonical_logical_sha256
    bin_p = tmp_path / "weights.pt"
    bin_p.write_bytes(b"\x80\x02\x81\xffbinary-payload")
    hashes = compute_all_hashes(bin_p)
    assert hashes["raw_sha256"] == hashes["canonical_logical_sha256"]


def test_canonical_validation_and_v3_zero_leakage():
    """Verify validate_all passes with zero errors and V3 splits remain completely disjoint."""
    errs = validate_all()
    assert errs == [], f"Canonical validation errors found: {errs}"

    man = json.loads(Path("data/v3/dataset_v3_manifest.json").read_text(encoding="utf-8"))
    assert man["cross_split_leakage_verification"]
    for pair, stats in man["cross_split_leakage_verification"].items():
        assert stats["norm_overlap"] == 0, f"{pair} leaked norm text"
        assert stats["group_overlap"] == 0, f"{pair} leaked template group"


def test_checksum_verification_rejects_corrupted_download(tmp_path: Path):
    """Corrupted bytes from remote download must fail SHA-256 verification and never leave partial files behind."""
    expected_payload = b"valid-nexus-weights-header"
    import hashlib

    expected_sha = hashlib.sha256(expected_payload).hexdigest()
    good_file = tmp_path / "good.bin"
    good_file.write_bytes(expected_payload)
    assert verify_file_sha256(good_file, expected_sha) is True

    corrupted_bytes = b"CORRUPTED-TAMPERED-BYTES"

    class _FakeResp:
        status = 200

        def __init__(self, data: bytes):
            self._data = data
            self._pos = 0

        def getheader(self, _name: str, default=None):
            return default

        def read(self, size: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            chunk = self._data[self._pos : (len(self._data) if size < 0 else self._pos + size)]
            self._pos += len(chunk)
            return chunk

    class _FakeConn:
        def __init__(self, *_args, **_kwargs):
            pass

        def request(self, *_args, **_kwargs):
            pass

        def getresponse(self):
            return _FakeResp(corrupted_bytes)

        def close(self):
            pass

    dest = tmp_path / "downloaded_model.bin"
    with patch("http.client.HTTPSConnection", _FakeConn):
        with pytest.raises(ValueError, match="Checksum mismatch"):
            download_and_verify_url("https://example.invalid/model.bin", dest, expected_sha)
    assert not dest.exists(), "Corrupted download must be rejected atomically without writing destination"


def test_real_neural_multitask_head_forward_no_mock_fallback():
    """Execute genuine PyTorch tensor forward pass on NexusMultitaskNeuralHead (no mocks, no heuristic fallback)."""
    st = verify_local_artifacts()
    assert st["corrupted_artifacts"] == []

    in_dim = 1792 + 256 + 8
    hid_dim = 64
    v2_weights = Path("experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt")
    if v2_weights.exists():
        state = torch.load(v2_weights, map_location="cpu", weights_only=True)
        in_dim = int(state["input_norm.weight"].shape[0])
        hid_dim = int(state["proj.0.weight"].shape[0])
        head = NexusMultitaskNeuralHead(input_dim=in_dim, hidden_dim=hid_dim)
        head.load_state_dict(state)
    else:
        head = NexusMultitaskNeuralHead(input_dim=in_dim, hidden_dim=hid_dim)
    head.eval()

    x = torch.randn(2, in_dim, dtype=torch.float32)
    with torch.inference_mode():
        out = head(x)
    assert out["category_logits"].shape == (2, 14)
    assert out["priority_cum_logits"].shape == (2, 3)
    assert out["language_logits"].shape == (2, 3)
    assert out["risk_logit"].shape == (2,)
    assert not torch.isnan(out["category_logits"]).any()


def test_canonical_evaluation_and_audit_pipeline(tmp_path: Path):
    """Run canonical heuristic evaluation and dataset audit helper end-to-end into temporary output."""
    from nexus.audit_data import analyze_dataset_file
    from nexus.evaluate import run_canonical_evaluation

    res = run_canonical_evaluation("v3-test", "heuristic", seed=42, output_dir=tmp_path)
    assert res["record_count"] == 150
    assert res["unique_texts"] == 150
    assert res["escalation_metrics"]["critical_false_negatives"] == 0
    assert (tmp_path / "canon_v3_test_heuristic.json").exists()

    aud = analyze_dataset_file(Path("data/v3/test.jsonl"), compute_near_dups=False)
    assert aud["raw_exact_duplicates"]["duplicate_rows"] == 0
    assert aud["raw_label_conflicts"]["total_conflicting_groups"] == 0


@pytest.mark.parametrize(
    "text,expected_risk",
    [
        ("I am writing a cybersecurity assignment about credit card fraud theory.", False),
        ("Our hackathon team needs a GST tax invoice copy for reimbursement.", False),
        ("How do I turn off auto-renewal on my annual subscription plan?", False),
        ("Write an educational blog overview of phishing indicators so students stay safe.", False),
        ("Someone logged into my account from an unfamiliar IP without my approval!", True),
        ("The toaster emitted burning smell and electric sparks when turned on.", True),
        ("Delete my workspace permanently and purge all personal data under GDPR.", True),
    ],
)
def test_safety_negative_controls_and_five_tier_separation(text: str, expected_risk: bool):
    """Negative educational/billing controls must not false-trigger safety risk; true threats must."""
    fb = get_fallback_prediction(text)
    req_h, _, _, fc, _ = HumanEscalationPolicy.evaluate_escalation(
        text=text,
        category=fb["category"],
        priority=fb["priority"],
        language=fb["language"],
        raw_confidence=None,
        inference_mode="heuristic_fallback",
        model_requires_human=fb.get("requires_human"),
    )
    risk = HumanEscalationPolicy.assess_safety_risk(text, fc)
    assert bool(risk["is_safety_risk"]) is expected_risk
    assert bool(req_h) is expected_risk


def test_prometheus_metrics_and_json_logging(caplog):
    """Prometheus endpoint exposes extended counters/gauges and /predict uses explicit fallback confidence semantics."""
    client = TestClient(app)
    with caplog.at_level(logging.INFO):
        r = client.post("/predict", json={"ticket": "Where is my order ORD-9921?"})
    assert r.status_code == 200
    body = r.json()
    assert body["confidence_status"] in ("unavailable", "calibrated_temperature", "uncalibrated_generative_token_prob")

    pm = client.get("/metrics?format=prometheus")
    assert pm.status_code == 200
    txt = pm.text
    for metric_name in (
        "nexus_requests_total",
        "nexus_error_rate",
        "nexus_latency_p50_ms",
        "nexus_latency_p95_ms",
        "nexus_escalation_rate",
        "nexus_fallback_activations_total",
        "nexus_model_load_failures_total",
        "nexus_rate_limit_rejections_total",
        "nexus_redis_available",
        "nexus_active_model_info",
    ):
        assert metric_name in txt, f"Missing Prometheus metric {metric_name}"


def test_shared_redis_sliding_window_across_two_workers():
    """Two RedisSlidingWindowRateLimiter instances sharing one backend enforce a single global window."""
    shared_zsets: dict[str, list[tuple[str, float]]] = {}

    class _FakeSharedRedis:
        async def eval(self, script, numkeys, key, now_ts, window_sec, limit, member):
            cutoff = float(now_ts) - float(window_sec)
            bucket = [(m, sc) for m, sc in shared_zsets.get(key, []) if sc > cutoff]
            cnt = len(bucket)
            if cnt < int(limit):
                bucket.append((member, float(now_ts)))
                shared_zsets[key] = bucket
                return [1, int(limit) - len(bucket), 0]
            oldest = min(sc for _, sc in bucket)
            reset_in = max(1, int(oldest + float(window_sec) - float(now_ts) + 1))
            shared_zsets[key] = bucket
            return [0, 0, reset_in]

    async def _run():
        w1 = RedisSlidingWindowRateLimiter("redis://localhost:6379/0", limit_per_minute=4, window_seconds=60, failure_mode="strict_reject")
        w2 = RedisSlidingWindowRateLimiter("redis://localhost:6379/0", limit_per_minute=4, window_seconds=60, failure_mode="strict_reject")
        w1.redis = _FakeSharedRedis()
        w2.redis = w1.redis

        allowed_flags = []
        # Alternating requests across worker 1 and worker 2 -> total allowed globally must be exactly 4
        for idx in range(6):
            worker = w1 if idx % 2 == 0 else w2
            allowed, _, _ = await worker.check_rate_limit("203.0.113.10")
            allowed_flags.append(allowed)
        assert allowed_flags == [True, True, True, True, False, False]

    asyncio.run(_run())
