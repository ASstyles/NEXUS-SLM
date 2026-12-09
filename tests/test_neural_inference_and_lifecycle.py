"""Integration and lifecycle tests for real PyTorch neural serving in NEXUS-SLM."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import api.middleware as api_mw
from nexus.research_runner import resolve_cached_hf_snapshot
from src.inference.engine import ClassifierInferenceEngine
from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier
from src.utils.config import reload_config
from src.utils.hashing import sha256_raw


def _build_tiny_wordpiece_tokenizer(tok_dir: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "mera": 4,
        "payment": 5,
        "refund": 6,
        "order": 7,
        "hack": 8,
        "urgent": 9,
        "help": 10,
        "invoice": 11,
        "please": 12,
        "cancel": 13,
        "खाता": 14,
        "हैक": 15,
    }
    wp = tokenizers.models.WordPiece(vocab=vocab, unk_token="[UNK]")
    tok = tokenizers.Tokenizer(wp)
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    tok_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(tok_dir))


def _save_dual_stream_fixture(
    ckpt_dir: Path,
    seed: int = 42,
    include_transformer: bool = True,
    cat_bias_idx: int = 0,
    high_conf_logit: float = 4.5,
) -> Path:
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    encoder = None
    hidden_size = 32
    ablation_mode = "full" if include_transformer else "char_script_only"

    if include_transformer:
        transformers = pytest.importorskip("transformers")
        enc_dir = ckpt_dir / "encoder"
        tok_dir = ckpt_dir / "tokenizer"
        _build_tiny_wordpiece_tokenizer(tok_dir)
        cfg = transformers.BertConfig(
            vocab_size=32,
            hidden_size=hidden_size,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        encoder = transformers.BertModel(cfg)
        enc_dir.mkdir(parents=True, exist_ok=True)
        encoder.save_pretrained(str(enc_dir))

    model = ScriptAwareDualStreamClassifier(
        encoder=encoder,
        hidden_size=hidden_size,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode=ablation_mode,
        proj_dim=32,
        dropout=0.0,
    )
    with torch.no_grad():
        model.cat_head.weight.zero_()
        model.cat_head.bias.fill_(-1.0)
        model.cat_head.bias[cat_bias_idx] = high_conf_logit
        model.prio_head.weight.zero_()
        model.prio_head.bias.fill_(-1.0)
        model.prio_head.bias[1] = 3.0  # medium
        model.risk_head.weight.zero_()
        model.risk_head.bias.fill_(-4.0)

    weights_path = ckpt_dir / "classifier_checkpoint.pt"
    torch.save(model.state_dict(), weights_path)

    cfg_payload = {
        "encoder_repo": "tiny-bert-local-fixture",
        "init_encoder_from_config_only": False,
        "local_files_only": True,
        "ablation_mode": ablation_mode,
        "fusion_type": "gated",
        "hidden_size": hidden_size,
        "proj_dim": 32,
        "num_categories": 14,
        "num_priorities": 4,
        "max_len": 48,
        "abstain_threshold": 0.55,
        "dropout": 0.0,
    }
    cfg_path = ckpt_dir / "classifier_config.json"
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    sha_map = {
        "classifier_checkpoint.pt": sha256_raw(weights_path),
        "classifier_config.json": sha256_raw(cfg_path),
    }
    (ckpt_dir / "manifest_sha256.json").write_text(json.dumps(sha_map, indent=2), encoding="utf-8")
    return ckpt_dir


def _setup_temp_telemetry_and_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_dirs: Dict[str, Path],
    active_version: str,
) -> None:
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("ACTIVE_MODEL_VERSION", active_version)
    monkeypatch.setenv("NEXUS_FALLBACK_ONLY", "false")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", "nexus-test-environment-key-min-32-chars-long")
    monkeypatch.setenv("NEXUS_STRICT_NEURAL_MODE", "false")
    monkeypatch.setenv("NEXUS_RATE_LIMIT_PER_MINUTE", "10000")
    monkeypatch.delenv("NEXUS_ADAPTER_PATH", raising=False)
    monkeypatch.setattr(api_main.telemetry, "log_file", tmp_path / "telemetry.jsonl")
    monkeypatch.setattr(api_main.telemetry, "write_failures", 0)
    reload_config()
    api_mw.reset_active_rate_limiter(10000)

    def _mock_get_model(version_name: str):
        path = model_dirs.get(version_name)
        if path is None:
            return None
        return {
            "version": version_name,
            "base_model": "tiny-bert-local-fixture",
            "quantization": "fp32",
            "model_hash": "fixture-sha256",
            "deployment_status": "STAGED",
            "dataset_version": "dataset_v5",
            "adapter_path": str(path),
            "evaluation_results": {},
        }

    monkeypatch.setattr(api_main.registry, "get_model", _mock_get_model)


def test_real_neural_classifier_serving_and_safety_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end serving integration test using real PyTorch weights + tokenizer + safety escalation."""
    torch = pytest.importorskip("torch")
    ckpt = _save_dual_stream_fixture(tmp_path / "ckpt_v1", seed=42, include_transformer=True, cat_bias_idx=7)
    _setup_temp_telemetry_and_registry(monkeypatch, tmp_path, {"neural-dual-v1": ckpt}, "neural-dual-v1")

    with TestClient(api_main.app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_json = ready.json()
        assert ready_json["ready"] is True
        assert ready_json["model_loaded"] is True
        assert ready_json["inference_mode"] == "neural"

        # Normal ticket uses calibrated neural probabilities and deterministic outputs
        r1 = client.post("/predict", json={"ticket": "Please send my monthly invoice copy for order 112"})
        r2 = client.post("/predict", json={"ticket": "Please send my monthly invoice copy for order 112"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.headers.get("X-Nexus-Inference-Mode") == "neural"
        b1, b2 = r1.json(), r2.json()
        assert b1["inference_mode"] == "neural"
        assert b1["model_version"] == "neural-dual-v1"
        assert b1["confidence_status"] == "calibrated_temperature"
        assert 0.55 <= b1["confidence"] <= 1.0
        assert b1["category"] == b2["category"] == "billing"
        assert b1["priority"] == b2["priority"]
        assert b1["confidence"] == b2["confidence"]

        # Fraud / security input must force human escalation even when neural head has high confidence & low risk_prob
        r_fraud = client.post("/predict", json={"ticket": "Urgent fraud! Someone hacked my account and stole OTP"})
        assert r_fraud.status_code == 200
        bf = r_fraud.json()
        assert bf["inference_mode"] == "neural"
        assert bf["requires_human"] is True
        assert bf["priority"] == "critical"

        # Optional CUDA verification when GPU runner is present
        if torch.cuda.is_available():
            gpu_eng = ClassifierInferenceEngine.from_checkpoint(
                ckpt, version_name="neural-cuda-check", device=torch.device("cuda:0")
            )
            gpu_pred = gpu_eng.predict("Please send invoice")
            assert gpu_pred.is_valid is True
            gpu_eng.close()

    # Graceful shutdown releases engine deterministically
    assert api_main.inference_engine is None


def test_model_lifecycle_swap_rollback_concurrency_and_failure_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify atomic rollback, concurrent swap isolation, corrupt/OOM rejection, timeouts, and NaN guard."""
    ckpt_v1 = _save_dual_stream_fixture(tmp_path / "v1", seed=42, include_transformer=False, cat_bias_idx=7, high_conf_logit=4.2)
    ckpt_v2 = _save_dual_stream_fixture(tmp_path / "v2", seed=99, include_transformer=False, cat_bias_idx=1, high_conf_logit=5.8)
    ckpt_corrupt = _save_dual_stream_fixture(tmp_path / "corrupt", seed=7, include_transformer=False)
    (ckpt_corrupt / "classifier_checkpoint.pt").write_bytes(b"CORRUPTED_BINARY_PAYLOAD")

    model_dirs = {
        "neural-v1": ckpt_v1,
        "neural-v2": ckpt_v2,
        "neural-corrupt": ckpt_corrupt,
        "unloaded-fallback": tmp_path / "does_not_exist",
    }
    _setup_temp_telemetry_and_registry(monkeypatch, tmp_path, model_dirs, "neural-v1")
    admin_hdr = {"Authorization": "Bearer nexus-test-environment-key-min-32-chars-long"}

    with TestClient(api_main.app) as client:
        # 1. Corrupt rollback target must fail closed with 503 and preserve active neural-v1
        fails_before = api_main.METRICS_COUNTERS["model_load_failures_total"]
        r_bad = client.post("/model/rollback?target_version=neural-corrupt", headers=admin_hdr)
        assert r_bad.status_code == 503
        assert api_main.METRICS_COUNTERS["model_load_failures_total"] > fails_before
        assert api_main.ACTIVE_VERSION == "neural-v1"
        assert api_main.inference_engine is not None

        # 2. Oversized checkpoint protection rejects without OOM
        monkeypatch.setenv("NEXUS_MAX_MODEL_BYTES", "64")
        fails_before_size = api_main.METRICS_COUNTERS["model_load_failures_total"]
        assert api_main.load_model_instance("neural-v2") is None
        assert api_main.METRICS_COUNTERS["model_load_failures_total"] > fails_before_size
        monkeypatch.delenv("NEXUS_MAX_MODEL_BYTES", raising=False)

        # 3. Concurrent inference during atomic rollback must NEVER mix v1 outputs with v2 version tag
        def _spam_predict(_i: int) -> Tuple[str, str]:
            resp = client.post("/predict", json={"ticket": "Please share invoice status update"})
            assert resp.status_code == 200
            d = resp.json()
            return d["model_version"], d["category"]

        def _do_swap() -> int:
            resp = client.post("/model/rollback?target_version=neural-v2", headers=admin_hdr)
            return resp.status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_spam_predict, i) for i in range(12)]
            swap_fut = pool.submit(_do_swap)
            futs.extend(pool.submit(_spam_predict, i + 100) for i in range(12))
            assert swap_fut.result() == 200
            observed = [f.result() for f in futs]

        for ver, cat in observed:
            if ver == "neural-v1":
                assert cat == "billing"
            elif ver == "neural-v2":
                assert cat == "refund_request"
            else:
                pytest.fail(f"Unexpected version observed: {ver}")

        # 4. Roll back cleanly v2 -> v1
        r_back = client.post("/model/rollback?target_version=neural-v1", headers=admin_hdr)
        assert r_back.status_code == 200
        assert r_back.json()["active_version"] == "neural-v1"

        # 5. strict_neural_mode with missing weights fails readiness (503) & refuses fallback rollback (503)
        monkeypatch.setenv("NEXUS_STRICT_NEURAL_MODE", "true")
        reload_config()
        r_strict_bad = client.post("/model/rollback?target_version=unloaded-fallback", headers=admin_hdr)
        assert r_strict_bad.status_code == 503
        assert api_main.ACTIVE_VERSION == "neural-v1"
        monkeypatch.setenv("NEXUS_STRICT_NEURAL_MODE", "false")
        reload_config()

        # 6. NaN / Inf / unexpected-label outputs fail closed deterministically (never confident safe decision)
        bad_outputs = [
            SimpleNamespace(category="billing", priority="low", language="english", confidence=float("nan"), requires_human=False, is_valid=True, latency_ms=1.2, raw_output="{}"),
            SimpleNamespace(category="billing", priority="low", language="english", confidence=float("inf"), requires_human=False, is_valid=True, latency_ms=1.2, raw_output="{}"),
            SimpleNamespace(category="hack_all", priority="low", language="english", confidence=0.99, requires_human=False, is_valid=True, latency_ms=1.2, raw_output="{}"),
        ]
        for poisoned in bad_outputs:
            poisoned_eng = SimpleNamespace(predict=lambda _txt, p=poisoned: p)
            monkeypatch.setattr(api_main, "inference_engine", poisoned_eng)
            rp = client.post("/predict", json={"ticket": "Check invoice number 88"})
            assert rp.status_code == 200
            bp = rp.json()
            assert bp["requires_human"] is True
            assert bp["confidence"] is None
            assert bp["confidence_status"] == "unavailable"
            assert math.isfinite(bp["latency_ms"])

        # 7. Inference timeout returns 504 cleanly
        import time

        def _slow_predict(_txt: str):
            time.sleep(0.25)
            return bad_outputs[0]

        monkeypatch.setenv("NEXUS_REQUEST_TIMEOUT_SECONDS", "0.05")
        reload_config()
        monkeypatch.setattr(api_main, "inference_engine", SimpleNamespace(predict=_slow_predict))
        r_timeout = client.post("/predict", json={"ticket": "Invoice delay inquiry"})
        assert r_timeout.status_code == 504
        assert r_timeout.json()["error_code"] == "REQUEST_TIMEOUT"
        monkeypatch.delenv("NEXUS_REQUEST_TIMEOUT_SECONDS", raising=False)
        reload_config()

        # 8. Missing manifest fails /ready closed (503)
        monkeypatch.setattr(
            api_main,
            "_MANIFEST_INTEGRITY_CACHE",
            {"verified": False, "issues": ["missing models/artifact_manifest.json"], "checked_at_utc": "2026-12-09T00:00:00+00:00"},
        )
        r_unready = client.get("/ready")
        assert r_unready.status_code == 503
        assert r_unready.json()["ready"] is False


@pytest.mark.neural
def test_opt_in_pinned_pretrained_hf_dual_stream_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Opt-in integration check using a real cached pretrained HF backbone with pinned snapshot SHA."""
    snap_dir = resolve_cached_hf_snapshot("l3cube-pune/hing-roberta")
    if not snap_dir:
        pytest.skip("Cached l3cube-pune/hing-roberta snapshot unavailable in HF hub cache.")

    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    snap_path = Path(snap_dir)
    pinned_rev = snap_path.name

    ckpt_dir = tmp_path / "hing_roberta_dual_stream"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    enc = transformers.AutoModel.from_pretrained(str(snap_path), local_files_only=True, trust_remote_code=False)
    hidden_size = int(getattr(enc.config, "hidden_size", 768))
    model = ScriptAwareDualStreamClassifier(
        encoder=enc,
        hidden_size=hidden_size,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode="full",
        proj_dim=256,
        dropout=0.0,
    )
    weights_path = ckpt_dir / "classifier_checkpoint.pt"
    torch.save(model.state_dict(), weights_path)
    cfg_payload = {
        "encoder_repo": str(snap_path),
        "pinned_hf_revision": pinned_rev,
        "local_files_only": True,
        "ablation_mode": "full",
        "fusion_type": "gated",
        "hidden_size": hidden_size,
        "proj_dim": 256,
        "max_len": 96,
        "abstain_threshold": 0.55,
        "dropout": 0.0,
        "integration_note": "Unfinetuned classifier head on real pretrained backbone to verify serving integration only.",
    }
    (ckpt_dir / "classifier_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    _setup_temp_telemetry_and_registry(monkeypatch, tmp_path, {"hing-roberta-integ": ckpt_dir}, "hing-roberta-integ")
    with TestClient(api_main.app) as client:
        for txt in (
            "Please email my subscription invoice copy.",
            "मेरा खाता तुरंत लॉक करें, किसी ने हैक कर लिया है।",
            "Bhai mera payment cut gaya par order confirm nahi hua!",
        ):
            r = client.post("/predict", json={"ticket": txt})
            assert r.status_code == 200
            data = r.json()
            assert data["inference_mode"] == "neural"
            assert data["confidence_status"] == "calibrated_temperature"
            assert 0.0 <= data["confidence"] <= 1.0
