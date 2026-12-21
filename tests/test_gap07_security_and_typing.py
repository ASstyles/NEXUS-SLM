"""GAP-07 regression tests for Bandit security remediation and Mypy type safety."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from api.middleware import get_active_rate_limiter_status
from src.evaluation.evaluator import NexusEvaluator
from src.evaluation.robustness import ROBUSTNESS_TEST_CASES, RobustnessBenchmark
from src.models.calibration import CalibrationEvaluator
from src.models.loader import (
    KNOWN_PINNED_HF_DATASET_REVISIONS,
    KNOWN_PINNED_HF_REVISIONS,
    ModelLoader,
    resolve_hf_revision,
)
from src.utils.config import AppConfig

HEX_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


@pytest.mark.unit
@pytest.mark.security
def test_known_hf_revisions_are_40_char_shas() -> None:
    """Every pinned model and dataset revision must be a 40-char lowercase SHA."""
    assert len(KNOWN_PINNED_HF_REVISIONS) >= 7
    assert len(KNOWN_PINNED_HF_DATASET_REVISIONS) >= 5
    for repo_id, sha in KNOWN_PINNED_HF_REVISIONS.items():
        assert HEX_SHA40_RE.match(sha), f"Invalid model SHA for {repo_id}: {sha}"
    for repo_id, sha in KNOWN_PINNED_HF_DATASET_REVISIONS.items():
        assert HEX_SHA40_RE.match(sha), f"Invalid dataset SHA for {repo_id}: {sha}"


@pytest.mark.unit
@pytest.mark.security
def test_resolve_hf_revision_models_datasets_and_local_paths(tmp_path: Path) -> None:
    """Verify revision resolution across remote models, datasets, explicit overrides, and local dirs."""
    assert resolve_hf_revision("google/muril-base-cased") == KNOWN_PINNED_HF_REVISIONS["google/muril-base-cased"]
    assert (
        resolve_hf_revision("PolyAI/banking77", repo_type="dataset")
        == KNOWN_PINNED_HF_DATASET_REVISIONS["PolyAI/banking77"]
    )
    assert resolve_hf_revision("google/muril-base-cased", explicit_revision="a" * 40) == "a" * 40
    assert resolve_hf_revision(str(tmp_path)) is None
    assert resolve_hf_revision("unknown/repo-id") is None


@pytest.mark.unit
@pytest.mark.security
def test_v5_builder_dataset_ids_all_pinned() -> None:
    """Verify every dataset used in nexus.v5_builder has a valid pinned 40-char SHA."""
    required_datasets = [
        "PolyAI/banking77",
        "hpe-ai/customer-complaints",
        "MohammadOthman/mo-customer-support-tweets-945k",
        "ml-hub/flipkart-reviews",
        "ai4bharat/IndicSentiment",
    ]
    for ds_id in required_datasets:
        rev = resolve_hf_revision(ds_id, repo_type="dataset")
        assert rev is not None and HEX_SHA40_RE.match(rev)


@pytest.mark.unit
@pytest.mark.security
def test_app_config_safe_default_localhost_and_container_override() -> None:
    """AppConfig binds to 127.0.0.1 by default while respecting explicit HOST/NEXUS_HOST overrides."""
    stripped = {k: v for k, v in os.environ.items() if k not in {"HOST", "NEXUS_HOST", "API_HOST"}}
    with patch.dict(os.environ, stripped, clear=True):
        default_cfg = AppConfig()
        assert default_cfg.host == "127.0.0.1"

    with patch.dict(os.environ, {**stripped, "HOST": "0.0.0.0"}, clear=True):
        docker_cfg = AppConfig()
        assert docker_cfg.host == "0.0.0.0"

    with patch.dict(os.environ, {**stripped, "HOST": "0.0.0.0", "NEXUS_HOST": "127.0.0.2"}, clear=True):
        explicit_cfg = AppConfig()
        assert explicit_cfg.host == "127.0.0.2"


@pytest.mark.unit
def test_rate_limiter_status_strict_rejections_type_safety() -> None:
    """Ensure get_active_rate_limiter_status narrows non-numeric or missing counters cleanly."""

    class _FakeLimiter:
        def get_status(self) -> dict[str, object]:
            return {
                "backend": "memory",
                "mode": "local",
                "healthy": True,
                "degraded": False,
                "strict_rejections": "7",
            }

    with patch("api.middleware._active_rate_limiter_instance", new=_FakeLimiter()):
        st = get_active_rate_limiter_status()
        assert isinstance(st["rate_limit_rejections_total"], int)
        assert st["rate_limit_rejections_total"] >= 7


@pytest.mark.unit
def test_typing_remediation_runtime_parity(tmp_path: Path) -> None:
    """Exercise classes and helpers whose typing was hardened in GAP-07 without altering runtime behavior."""
    cal = CalibrationEvaluator.compute_ece([0.9, 0.2, 0.85], [True, False, True], num_bins=5)
    assert 0.0 <= float(cal["ece"]) <= 1.0

    test_file = tmp_path / "mini_test.jsonl"
    test_file.write_text(
        json.dumps(
            {
                "text": "Payment deducted twice",
                "category": "payment_failure",
                "priority": "high",
                "language": "english",
                "requires_human": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evaluator = NexusEvaluator(test_dataset_path=str(test_file), output_dir=str(tmp_path / "eval_out"))
    res = evaluator.evaluate(
        lambda _text: SimpleNamespace(
            category="payment_failure",
            priority="high",
            language="english",
            requires_human=True,
            confidence=0.95,
            is_valid=True,
            latency_ms=1.2,
        ),
        model_name="gap07-unit-check",
    )
    assert res["category_accuracy"] == 1.0

    rob = RobustnessBenchmark(output_dir=str(tmp_path / "rob_out")).run_benchmark(
        lambda _text: SimpleNamespace(category="payment_failure", confidence=0.9, is_valid=True)
    )
    assert len(ROBUSTNESS_TEST_CASES) > 0
    assert isinstance(rob["subsets"], dict)


@pytest.mark.unit
@pytest.mark.security
def test_security_and_typing_script_secret_and_config_checks() -> None:
    """Validate lightweight helpers inside scripts/ci/run_security_and_typing_checks.py."""
    from scripts.ci.run_security_and_typing_checks import REPO_ROOT, _check_config_defaults, _run_secret_scan

    sec = _run_secret_scan(REPO_ROOT)
    assert sec["passed"] is True, f"Unexpected secret scan matches: {sec['matches']}"

    cfg = _check_config_defaults()
    assert cfg["passed"] is True
    assert cfg["default_host"] == "127.0.0.1"


@pytest.mark.unit
@pytest.mark.security
def test_model_loader_passes_pinned_revision_and_safe_trust_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ModelLoader.load_tokenizer passes a 40-char pinned revision and trust_remote_code=False."""
    fake_tok = MagicMock()
    fake_tok.pad_token = "<pad>"
    if sys.modules.get("transformers") is None:
        try:
            if "transformers" in sys.modules and sys.modules["transformers"] is None:
                raise ImportError("transformers disabled")
            __import__("transformers")
        except ImportError:
            stub_mod = ModuleType("transformers")
            stub_mod.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tok)  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "transformers", stub_mod)
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok) as mock_from_pretrained:
        tok = ModelLoader.load_tokenizer("google/muril-base-cased")
        assert tok is fake_tok
        _, kwargs = mock_from_pretrained.call_args
        assert kwargs["revision"] == KNOWN_PINNED_HF_REVISIONS["google/muril-base-cased"]
        assert kwargs["trust_remote_code"] is False

