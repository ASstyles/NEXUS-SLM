"""Unit & synthetic integration tests for GAP-02A Kaggle open-weight Hugging Face evaluation backend.

All tests execute locally on CPU using isolated `tmp_path` directories and clearly marked
TEST_FIXTURE synthetic inference hooks. Zero model downloads, zero Kaggle uploads, zero commercial API calls.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evaluation.ai_judge.adapters import (
    JudgeConfig,
    build_judge_adapter,
    check_judge_independence,
    load_judge_configs,
)
from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter, probe_kaggle_gpu_environment
from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file
from evaluation.inter_annotator_agreement import CSV_COLUMNS


def _write_synthetic_pilot_csv(csv_path: Path, n_rows: int = 24) -> None:
    cohorts = ["english", "hindi", "hinglish"]
    rows = []
    for i in range(n_rows):
        c = cohorts[i % 3]
        rows.append(
            {col: "" for col in CSV_COLUMNS}
            | {
                "sample_id": f"kag_test_{i + 1:03d}",
                "split": "natural_test",
                "cohort": c,
                "anonymized_ticket": (
                    f"TEST_FIXTURE {c} ticket #{i + 1}: UPI payment failed and card 4111-2222-3333-4444 charged twice"
                ),
                "ground_truth_category": "payment_failure",
                "ground_truth_priority": "high",
                "ground_truth_language": c,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "true",
                "adjudication_status": "PENDING",
            }
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _write_synthetic_frozen_predictions(path: Path, n_rows: int = 24) -> None:
    models: Dict[str, Any] = {}
    for mkey, cat in (
        ("hing_roberta_cls", "payment_failure"),
        ("muril_cls", "payment_failure"),
        ("dual_stream_gated_muril", "billing"),
        ("dual_stream_concat_muril", "payment_failure"),
    ):
        models[mkey] = {
            "predictions_by_sample_id": {
                f"kag_test_{i + 1:03d}": {"pred_cat": cat, "pred_prio": "high", "esc": True, "conf": 0.88}
                for i in range(n_rows)
            }
        }
    path.write_text(json.dumps({"models": models}), encoding="utf-8")


def test_kaggle_config_independence_licenses_and_notebook_safety():
    judges, controls = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
    assert len(judges) == 3
    assert controls["sequential_model_loading"] is True
    assert controls["pilot_max_samples"] == 20
    assert controls["full_max_samples"] == 300
    assert controls["max_cost_usd"] == 0.0

    ind = check_judge_independence(judges)
    assert ind["distinct_model_families"] == 3
    assert ind["has_shared_model_family"] is False

    expected_models = {
        "judge_a": ("Qwen/Qwen2.5-7B-Instruct", "qwen25", "a09a35458c702b33eeacc393d103063234e8bc28", "Apache-2.0"),
        "judge_b": ("arcee-ai/AFM-4.5B", "arcee", "e84d19711eca5817c1608cb344d931bf05c966dd", "Apache-2.0"),
        "judge_c": ("zai-org/glm-4-9b-chat-hf", "glm", "8599336fc6c125203efb2360bfaf4c80eef1d1bf", "glm-4-9b-license"),
    }
    for j in judges:
        exp_id, exp_fam, exp_rev, exp_lic = expected_models[j.judge_id]
        assert j.model_id == exp_id
        assert j.model_family == exp_fam
        assert j.revision == exp_rev
        assert j.tokenizer_revision == exp_rev
        assert j.license_name == exp_lic
        assert j.provider == "kaggle_hf"
        assert j.api_key_env == ""
        assert j.gated is False
        assert j.trust_remote_code is False
        assert j.torch_dtype == "float16"
        adapter = build_judge_adapter(j)
        assert isinstance(adapter, KaggleHFJudgeAdapter)

    nb_path = Path("evaluation/ai_judge/kaggle/nexus_ai_judge_evaluation.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Qwen/Qwen2.5-7B-Instruct" in full_src
    assert "arcee-ai/AFM-4.5B" in full_src
    assert "zai-org/glm-4-9b-chat-hf" in full_src
    assert "Built with glm-4" in full_src
    assert "EXTERNAL_PROCESSING_AUTHORIZED = False" in full_src
    assert "PILOT_MODE = True" in full_src
    assert "ALLOW_FULL_300_RUN = False" in full_src
    assert "OPENAI_API_KEY" not in full_src
    assert "ANTHROPIC_API_KEY" not in full_src


@pytest.mark.neural
def test_kaggle_judge_families_registered_in_transformers():
    # Verify all three model families are natively registered in Transformers without remote code
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    assert CONFIG_MAPPING_NAMES.get("qwen2") == "Qwen2Config"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("qwen2") == "Qwen2ForCausalLM"
    assert CONFIG_MAPPING_NAMES.get("arcee") == "ArceeConfig"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("arcee") == "ArceeForCausalLM"
    assert CONFIG_MAPPING_NAMES.get("glm") == "GlmConfig"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("glm") == "GlmForCausalLM"


def test_gpu_probe_and_fail_closed_gates(tmp_path: Path, monkeypatch):
    probe = probe_kaggle_gpu_environment()
    assert "cuda_available" in probe
    assert "recommended_precision" in probe
    assert "quantization_4bit_ready" in probe

    csv_path = tmp_path / "syn.csv"
    frozen_path = tmp_path / "frozen.json"
    out_dir = tmp_path / "out"
    _write_synthetic_pilot_csv(csv_path, n_rows=6)
    _write_synthetic_frozen_predictions(frozen_path, n_rows=6)

    # Mock no CUDA GPU available -> adapter must not claim GPU readiness
    monkeypatch.setattr(
        "evaluation.ai_judge.kaggle_backend.probe_kaggle_gpu_environment",
        lambda: {
            "is_kaggle_runtime": False,
            "torch_available": True,
            "torch_version": "2.5.0",
            "transformers_available": True,
            "transformers_version": "4.57.6",
            "accelerate_available": True,
            "accelerate_version": "1.0.0",
            "bitsandbytes_available": False,
            "bitsandbytes_version": None,
            "huggingface_hub_version": "0.28.0",
            "cuda_available": False,
            "cuda_version": None,
            "cuda_compatible": False,
            "device_count": 0,
            "devices": [],
            "total_cluster_vram_gb": 0.0,
            "bf16_supported": False,
            "recommended_precision": "float32",
            "quantization_4bit_ready": False,
            "ready_for_gpu_inference": False,
        },
    )
    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "true")
    ev_no_gpu = MultiJudgeEvaluator(
        csv_path=csv_path,
        frozen_predictions_path=frozen_path,
        config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
        output_dir=out_dir,
        is_test_fixture=True,
    )
    res_no_gpu = ev_no_gpu.run(dry_run=False, max_samples=3)
    assert res_no_gpu["manifest"]["run_status"] == "BLOCKED_RUNTIME_GPU_CONFIGURATION"
    assert res_no_gpu["manifest"]["execution_metrics"]["logical_evaluations_this_run"] == 0

    # Dataset SHA-256 mismatch must fail closed
    ev_bad_sha = MultiJudgeEvaluator(
        csv_path=csv_path,
        frozen_predictions_path=frozen_path,
        config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
        output_dir=out_dir,
        expected_dataset_sha256="0" * 64,
        is_test_fixture=True,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ev_bad_sha.run(dry_run=True)


def test_sequential_judge_loading_pilot_resume_and_full_reports(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "syn_24.csv"
    frozen_path = tmp_path / "frozen_24.json"
    out_dir = tmp_path / "pilot_out"
    _write_synthetic_pilot_csv(csv_path, n_rows=24)
    _write_synthetic_frozen_predictions(frozen_path, n_rows=24)
    expected_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    judges, _ = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
    lifecycle_events: List[str] = []

    class TrackingKaggleAdapter(KaggleHFJudgeAdapter):
        def open_session(self) -> Dict[str, Any]:
            lifecycle_events.append(f"open:{self.config.judge_id}")
            return super().open_session()

        def close_session(self):
            res = super().close_session()
            if res is not None:
                lifecycle_events.append(f"close:{self.config.judge_id}")
            return res

    def _infer(cfg: JudgeConfig, prompt: str, attempt: int) -> Dict[str, Any]:
        sid = [ln for ln in prompt.splitlines() if ln.startswith("Sample ID:")][0].split("Sample ID:", 1)[1].strip()
        # Fail permanently on kag_test_002 for judge_c to test retry + failed report
        if cfg.judge_id == "judge_c" and sid == "kag_test_002":
            return {"raw_text": "not json", "input_tokens": 120, "output_tokens": 10}
        # 3-way disagreement on kag_test_003
        cat = "payment_failure"
        if sid == "kag_test_003":
            cat = {"judge_a": "payment_failure", "judge_b": "billing", "judge_c": "fraud_report"}[cfg.judge_id]
        return {
            "raw_text": json.dumps(
                {
                    "sample_id": sid,
                    "predicted_category": cat,
                    "predicted_priority": "high",
                    "requires_human": True,
                    "confidence": 0.9,
                    "evidence_justification": "TEST_FIXTURE synthetic double debit ticket.",
                    "abstained": False,
                }
            ),
            "input_tokens": 200,
            "output_tokens": 48,
        }

    # Verify fail-closed authorization even with test transport
    monkeypatch.delenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", raising=False)
    adapters_a = [
        TrackingKaggleAdapter(cfg, max_retries=1, seed=42, inference_fn=_infer, allow_test_transport=True)
        for cfg in judges
    ]
    ev_blocked = MultiJudgeEvaluator(
        csv_path=csv_path,
        frozen_predictions_path=frozen_path,
        output_dir=out_dir,
        adapters=adapters_a,
        is_test_fixture=True,
        expected_dataset_sha256=expected_sha,
    )
    out_blocked = ev_blocked.run(dry_run=False, pilot=True)
    assert out_blocked["manifest"]["run_status"] == "BLOCKED_EXTERNAL_AUTHORIZATION"
    assert lifecycle_events == []

    # Approve and run interrupted partial pilot (stop after 25 requests -> judge_a 20/20 + judge_b 5/20)
    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "true")
    out_part = ev_blocked.run(dry_run=False, pilot=True, max_requests=25, max_cost_usd=0.0)
    assert out_part["manifest"]["run_status"] == "PARTIAL_CHECKPOINTED_STOPPED"
    assert out_part["manifest"]["execution_metrics"]["logical_evaluations_this_run"] == 25
    assert lifecycle_events == ["open:judge_a", "close:judge_a", "open:judge_b", "close:judge_b"]

    # Resume pilot: judge_a has 0 pending so must NOT be opened again; judge_b runs 15; judge_c runs 20
    lifecycle_events.clear()
    out_pilot = ev_blocked.run(dry_run=False, pilot=True, max_requests=100, max_cost_usd=0.0)
    assert out_pilot["manifest"]["run_status"] == "PILOT_COMPLETE"
    assert out_pilot["manifest"]["selected_sample_count"] == 20
    assert out_pilot["manifest"]["execution_metrics"]["total_persisted_records"] == 60
    assert out_pilot["manifest"]["execution_metrics"]["actual_cost_usd"] == 0.0
    assert lifecycle_events == ["open:judge_b", "close:judge_b", "open:judge_c", "close:judge_c"]

    # Verify research integrity & reporting outputs
    m = out_pilot["manifest"]
    assert m["backend_mode"] == "kaggle_open_weight_hf"
    assert m["original_human_track_status"] == "GAP-02: NOT_COMPLETED (0/300)"
    assert m["primary_candidate_status"] == "hing_roberta_cls: EXPERIMENTAL_NOT_PROMOTED"

    agr = out_pilot["agreement_report"]
    assert set(agr["per_judge_summary"].keys()) == {"judge_a", "judge_b", "judge_c"}
    assert agr["per_judge_summary"]["judge_c"]["invalid_schema_count"] == 1
    assert agr["tasks"]["category"]["three_way_disagreement_unresolved_count"] == 1

    mc = out_pilot["model_comparison"]
    assert mc["vs_verified_original_reference"]["status"] == "BLOCKED_REFERENCE_LABEL_PROVENANCE"
    assert mc["vs_llm_judge_majority"]["status"] == "EVALUATED"
    up_ref = mc["vs_unverified_upstream_reference_with_provenance_caveats"]
    assert up_ref["status"] == "EVALUATED_WITH_UNVERIFIED_UPSTREAM_PROVENANCE_CAVEAT"
    assert up_ref["verified_human_gold_labels"] == 0

    assert (out_dir / "runtime_gpu_report.json").exists()
    assert (out_dir / "failed_and_unresolved.json").exists()
    assert (out_dir / "evaluation_summary.md").exists()
    assert "Built with glm-4" in (out_dir / "evaluation_summary.md").read_text(encoding="utf-8")
    failed = json.loads((out_dir / "failed_and_unresolved.json").read_text(encoding="utf-8"))
    assert failed["counts"]["failed_evaluations"] == 1
    assert failed["counts"]["unresolved_disagreement_samples"] == 1

    chk = write_checksums_file(
        out_dir,
        [
            "run_manifest.json",
            "judge_predictions.jsonl",
            "agreement_report.json",
            "disagreements.csv",
            "model_comparison.json",
            "runtime_gpu_report.json",
            "failed_and_unresolved.json",
            "evaluation_summary.md",
        ],
    )
    assert len([ln for ln in chk.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 8


def test_synthetic_qualification_suite_and_phi4_rope_check(tmp_path: Path, monkeypatch):
    from evaluation.ai_judge.synthetic_qualification import (
        SYNTHETIC_QUALIFICATION_FIXTURES,
        run_synthetic_qualification,
    )

    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "false")
    assert len(SYNTHETIC_QUALIFICATION_FIXTURES) == 9
    expected_map = {f["sample_id"]: f for f in SYNTHETIC_QUALIFICATION_FIXTURES}
    judges, _ = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")

    def _qual_infer(cfg: JudgeConfig, prompt: str, attempt: int) -> Dict[str, Any]:
        sid = [ln for ln in prompt.splitlines() if ln.startswith("Sample ID:")][0].split("Sample ID:", 1)[1].strip()
        exp = expected_map[sid]
        return {
            "raw_text": json.dumps(
                {
                    "sample_id": sid,
                    "predicted_category": exp["expected_category"],
                    "predicted_priority": exp["expected_priority"],
                    "requires_human": exp["expected_requires_human"],
                    "confidence": 0.93,
                    "evidence_justification": "TEST_FIXTURE synthetic qualification rationale.",
                    "abstained": False,
                }
            ),
            "input_tokens": 190,
            "output_tokens": 44,
        }

    adapters = [
        KaggleHFJudgeAdapter(cfg, max_retries=1, seed=42, inference_fn=_qual_infer, allow_test_transport=True)
        for cfg in judges
    ]
    qual_dir = tmp_path / "qual_out"
    qual = run_synthetic_qualification(output_dir=qual_dir, adapters=adapters, seed=42)
    assert qual["status"] == "SYNTHETIC_QUALIFICATION_COMPLETE"
    assert qual["qualification_label"] == "SYNTHETIC_QUALIFICATION_ONLY"
    assert qual["synthetic_only"] is True
    assert qual["real_dataset_accessed"] is False
    assert qual["external_processing_approved"] is False
    for fname in (
        "gpu_environment.json",
        "model_loading_report.json",
        "runtime_gpu_report.json",
        "synthetic_predictions.jsonl",
        "synthetic_qualification_report.json",
        "synthetic_qualification_summary.md",
        "failed_requests.json",
        "checksums.sha256",
    ):
        assert (qual_dir / fname).exists()
    for jid in ("judge_a", "judge_b", "judge_c"):
        jres = qual["per_judge"][jid]
        assert jres["overall"]["valid_json_rate_pct"] == 100.0
        assert jres["overall"]["category_accuracy"] == 1.0
        assert set(jres["by_cohort"].keys()) == {"english", "hindi", "hinglish"}
        assert "gpu_assignment" in jres["runtime_and_vram"]
        assert "per_device" in jres["runtime_and_vram"]["vram_after_unload"]

    # Also verify adapters=None path loads judge_config.kaggle.yaml cleanly and fails closed on CPU without crashing
    blocked_default = run_synthetic_qualification(config_path="evaluation/ai_judge/judge_config.kaggle.yaml")
    assert blocked_default["status"] == "BLOCKED_RUNTIME_GPU_CONFIGURATION"


@pytest.mark.neural
def test_phi3_config_rejects_four_key_rope_scaling_without_remote_code():
    # Verify Transformers 4.x Phi3Config rejects 4-key rope_scaling (reason Phi-4-mini needed custom code pre-v5),
    # while Transformers >= 5.0 natively supports `original_max_position_embeddings`.
    import transformers
    from transformers.models.phi3.configuration_phi3 import Phi3Config

    major_ver = int(str(transformers.__version__).split(".", 1)[0])
    kwargs = dict(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        partial_rotary_factor=0.75,
        rope_scaling={
            "type": "su",
            "long_factor": [1.0] * 12,
            "short_factor": [1.0] * 12,
            "original_max_position_embeddings": 4096,
        },
    )
    if major_ver < 5:
        with pytest.raises(ValueError, match="three fields"):
            Phi3Config(**kwargs)
    else:
        cfg = Phi3Config(**kwargs)
        assert cfg.rope_scaling is not None


def test_afm_use_cache_batched_resume_and_clean_full_fail_closed(tmp_path: Path, monkeypatch):
    judges, _ = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
    by_id = {j.judge_id: j for j in judges}
    assert by_id["judge_b"].use_cache is True
    assert by_id["judge_a"].use_cache is None
    assert by_id["judge_c"].use_cache is None

    # Verify fail-closed Phase D batch orchestrator refuses clean_full_v1 upload when unauthorized
    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "false")
    from evaluation.ai_judge.kaggle.submit_clean_full_evaluation import build_batch_execution_plan

    plan = build_batch_execution_plan()
    assert plan["external_processing_approved"] is False
    assert plan["execution_gate_status"] == "BLOCKED_EXTERNAL_AUTHORIZATION"
    assert plan["total_expected_evaluations"] == 900
    assert len(plan["batches"]) == 3

    # Verify per-judge batch execution + checkpoint resume cleanly reaches PILOT_COMPLETE on synthetic CSV
    csv_p = tmp_path / "syn_pilot.csv"
    _write_synthetic_pilot_csv(csv_p, n_rows=6)
    frozen_p = tmp_path / "frozen.json"
    _write_synthetic_frozen_predictions(frozen_p, n_rows=6)
    out_dir = tmp_path / "batched_out"

    def _batch_infer(cfg: JudgeConfig, prompt: str) -> Dict[str, Any]:
        sid = [ln for ln in prompt.splitlines() if ln.startswith("Sample ID:")][0].split("Sample ID:", 1)[1].strip()
        return {
            "raw_text": json.dumps(
                {
                    "sample_id": sid,
                    "predicted_category": "payment_failure",
                    "predicted_priority": "high",
                    "requires_human": True,
                    "confidence": 0.91,
                    "evidence_justification": "TEST_FIXTURE batched prediction.",
                    "abstained": False,
                }
            ),
            "input_tokens": 120,
            "output_tokens": 35,
        }

    adapters = [
        KaggleHFJudgeAdapter(c, max_retries=1, seed=42, inference_fn=_batch_infer, allow_test_transport=True)
        for c in judges
    ]
    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "true")
    ev = MultiJudgeEvaluator(
        csv_path=csv_p,
        frozen_predictions_path=frozen_p,
        config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
        output_dir=out_dir,
        adapters=adapters,
        is_test_fixture=True,
    )
    res1 = ev.run(dry_run=False, max_samples=6, max_requests=20, max_cost_usd=0.0, judge_ids=["judge_b"])
    assert res1["manifest"]["run_status"] == "PARTIAL_CHECKPOINTED_STOPPED"
    assert res1["manifest"]["execution_metrics"]["logical_evaluations_this_run"] == 6

    res2 = ev.run(dry_run=False, max_samples=6, max_requests=20, max_cost_usd=0.0, judge_ids=["judge_a", "judge_c"])
    assert res2["manifest"]["run_status"] == "FULL_EVALUATION_COMPLETE"
    assert res2["manifest"]["execution_metrics"]["logical_evaluations_this_run"] == 12
    assert res2["manifest"]["execution_metrics"]["total_persisted_records"] == 18


def test_clean_full_submission_fail_closed_and_checkpoint_merge(tmp_path: Path, monkeypatch):
    import ast
    from evaluation.ai_judge.kaggle.submit_clean_full_evaluation import (
        _generate_clean_full_notebook_cells,
        build_clean_full_tar_b64,
        merge_batch_predictions,
    )

    monkeypatch.setenv("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED", "false")
    with pytest.raises(PermissionError, match="BLOCKED_EXTERNAL_AUTHORIZATION"):
        build_clean_full_tar_b64()

    cells = _generate_clean_full_notebook_cells("dGVzdA==", judge_id="judge_a", expected_sha256="abc123")
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))

    b1 = tmp_path / "b1.jsonl"
    b2 = tmp_path / "b2.jsonl"
    canon = tmp_path / "canon.jsonl"
    b1.write_text(json.dumps({"sample_id": "s2", "judge_id": "judge_b"}) + "\n", encoding="utf-8")
    b2.write_text(
        json.dumps({"sample_id": "s1", "judge_id": "judge_a"})
        + "\n"
        + json.dumps({"sample_id": "s2", "judge_id": "judge_b"})
        + "\n",
        encoding="utf-8",
    )
    added1, tot1 = merge_batch_predictions(b1, canon)
    added2, tot2 = merge_batch_predictions(b2, canon)
    assert (added1, tot1) == (1, 1)
    assert (added2, tot2) == (1, 2)


def test_compile_full_300_artifacts_synthetic(tmp_path: Path):
    from evaluation.ai_judge.compile_full_300 import ARTIFACT_FILENAMES, compile_full_300_artifacts

    out_dir = tmp_path / "full_300_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open("evaluation/ai_judge/clean_full_v1/pilot_dataset.csv", "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sample_subset = rows[:12]
    recs = []
    for row in sample_subset:
        for jid, fam, mod in (
            ("judge_a", "qwen25", "Qwen/Qwen2.5-7B-Instruct"),
            ("judge_b", "arcee", "arcee-ai/AFM-4.5B"),
            ("judge_c", "glm", "zai-org/glm-4-9b-chat-hf"),
        ):
            recs.append(
                {
                    "sample_id": row["sample_id"],
                    "cohort": row["cohort"],
                    "judge_id": jid,
                    "provider": "kaggle_hf",
                    "model_family": fam,
                    "model_id": mod,
                    "validation_status": "VALID",
                    "attempts": 1,
                    "retry_count": 0,
                    "predicted_category": row["ground_truth_category"] or "billing",
                    "predicted_priority": row["ground_truth_priority"] or "medium",
                    "requires_human": row["ground_truth_requires_human"] == "true",
                    "confidence": 0.9,
                    "abstained": False,
                    "latency_ms": 1200.0,
                    "input_tokens": 500,
                    "output_tokens": 60,
                }
            )
    (out_dir / "judge_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
    )
    manifest = compile_full_300_artifacts(output_dir=out_dir)
    assert manifest["totals"]["recorded_evaluations"] == 36
    assert manifest["governance"]["GAP-02"] == "NOT_COMPLETED (0/300)"
    assert manifest["governance"]["primary_candidate_status"] == "EXPERIMENTAL_NOT_PROMOTED"
    for fname in ARTIFACT_FILENAMES:
        assert (out_dir / fname).exists(), f"Missing compiled artifact: {fname}"
    summary_txt = (out_dir / "evaluation_summary.md").read_text(encoding="utf-8")
    assert "Built with glm-4" in summary_txt
    assert "98" in summary_txt and "202" in summary_txt


def test_retry_reconcile_preserves_valid_and_abstained(tmp_path: Path):
    from evaluation.ai_judge.kaggle.retry_failed_evaluations import extract_failed_targets, reconcile_v1_with_retries

    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    v1_dir.mkdir()
    orig_recs = [
        {"sample_id": "s1", "judge_id": "judge_a", "validation_status": "VALID", "abstained": False, "request_id": "r1"},
        {"sample_id": "s2", "judge_id": "judge_a", "validation_status": "ABSTAINED", "abstained": True, "request_id": "r2"},
        {"sample_id": "s3", "judge_id": "judge_b", "validation_status": "INVALID_SCHEMA", "abstained": False, "request_id": "r3", "attempts": 3},
    ]
    (v1_dir / "judge_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in orig_recs) + "\n", encoding="utf-8")
    fails = extract_failed_targets(v1_dir / "judge_predictions.jsonl")
    assert len(fails) == 1 and fails[0]["sample_id"] == "s3"

    retry_p = tmp_path / "retry_attempts.jsonl"
    retry_p.write_text(
        json.dumps({"sample_id": "s3", "judge_id": "judge_b", "validation_status": "VALID", "abstained": False, "request_id": "r3_ret"}) + "\n",
        encoding="utf-8",
    )
    recon = reconcile_v1_with_retries(v1_dir=v1_dir, v2_dir=v2_dir, retry_attempts_path=retry_p)
    assert recon["v1_unchanged_valid"] == 1
    assert recon["v1_unchanged_abstained"] == 1
    assert recon["recovered_valid"] == 1
    assert recon["final_valid"] == 2
    assert recon["final_abstained"] == 1
    assert recon["final_failed"] == 0


def test_remediation_prompt_explicit_abstain_contract():
    from evaluation.ai_judge.adapters import build_blind_outbound_payload
    from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter
    from evaluation.ai_judge.rubric import (
        PROMPT_VERSION_REMEDIATION_V2,
        build_remediation_judge_prompt,
        load_rubric,
    )

    rubric = load_rubric("evaluation/ai_judge/rubric.yaml")
    prompt = build_remediation_judge_prompt(
        sample_id="v5_chl_test_remed",
        cohort="hinglish",
        redacted_ticket_text="TEST_FIXTURE mera UPI payment fail ho gaya hai",
        rubric=rubric,
    )
    assert "Form A" in prompt and "Form B" in prompt
    assert "NEVER set predicted_category to 'abstained'." in prompt

    payload = build_blind_outbound_payload(
        sample_id="v5_chl_test_remed",
        raw_ticket_text="TEST_FIXTURE mera UPI payment fail ho gaya hai",
        cohort="hinglish",
        rubric=rubric,
        prompt_version=PROMPT_VERSION_REMEDIATION_V2,
    )
    assert payload["prompt_version"] == PROMPT_VERSION_REMEDIATION_V2
    assert "Form B" in payload["prompt"]

    dummy = KaggleHFJudgeAdapter.__new__(KaggleHFJudgeAdapter)
    dummy._tokenizer = None
    retry_msg = dummy._format_chat_prompt(
        payload["prompt"],
        attempt=2,
        last_error="Schema validation error: Unknown predicted_category 'abstained'",
    )
    assert isinstance(retry_msg, str)
    assert "Unknown predicted_category 'abstained'" in retry_msg


def test_reconcile_and_compile_v3_preserves_originals_and_separates_abstention(tmp_path: Path):
    from evaluation.ai_judge.kaggle.remediate_failed_evaluations import reconcile_and_compile_v3

    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    v3_dir = tmp_path / "v3"
    v1_dir.mkdir()
    v2_dir.mkdir()

    with open("evaluation/ai_judge/clean_full_v1/pilot_dataset.csv", "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    s_valid, s_abst, s_rec_val, s_rec_abst, s_fail = rows[0], rows[1], rows[2], rows[3], rows[4]

    def _rec(row: Dict[str, str], jid: str, status: str, abst: bool, req_id: str, cat: str | None) -> Dict[str, Any]:
        return {
            "sample_id": row["sample_id"],
            "cohort": row["cohort"],
            "judge_id": jid,
            "provider": "kaggle_hf",
            "model_family": "qwen25" if jid == "judge_a" else "arcee",
            "model_id": "Qwen/Qwen2.5-7B-Instruct" if jid == "judge_a" else "arcee-ai/AFM-4.5B",
            "request_id": req_id,
            "validation_status": status,
            "attempts": 1 if status != "INVALID_SCHEMA" else 3,
            "retry_count": 0 if status != "INVALID_SCHEMA" else 2,
            "predicted_category": cat,
            "predicted_priority": "medium" if cat else None,
            "requires_human": False if cat else None,
            "confidence": 0.9 if cat else None,
            "abstained": abst,
            "latency_ms": 1000.0,
            "input_tokens": 500,
            "output_tokens": 60,
        }

    v1_records = [
        _rec(s_valid, "judge_a", "VALID", False, "orig_1", "billing"),
        _rec(s_abst, "judge_a", "ABSTAINED", True, "orig_2", None),
        _rec(s_rec_val, "judge_a", "INVALID_SCHEMA", False, "orig_3", None),
        _rec(s_rec_abst, "judge_b", "INVALID_SCHEMA", False, "orig_4", None),
        _rec(s_fail, "judge_b", "INVALID_SCHEMA", False, "orig_5", None),
    ]
    (v1_dir / "judge_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in v1_records) + "\n", encoding="utf-8"
    )
    remed_records = [
        _rec(s_rec_val, "judge_a", "VALID", False, "rem_3", "general_query"),
        _rec(s_rec_abst, "judge_b", "ABSTAINED", True, "rem_4", None),
        _rec(s_fail, "judge_b", "INVALID_SCHEMA", False, "rem_5", None),
    ]
    remed_path = tmp_path / "remediation_attempts.jsonl"
    remed_path.write_text("\n".join(json.dumps(r) for r in remed_records) + "\n", encoding="utf-8")

    out = reconcile_and_compile_v3(
        v1_dir=v1_dir,
        v2_dir=v2_dir,
        v3_dir=v3_dir,
        remediation_attempts_path=remed_path,
        kaggle_remediation_version_id=10,
    )
    summary = out["remediation_summary"]
    assert summary["v1_unchanged_valid"] == 1
    assert summary["v1_unchanged_abstained"] == 1
    assert summary["orig_failures_retried"] == 3
    assert summary["recovered_valid"] == 1
    assert summary["recovered_abstained"] == 1
    assert summary["still_failed"] == 1
    assert summary["final_valid"] == 2
    assert summary["final_abstained"] == 2
    assert summary["final_failed"] == 1
    assert summary["final_total"] == 5
    assert summary["final_valid"] + summary["final_abstained"] + summary["final_failed"] == summary["final_total"]
    final_rows = [json.loads(ln) for ln in (v3_dir / "judge_predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_pair = {(r["sample_id"], r["judge_id"]): r for r in final_rows}
    assert by_pair[(s_valid["sample_id"], "judge_a")]["request_id"] == "orig_1"
    assert by_pair[(s_abst["sample_id"], "judge_a")]["request_id"] == "orig_2"
    assert by_pair[(s_rec_val["sample_id"], "judge_a")]["request_id"] == "rem_3"





