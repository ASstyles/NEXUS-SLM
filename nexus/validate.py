"""Canonical artifact schema, hash, archive, manifest, and documentation consistency validator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, List

from nexus.reports import (
    build_baseline_comparison_block,
    build_dataset_card_block,
    build_model_card_block,
    build_priority_research_block,
    build_results_summary_block,
    build_v3_results_block,
)
from src.utils.hashing import sha256_canonical_lf, sha256_canonical_logical, sha256_raw

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments/results"
CANONICAL_DIR = RESULTS_DIR / "canonical"
ARCHIVE_DIR = RESULTS_DIR / "archive_v1"

REQUIRED_CANONICAL_FIELDS = [
    "experiment_id",
    "dataset_id",
    "dataset_version",
    "dataset_sha256",
    "dataset_split",
    "record_count",
    "unique_texts",
    "unique_normalized_texts",
    "unique_templates",
    "model_id",
    "model_version",
    "policy_version",
    "model_artifact_hash",
    "artifact_checksums",
    "training_configuration",
    "source_commit_sha",
    "random_seed",
    "hardware_information",
    "environment",
    "metric_definitions",
    "evaluation_timestamp",
    "evaluation_script",
    "category_metrics",
    "priority_metrics",
    "language_metrics",
    "escalation_metrics",
    "latency_ms",
    "statistical_uncertainty",
    "known_limitations",
]

EXPECTED_CANONICAL_ARTIFACTS = [
    "canon_synthetic_test_heuristic.json",
    "canon_human_development_heuristic.json",
    "canon_synthetic_test_qwen.json",
    "canon_v3_test_heuristic.json",
    "canon_v3_test_qwen_hybrid.json",
    "canon_v4_test_heuristic.json",
    "canon_v4_test_qwen_hybrid.json",
]

LOCKED_CANONICAL_DATASETS = {
    "train_clean": (
        "data/v2_clean_template_grouped/train_clean.jsonl",
        4797,
        "8e042d18120ec5e7f87d023856b141bbfd8c3b62cdc0319f7b9b8df18040f3e0",
    ),
    "val_clean": (
        "data/v2_clean_template_grouped/val_clean.jsonl",
        449,
        "1bfd056bb5b7e57edf6509c91a5cf08f745f5216386416fcbdbfdf6642eed279",
    ),
    "test_clean": (
        "data/v2_clean_template_grouped/test_clean.jsonl",
        746,
        "7e32c5111284db5091caf7186f73ce09876980fddfc83aa540e142f1e1b6acd1",
    ),
    "human_eval_v1": (
        "data/human_eval/annotation_template.jsonl",
        200,
        "c27374cbbc185e5b950dc2a1db15841affb290c8499f1eaa7af70ae68dafebfd",
    ),
}


def validate_all() -> List[str]:
    """Validate canonical artifacts, locked dataset hashes, V3 manifest, archives, and doc sync."""
    errors: List[str] = []

    # 1. Canonical JSON artifacts schema + safety invariant
    for fname in EXPECTED_CANONICAL_ARTIFACTS:
        fp = CANONICAL_DIR / fname
        if not fp.exists():
            errors.append(f"Missing canonical evaluation artifact: {fp.relative_to(ROOT)}")
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for field in REQUIRED_CANONICAL_FIELDS:
            if field not in data:
                errors.append(f"{fname}: missing required canonical field '{field}'")
        if data.get("escalation_metrics", {}).get("critical_false_negatives", -1) != 0:
            errors.append(f"{fname}: critical safety violation (critical_false_negatives != 0)")

    # 2. Locked V2 & Human Eval V1 datasets (LF SHA-256)
    for key, (rel_p, expected_n, expected_lf_sha) in LOCKED_CANONICAL_DATASETS.items():
        p = ROOT / rel_p
        if not p.exists():
            errors.append(f"Missing locked dataset {key}: {rel_p}")
            continue
        actual_lf = sha256_canonical_lf(p)
        if actual_lf != expected_lf_sha:
            errors.append(f"{rel_p}: canonical LF SHA-256 mismatch (expected {expected_lf_sha}, got {actual_lf})")
        n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n != expected_n:
            errors.append(f"{rel_p}: row count mismatch (expected {expected_n}, got {n})")

    # 3. Dataset V3 manifest & zero cross-split leakage verification
    v3_man_p = ROOT / "data/v3/dataset_v3_manifest.json"
    if not v3_man_p.exists():
        errors.append("Missing data/v3/dataset_v3_manifest.json")
    else:
        v3_man = json.loads(v3_man_p.read_text(encoding="utf-8"))
        for sname, sinfo in v3_man.get("splits", {}).items():
            sp = ROOT / sinfo["file"]
            if not sp.exists():
                errors.append(f"Missing Dataset V3 split: {sinfo['file']}")
                continue
            exp_lf = sinfo["hashes"]["canonical_lf_sha256"]
            exp_log = sinfo["hashes"]["canonical_logical_sha256"]
            if sha256_canonical_lf(sp) != exp_lf:
                errors.append(f"{sinfo['file']}: V3 canonical LF SHA-256 mismatch")
            if sha256_canonical_logical(sp) != exp_log:
                errors.append(f"{sinfo['file']}: V3 canonical logical SHA-256 mismatch")
        for pair, ov in v3_man.get("cross_split_leakage_verification", {}).items():
            if ov.get("norm_overlap", 0) != 0 or ov.get("group_overlap", 0) != 0:
                errors.append(f"Dataset V3 leakage detected on {pair}: {ov}")

    # 3b. Dataset V4 manifest, hashes, zero conflicts & zero cross-split leakage
    v4_man_p = ROOT / "data/v4/dataset_v4_manifest.json"
    if not v4_man_p.exists():
        errors.append("Missing data/v4/dataset_v4_manifest.json")
    else:
        v4_man = json.loads(v4_man_p.read_text(encoding="utf-8"))
        for sname, hinfo in v4_man.get("hashes", {}).items():
            sp = ROOT / hinfo["path"]
            if not sp.exists():
                errors.append(f"Missing Dataset V4 split: {hinfo['path']}")
                continue
            if sha256_canonical_lf(sp) != hinfo["canonical_lf_sha256"]:
                errors.append(f"{hinfo['path']}: V4 canonical LF SHA-256 mismatch")
            if sha256_canonical_logical(sp) != hinfo["canonical_logical_sha256"]:
                errors.append(f"{hinfo['path']}: V4 canonical logical SHA-256 mismatch")
        for sname, sinfo in v4_man.get("splits", {}).items():
            if sinfo.get("category_conflicts", 0) != 0 or sinfo.get("priority_conflicts", 0) != 0 or sinfo.get("language_conflicts", 0) != 0:
                errors.append(f"Dataset V4 conflict detected in split '{sname}': {sinfo}")
        for ov_k, ov_v in v4_man.get("cross_split_leakage", {}).items():
            if ov_v != 0:
                errors.append(f"Dataset V4 leakage detected on {ov_k}: {ov_v}")

    # 3c. Dataset V5 manifest, SHA-256 & zero-leakage gate
    v5_man_p = ROOT / "data/v5/dataset_v5_manifest.json"
    if not v5_man_p.exists():
        errors.append("Missing data/v5/dataset_v5_manifest.json")
    else:
        v5_man = json.loads(v5_man_p.read_text(encoding="utf-8"))
        for sname, sinfo in v5_man.get("splits", {}).items():
            sp = ROOT / sinfo["path"]
            if not sp.exists():
                errors.append(f"Missing Dataset V5 split ({sname}): {sinfo['path']}")
                continue
            if sha256_canonical_lf(sp) != sinfo["sha256"]:
                errors.append(f"{sinfo['path']}: V5 canonical LF SHA-256 mismatch")
        v5_leak = v5_man.get("leakage_audit", {})
        if not v5_leak.get("leakage_free", False):
            errors.append(f"Dataset V5 leakage_audit failed: {v5_leak}")
        for lk_k in (
            "exact_cross_split_collisions",
            "normalized_cross_split_collisions",
            "cross_split_near_dups_ge_085",
            "unseen_org_overlap_count",
        ):
            if v5_leak.get(lk_k, 0) != 0:
                errors.append(f"Dataset V5 {lk_k} non-zero: {v5_leak.get(lk_k)}")
        pops = v5_man.get("populations", {})
        pop_sum = (
            int(pops.get("natural_total", 0))
            + int(pops.get("multilingual_total", 0))
            + int(pops.get("challenge_total", 0))
        )
        if pop_sum != int(pops.get("grand_total_unique", -1)):
            errors.append(f"Dataset V5 population sum mismatch: {pops}")
        min_ft = str(v5_leak.get("future_time_min_date", ""))
        if min_ft < "2023-07-01":
            errors.append(f"Dataset V5 future_time_min_date below 2023-07-01: {min_ft}")

    # 4. Immutable Archive V1 integrity
    arch_man_p = ARCHIVE_DIR / "ARCHIVE_MANIFEST.json"
    if not arch_man_p.exists():
        errors.append("Missing experiments/results/archive_v1/ARCHIVE_MANIFEST.json")
    else:
        arch = json.loads(arch_man_p.read_text(encoding="utf-8"))
        for entry in arch.get("artifacts", []):
            af = ARCHIVE_DIR / entry["archived_file"]
            if not af.exists():
                errors.append(f"Missing archived artifact: {af.name}")
            elif sha256_canonical_lf(af) != entry.get("sha256_canonical_lf", entry["sha256"]):
                errors.append(f"Archived artifact checksum mismatch: {af.name}")

    # 5. Model manifest integrity for present local weights
    mod_man_p = ROOT / "models/artifact_manifest.json"
    if not mod_man_p.exists():
        errors.append("Missing models/artifact_manifest.json")
    else:
        mod_man = json.loads(mod_man_p.read_text(encoding="utf-8"))
        for entry in mod_man.get("local_weight_artifacts", []):
            p = ROOT / entry["path"]
            if p.exists() and entry.get("sha256"):
                if sha256_raw(p) != entry["sha256"]:
                    errors.append(f"Model artifact SHA-256 mismatch: {entry['path']}")

    # 6. Regenerated doc sync check (compare live generated blocks against committed docs)
    checks = [
        ("README.md", "<!-- SYNC:RESULTS_SUMMARY:START -->", "<!-- SYNC:RESULTS_SUMMARY:END -->", build_results_summary_block()),
        ("docs/RESULTS.md", "<!-- SYNC:RESULTS_SUMMARY:START -->", "<!-- SYNC:RESULTS_SUMMARY:END -->", build_results_summary_block(archive_prefix="../")),
        ("docs/dataset_card.md", "<!-- SYNC:DATASET_METRICS:START -->", "<!-- SYNC:DATASET_METRICS:END -->", build_dataset_card_block()),
        ("docs/model_card.md", "<!-- SYNC:MODEL_CARD_METRICS:START -->", "<!-- SYNC:MODEL_CARD_METRICS:END -->", build_model_card_block()),
        ("docs/BASELINE_MODEL_COMPARISON.md", "<!-- SYNC:BASELINE_LADDER:START -->", "<!-- SYNC:BASELINE_LADDER:END -->", build_baseline_comparison_block()),
        ("docs/DATASET_V3_RESULTS.md", "<!-- SYNC:V3_RESULTS:START -->", "<!-- SYNC:V3_RESULTS:END -->", build_v3_results_block()),
        ("docs/PRIORITY_MODEL_RESEARCH.md", "<!-- SYNC:PRIORITY_RESEARCH:START -->", "<!-- SYNC:PRIORITY_RESEARCH:END -->", build_priority_research_block()),
    ]
    for rel_doc, start_tag, end_tag, expected_block in checks:
        doc_p = ROOT / rel_doc
        if not doc_p.exists():
            errors.append(f"Missing doc file: {rel_doc}")
            continue
        txt = doc_p.read_text(encoding="utf-8")
        if start_tag not in txt or end_tag not in txt:
            errors.append(f"{rel_doc}: missing sync markers {start_tag} / {end_tag}")
            continue
        actual_block = start_tag + txt.split(start_tag)[1].split(end_tag)[0] + end_tag
        if actual_block.strip() != expected_block.strip():
            errors.append(f"{rel_doc}: out of sync with canonical evaluation artifacts; run `python -m nexus generate-reports`")

    # Block known stale static claims and non-portable local file links
    for doc_rel in ("README.md", "docs/DATASET_V5_DATA_CARD.md", "docs/DATASET_V5_FORENSIC_AUDIT.md"):
        dp = ROOT / doc_rel
        if dp.exists():
            dtxt = dp.read_text(encoding="utf-8")
            for bad_prefix in ("file:///c:/Users/", "file:///C:/Users/"):
                if bad_prefix in dtxt:
                    errors.append(f"{doc_rel} contains non-portable local link prefix: {bad_prefix}")

    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    for forbidden in ("tests-236%20passed", "tests-221%20passed", "tests-215%20passed"):
        if forbidden in readme_txt:
            errors.append(f"README.md contains stale/forbidden string: {forbidden}")

    ds_txt = (ROOT / "docs/dataset_card.md").read_text(encoding="utf-8")
    if "| **Exact Raw Duplicates** | 0 | 0 | 0 |" in ds_txt:
        errors.append("docs/dataset_card.md still contains false 0-duplicate claim")

    # Sanity-check any completed V5 research JSON artifacts for non-finite floats
    rv5_dir = ROOT / "experiments/artifacts/research_v5"
    if rv5_dir.exists():
        for jp in sorted(rv5_dir.glob("*.json")):
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Malformed JSON in {jp.relative_to(ROOT)}: {exc}")
                continue
            stack: List[Any] = [obj]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    stack.extend(cur.values())
                elif isinstance(cur, list):
                    stack.extend(cur)
                elif isinstance(cur, float) and (math.isnan(cur) or math.isinf(cur)):
                    errors.append(f"Non-finite float detected in {jp.relative_to(ROOT)}")
                    break

    return errors
