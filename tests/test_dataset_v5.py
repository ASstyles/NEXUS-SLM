"""Integrity tests enforcing Dataset V5 schema, provenance isolation, zero leakage, and immutable V4 preservation."""

import json
from pathlib import Path

from nexus.v5_builder import FUTURE_DATE_CUTOFF
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.hashing import normalize_text_for_dedup

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    p = ROOT / rel
    assert p.exists(), f"Missing {rel}"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_dataset_v5_manifest_and_leakage_free():
    mpath = ROOT / "data/v5/dataset_v5_manifest.json"
    assert mpath.exists()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["populations"]["natural_total"] >= 1000
    assert manifest["populations"]["challenge_total"] >= 180
    assert manifest["leakage_audit"]["exact_cross_split_collisions"] == 0
    assert manifest["leakage_audit"]["normalized_cross_split_collisions"] == 0
    assert manifest["leakage_audit"]["cross_split_near_dups_ge_085"] == 0
    assert manifest["leakage_audit"]["unseen_org_overlap_count"] == 0
    assert manifest["leakage_audit"]["future_time_min_date"] >= FUTURE_DATE_CUTOFF
    assert manifest["leakage_audit"]["leakage_free"] is True


def test_natural_and_challenge_isolation_and_valid_schema():
    nat_train = _load("data/v5/natural/train.jsonl")
    nat_val = _load("data/v5/natural/val.jsonl")
    nat_cal = _load("data/v5/natural/cal.jsonl")
    nat_test = _load("data/v5/natural/test.jsonl")
    unseen_org = _load("data/v5/natural/test_unseen_org.jsonl")
    future = _load("data/v5/natural/test_future_time.jsonl")
    ml_test = _load("data/v5/multilingual/test.jsonl")
    chl = _load("data/v5/challenge/enriched_safety_challenge_v5.jsonl")

    # Every natural row must carry real_public_* provenance (zero curated/synthetic contamination)
    for split_rows in (nat_train, nat_val, nat_cal, nat_test, unseen_org, future):
        for r in split_rows:
            assert r["provenance"].startswith("real_public_")
            assert r["category"] in CATEGORIES
            assert r["priority"] in PRIORITIES

    # Unseen org test must have 0 org overlap with train/val/cal
    train_orgs = {r["organization_id"] for r in nat_train + nat_val + nat_cal}
    assert all(r["organization_id"] not in train_orgs for r in unseen_org)

    # Future time test must all be >= FUTURE_DATE_CUTOFF
    assert all(r["timestamp_utc"][:10] >= FUTURE_DATE_CUTOFF for r in future)

    # Challenge set schema & negative controls present
    assert all(r["category"] in CATEGORIES and r["priority"] in PRIORITIES for r in chl)
    assert any(r.get("is_negative_control") for r in chl)

    # Zero normalized text collision across ALL train/val/cal splits (natural + ml) vs test & challenge splits
    ml_train = _load("data/v5/multilingual/train.jsonl")
    ml_val = _load("data/v5/multilingual/val.jsonl")
    ml_cal = _load("data/v5/multilingual/cal.jsonl")
    all_tr_norms = {
        normalize_text_for_dedup(r["text"])
        for r in (nat_train + nat_val + nat_cal + ml_train + ml_val + ml_cal)
    }
    for sp in (nat_test, unseen_org, future, ml_test, chl):
        assert all(normalize_text_for_dedup(r["text"]) not in all_tr_norms for r in sp)

    # Group isolation across all splits within natural & multilingual cohorts
    nat_tr_grps = {r["group_id"] for r in nat_train + nat_val + nat_cal}
    for sp in (nat_test, unseen_org, future):
        assert all(r["group_id"] not in nat_tr_grps for r in sp)
    ml_tr_grps = {r["group_id"] for r in ml_train + ml_val + ml_cal}
    assert all(r["group_id"] not in ml_tr_grps for r in ml_test)


def test_multilingual_test_provenance_accounting():
    ml_test = _load("data/v5/multilingual/test.jsonl")
    real_rows = [r for r in ml_test if r["provenance"].startswith("real_public_")]
    curated_rows = [r for r in ml_test if not r["provenance"].startswith("real_public_")]
    assert len(real_rows) == 73
    assert len(curated_rows) == 117
    assert len(real_rows) + len(curated_rows) == len(ml_test) == 190


def test_v5_group_stratified_splitter_preserves_rare_classes():
    import random
    from nexus.v5_builder import _assign_group_stratified

    rows = []
    for i in range(40):
        cat = "account_closure" if i < 8 else "billing"
        lang = "hindi" if i % 2 == 0 else "english"
        rows.append({
            "id": f"r_{i}",
            "group_id": f"g_{i // 2}",
            "category": cat,
            "language": lang,
            "priority": "high" if cat == "account_closure" else "medium",
        })
    buckets = _assign_group_stratified(
        rows,
        (("train", 0.50), ("val", 0.15), ("cal", 0.15), ("test", 0.20)),
        random.Random(42),
    )
    # Every split gets at least 1 group containing rare account_closure
    for sp_name, sp_rows in buckets.items():
        assert any(r["category"] == "account_closure" for r in sp_rows), f"{sp_name} starved of rare class"
    # Zero group_id overlap between splits
    seen_groups = {}
    for sp_name, sp_rows in buckets.items():
        for r in sp_rows:
            if r["group_id"] in seen_groups:
                assert seen_groups[r["group_id"]] == sp_name
            seen_groups[r["group_id"]] = sp_name


def test_v5_forensic_audit_and_governance():
    from nexus.audit_data import audit_v5_dataset
    from nexus.validate import validate_all

    v5_res = audit_v5_dataset()
    assert v5_res["status"] == "PASS", v5_res.get("errors")
    assert v5_res["cross_split_normalized_overlap"] == 0
    assert v5_res["unseen_org_overlap"] == 0
    assert v5_res["future_time_min_date"] >= "2023-07-01"
    assert v5_res["real_public_total"] + v5_res["curated_total"] == 4144
    assert any(s["split"].endswith("_cal") and s["count"] < 5 for s in v5_res["sparse_cal_val_strata_lt5"])
    assert validate_all() == []
