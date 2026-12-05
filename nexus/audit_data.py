"""Complete forensic dataset audit across all committed NEXUS-SLM corpora."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES
from src.utils.hashing import (
    compute_all_hashes,
    extract_template_skeleton,
    normalize_text_for_dedup,
    sha256_canonical_lf,
)

ROOT = Path(__file__).resolve().parents[1]


def _char_ngrams(text: str, n: int = 3) -> Set[str]:
    norm = normalize_text_for_dedup(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_record_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    if "adjudication" in rec:
        adj = rec.get("adjudication") or {}
        prov = rec.get("provenance") or {}
        return {
            "id": rec.get("ticket_id", ""),
            "text": rec.get("redacted_text") or rec.get("text") or "",
            "category": adj.get("final_category"),
            "priority": adj.get("final_priority"),
            "language": rec.get("language"),
            "requires_human": adj.get("final_requires_human"),
            "status": adj.get("status") or rec.get("status") or "PENDING",
            "source": prov.get("source", "human_eval"),
        }
    prov = rec.get("provenance")
    if isinstance(prov, dict):
        src = prov.get("source", rec.get("source", "unknown"))
    else:
        src = rec.get("source", "unknown")
    return {
        "id": rec.get("id") or rec.get("ticket_id") or "",
        "text": rec.get("text") or "",
        "category": rec.get("category"),
        "priority": rec.get("priority"),
        "language": rec.get("language"),
        "requires_human": rec.get("requires_human"),
        "status": "ACTIVE",
        "source": src,
    }


def _shannon_balance(counts: Counter, num_classes: int) -> float:
    total = sum(counts.values())
    if total == 0 or num_classes <= 1:
        return 0.0
    entropy = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return round(entropy / math.log(num_classes), 4)


def compute_diversity_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    texts = [r["text"] for r in records if r["text"]]
    if not texts:
        return {"row_count": 0}

    tokens_per_doc = [normalize_text_for_dedup(t).split() for t in texts]
    all_tokens = [tok for doc in tokens_per_doc for tok in doc]
    vocab = set(all_tokens)
    total_tokens = len(all_tokens)

    # Character 3-grams and 5-grams
    char3: Set[str] = set()
    char5: Set[str] = set()
    total_char3 = 0
    for t in texts:
        norm = normalize_text_for_dedup(t)
        if len(norm) >= 3:
            total_char3 += len(norm) - 2
            char3.update(norm[i : i + 3] for i in range(len(norm) - 2))
        if len(norm) >= 5:
            char5.update(norm[i : i + 5] for i in range(len(norm) - 4))

    word_lens = sorted(len(t.split()) for t in texts)
    char_lens = sorted(len(t) for t in texts)

    def _pct(arr: List[int], q: float) -> float:
        idx = (len(arr) - 1) * q
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return float(arr[lo])
        return round(arr[lo] * (hi - idx) + arr[hi] * (idx - lo), 2)

    raw_counts = Counter(texts)
    top5_share = sum(cnt for _, cnt in raw_counts.most_common(5)) / len(texts)
    top10_share = sum(cnt for _, cnt in raw_counts.most_common(10)) / len(texts)

    skels = [extract_template_skeleton(t) for t in texts]
    unique_skels = len(set(skels))

    cat_counts = Counter(r["category"] for r in records if r["category"])
    prio_counts = Counter(r["priority"] for r in records if r["priority"])
    lang_counts = Counter(r["language"] for r in records if r["language"])

    return {
        "row_count": len(texts),
        "vocabulary_size": len(vocab),
        "total_tokens": total_tokens,
        "type_token_ratio": round(len(vocab) / max(total_tokens, 1), 4),
        "unique_char_3grams": len(char3),
        "char_3gram_diversity_ratio": round(len(char3) / max(total_char3, 1), 4),
        "unique_char_5grams": len(char5),
        "unique_templates": unique_skels,
        "template_compression_ratio": round(len(texts) / max(unique_skels, 1), 3),
        "word_length_distribution": {
            "mean": round(sum(word_lens) / len(word_lens), 2),
            "std": round(
                math.sqrt(sum((x - sum(word_lens) / len(word_lens)) ** 2 for x in word_lens) / len(word_lens)),
                2,
            ),
            "min": word_lens[0],
            "p25": _pct(word_lens, 0.25),
            "median": _pct(word_lens, 0.50),
            "p75": _pct(word_lens, 0.75),
            "max": word_lens[-1],
        },
        "char_length_distribution": {
            "mean": round(sum(char_lens) / len(char_lens), 2),
            "min": char_lens[0],
            "median": _pct(char_lens, 0.50),
            "max": char_lens[-1],
        },
        "duplicate_concentration": {
            "top5_texts_share": round(top5_share, 4),
            "top10_texts_share": round(top10_share, 4),
            "max_single_text_repeats": raw_counts.most_common(1)[0][1],
        },
        "category_counts": dict(sorted(cat_counts.items())),
        "category_normalized_entropy": _shannon_balance(cat_counts, len(CATEGORIES)),
        "priority_counts": dict(sorted(prio_counts.items())),
        "priority_normalized_entropy": _shannon_balance(prio_counts, len(PRIORITIES)),
        "language_counts": dict(sorted(lang_counts.items())),
        "language_normalized_entropy": _shannon_balance(lang_counts, len(LANGUAGES)),
    }


def analyze_dataset_file(path: Path, compute_near_dups: bool = True) -> Dict[str, Any]:
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        return {"file": path.relative_to(ROOT).as_posix(), "total_records": 0, "empty": True}

    parsed = [_extract_record_fields(json.loads(line)) for line in raw_lines]
    # Filter PENDING rows for human_eval active count reporting while preserving total
    active = [r for r in parsed if r.get("status") != "PENDING" and r.get("text")]
    rows = active if active else [r for r in parsed if r.get("text")]
    if not rows:
        return {
            "file": path.relative_to(ROOT).as_posix(),
            "hashes": compute_all_hashes(path),
            "total_lines": len(raw_lines),
            "total_records_audited": 0,
            "pending_template_only": True,
        }

    raw_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    norm_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tmpl_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        raw_groups[r["text"]].append(r)
        norm_groups[normalize_text_for_dedup(r["text"])].append(r)
        tmpl_groups[extract_template_skeleton(r["text"])].append(r)

    def _conflict_summary(groups: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        cat_c, prio_c, lang_c, esc_c = [], [], [], []
        for key, rs in groups.items():
            if len({r["category"] for r in rs}) > 1:
                cat_c.append(key)
            if len({r["priority"] for r in rs}) > 1:
                prio_c.append(key)
            if len({r["language"] for r in rs}) > 1:
                lang_c.append(key)
            if len({bool(r["requires_human"]) for r in rs}) > 1:
                esc_c.append(key)
        any_c = set(cat_c) | set(prio_c) | set(lang_c) | set(esc_c)
        return {
            "conflicting_category_groups": len(cat_c),
            "conflicting_priority_groups": len(prio_c),
            "conflicting_language_groups": len(lang_c),
            "conflicting_escalation_groups": len(esc_c),
            "total_conflicting_groups": len(any_c),
            "conflict_details_sample": [
                {
                    "key": k[:120],
                    "count": len(groups[k]),
                    "ids": [x["id"] for x in groups[k]],
                    "categories": dict(Counter(x["category"] for x in groups[k])),
                    "priorities": dict(Counter(x["priority"] for x in groups[k])),
                    "requires_human": dict(Counter(bool(x["requires_human"]) for x in groups[k])),
                    "source": groups[k][0]["source"],
                }
                for k in sorted(any_c)
            ],
        }

    # Near-duplicate detection on unique normalized texts (0.85 <= Jaccard < 1.0)
    near_dup_pairs: List[Dict[str, Any]] = []
    semantically_similar_valid: List[Dict[str, Any]] = []
    if compute_near_dups and len(norm_groups) <= 2000:
        uniq_items = [(k, rs[0], _char_ngrams(rs[0]["text"], 3)) for k, rs in norm_groups.items()]
        for i in range(len(uniq_items)):
            k1, r1, g1 = uniq_items[i]
            if len(g1) < 4:
                continue
            for j in range(i + 1, len(uniq_items)):
                k2, r2, g2 = uniq_items[j]
                if len(g2) < 4:
                    continue
                # Quick length bound for Jaccard >= 0.85
                if min(len(g1), len(g2)) / max(len(g1), len(g2)) < 0.85:
                    continue
                sim = _jaccard(g1, g2)
                if sim >= 0.85:
                    entry = {
                        "id_a": r1["id"],
                        "id_b": r2["id"],
                        "text_a": r1["text"][:100],
                        "text_b": r2["text"][:100],
                        "jaccard_3gram": round(sim, 4),
                        "same_template_skeleton": extract_template_skeleton(r1["text"]) == extract_template_skeleton(r2["text"]),
                        "same_category": r1["category"] == r2["category"],
                        "same_priority": r1["priority"] == r2["priority"],
                    }
                    if entry["same_template_skeleton"]:
                        near_dup_pairs.append(entry)
                    else:
                        semantically_similar_valid.append(entry)

    # Effective sample size & class support by unique template group
    cat_by_group: Dict[str, Set[str]] = defaultdict(set)
    prio_by_group: Dict[str, Set[str]] = defaultdict(set)
    for skel, rs in tmpl_groups.items():
        for r in rs:
            if r["category"]:
                cat_by_group[r["category"]].add(skel)
            if r["priority"]:
                prio_by_group[r["priority"]].add(skel)

    raw_dup_groups = sum(1 for rs in raw_groups.values() if len(rs) > 1)
    norm_dup_groups = sum(1 for rs in norm_groups.values() if len(rs) > 1)
    tmpl_dup_groups = sum(1 for rs in tmpl_groups.values() if len(rs) > 1)

    return {
        "file": path.relative_to(ROOT).as_posix(),
        "hashes": compute_all_hashes(path),
        "total_lines": len(raw_lines),
        "total_records_audited": len(rows),
        "raw_exact_duplicates": {
            "unique_texts": len(raw_groups),
            "duplicate_rows": len(rows) - len(raw_groups),
            "duplicate_groups": raw_dup_groups,
            "uniqueness_ratio": round(len(raw_groups) / len(rows), 4),
        },
        "normalized_exact_duplicates": {
            "unique_texts": len(norm_groups),
            "duplicate_rows": len(rows) - len(norm_groups),
            "duplicate_groups": norm_dup_groups,
            "uniqueness_ratio": round(len(norm_groups) / len(rows), 4),
        },
        "template_equivalent_records": {
            "unique_templates": len(tmpl_groups),
            "duplicate_rows": len(rows) - len(tmpl_groups),
            "duplicate_groups": tmpl_dup_groups,
            "template_redundancy_ratio": round(1.0 - (len(tmpl_groups) / len(rows)), 4),
        },
        "near_duplicates": {
            "threshold_jaccard_3gram": 0.85,
            "template_variant_near_dup_pairs": len(near_dup_pairs),
            "semantically_similar_distinct_pairs": len(semantically_similar_valid),
            "sample_near_dups": near_dup_pairs[:25],
            "sample_semantic_pairs": semantically_similar_valid[:25],
        },
        "raw_label_conflicts": _conflict_summary(raw_groups),
        "normalized_label_conflicts": _conflict_summary(norm_groups),
        "effective_sample_size": {
            "rows": len(rows),
            "unique_raw_texts": len(raw_groups),
            "unique_normalized_texts": len(norm_groups),
            "independent_template_groups": len(tmpl_groups),
            "category_support_by_unique_group": {k: len(v) for k, v in sorted(cat_by_group.items())},
            "priority_support_by_unique_group": {k: len(v) for k, v in sorted(prio_by_group.items())},
        },
        "diversity": compute_diversity_metrics(rows),
    }


def _cross_split_leakage(paths: Dict[str, Path]) -> Dict[str, Any]:
    raw_sets: Dict[str, Set[str]] = {}
    norm_sets: Dict[str, Set[str]] = {}
    tmpl_sets: Dict[str, Set[str]] = {}
    for name, p in paths.items():
        if not p.exists():
            continue
        recs = [_extract_record_fields(json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in recs if r.get("status") != "PENDING" and r.get("text")]
        raw_sets[name] = {r["text"] for r in rows}
        norm_sets[name] = {normalize_text_for_dedup(r["text"]) for r in rows}
        tmpl_sets[name] = {extract_template_skeleton(r["text"]) for r in rows}

    names = list(raw_sets.keys())
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairs[f"{a}_vs_{b}"] = {
                "raw_exact_overlap": len(raw_sets[a] & raw_sets[b]),
                "normalized_exact_overlap": len(norm_sets[a] & norm_sets[b]),
                "template_skeleton_overlap": len(tmpl_sets[a] & tmpl_sets[b]),
                "overlapping_templates_sample": sorted(tmpl_sets[a] & tmpl_sets[b])[:10],
            }
    return pairs


def run_forensic_audit(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Audit all committed JSONL datasets and cross-split leakage."""
    dataset_files = sorted(
        p for p in (ROOT / "data").rglob("*.jsonl")
        if "conflict_adjudication_log" not in p.name
    )
    reports = {}
    for p in dataset_files:
        rel = p.relative_to(ROOT).as_posix()
        reports[rel] = analyze_dataset_file(p, compute_near_dups=True)

    cross_splits = {
        "v1": _cross_split_leakage({
            "train": ROOT / "data/train/train.jsonl",
            "val": ROOT / "data/validation/validation.jsonl",
            "test": ROOT / "data/test/test.jsonl",
        }),
        "v2_raw": _cross_split_leakage({
            "train": ROOT / "data/v2/train.jsonl",
            "val": ROOT / "data/v2/val.jsonl",
            "test": ROOT / "data/v2/test_v2.jsonl",
        }),
        "v2_clean": _cross_split_leakage({
            "train_clean": ROOT / "data/v2_clean_template_grouped/train_clean.jsonl",
            "val_clean": ROOT / "data/v2_clean_template_grouped/val_clean.jsonl",
            "test_clean": ROOT / "data/v2_clean_template_grouped/test_clean.jsonl",
        }),
        "v3_diverse": _cross_split_leakage({
            "train_v3": ROOT / "data/v3_diverse/train_v3.jsonl",
            "val_v3": ROOT / "data/v3_diverse/val_v3.jsonl",
            "cal_v3": ROOT / "data/v3_diverse/cal_v3.jsonl",
            "dev_audit_v3": ROOT / "data/v3_diverse/dev_audit_v3.jsonl",
        }),
    }
    v3_dir = ROOT / "data/v3"
    if (v3_dir / "train.jsonl").exists():
        cross_splits["v3"] = _cross_split_leakage({
            "train": v3_dir / "train.jsonl",
            "val": v3_dir / "val.jsonl",
            "cal": v3_dir / "cal.jsonl",
            "test": v3_dir / "test.jsonl",
        })

    v4_dir = ROOT / "data/v4"
    if (v4_dir / "train.jsonl").exists():
        cross_splits["v4"] = _cross_split_leakage({
            "train": v4_dir / "train.jsonl",
            "val": v4_dir / "val.jsonl",
            "cal": v4_dir / "cal.jsonl",
            "test": v4_dir / "test.jsonl",
        })

    v5_dir = ROOT / "data/v5"
    if (v5_dir / "natural/train.jsonl").exists():
        cross_splits["v5_natural"] = _cross_split_leakage({
            "train": v5_dir / "natural/train.jsonl",
            "val": v5_dir / "natural/val.jsonl",
            "cal": v5_dir / "natural/cal.jsonl",
            "test": v5_dir / "natural/test.jsonl",
            "test_unseen_org": v5_dir / "natural/test_unseen_org.jsonl",
            "test_future_time": v5_dir / "natural/test_future_time.jsonl",
        })
    if (v5_dir / "multilingual/train.jsonl").exists():
        cross_splits["v5_multilingual"] = _cross_split_leakage({
            "train": v5_dir / "multilingual/train.jsonl",
            "val": v5_dir / "multilingual/val.jsonl",
            "cal": v5_dir / "multilingual/cal.jsonl",
            "test": v5_dir / "multilingual/test.jsonl",
        })

    v5_audit = audit_v5_dataset()

    summary = {
        "audit_schema_version": "nexus_forensic_data_audit_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": reports,
        "cross_split_leakage": cross_splits,
        "v5_audit": v5_audit,
    }
    out = output_path or (ROOT / "experiments/artifacts/forensic_dataset_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def audit_v5_dataset() -> Dict[str, Any]:
    """Audit Dataset V5 manifest integrity, provenance segregation, and tail-class sparsity."""
    manifest_p = ROOT / "data/v5/dataset_v5_manifest.json"
    if not manifest_p.exists():
        return {"status": "MISSING", "errors": ["Missing data/v5/dataset_v5_manifest.json"]}

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    errors: List[str] = []
    provenance_totals: Counter[str] = Counter()
    sparse_cal_val_strata: List[Dict[str, Any]] = []
    train_orgs: Set[str] = set()
    unseen_orgs: Set[str] = set()
    future_dates: List[str] = []
    train_norm_texts: Set[str] = set()
    holdout_norm_texts: Set[str] = set()

    for sname, sinfo in manifest.get("splits", {}).items():
        sp = ROOT / sinfo["path"]
        if not sp.exists():
            errors.append(f"Missing V5 split: {sinfo['path']}")
            continue
        actual_sha = sha256_canonical_lf(sp)
        if actual_sha != sinfo.get("sha256"):
            errors.append(f"SHA-256 mismatch on {sinfo['path']}")
        rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) != int(sinfo.get("count", -1)):
            errors.append(f"Count mismatch on {sinfo['path']}: expected {sinfo.get('count')}, got {len(rows)}")

        cat_counts: Counter[str] = Counter()
        for r in rows:
            provenance_totals[str(r.get("provenance", "unknown"))] += 1
            cat_counts[str(r.get("category", "unknown"))] += 1
            norm_t = normalize_text_for_dedup(str(r.get("text", "")))
            if sname.endswith(("_train", "_val", "_cal")):
                train_norm_texts.add(norm_t)
                if sname.startswith("natural_"):
                    train_orgs.add(str(r.get("organization_id", "")))
            else:
                holdout_norm_texts.add(norm_t)
                if sname == "natural_test_unseen_org":
                    unseen_orgs.add(str(r.get("organization_id", "")))
                if sname == "natural_test_future_time" and r.get("timestamp_utc"):
                    future_dates.append(str(r["timestamp_utc"])[:10])

        if sname.endswith(("_val", "_cal")):
            for cat in CATEGORIES:
                cnt = int(cat_counts.get(cat, 0))
                if cnt < 5:
                    sparse_cal_val_strata.append({"split": sname, "category": cat, "count": cnt})

    cross_norm_overlap = len(train_norm_texts & holdout_norm_texts)
    if cross_norm_overlap != 0:
        errors.append(f"V5 normalized train+val+cal vs holdout overlap: {cross_norm_overlap}")
    unseen_overlap = len((train_orgs & unseen_orgs) - {""})
    if unseen_overlap != 0:
        errors.append(f"V5 unseen_org overlap with natural train/val/cal: {unseen_overlap}")
    min_future = min(future_dates) if future_dates else None
    if min_future is None or min_future < "2023-07-01":
        errors.append(f"V5 future_time min date below cutoff: {min_future}")

    real_public_rows = sum(v for k, v in provenance_totals.items() if k.startswith("real_public_"))
    curated_rows = sum(v for k, v in provenance_totals.items() if k.startswith("curated_"))
    return {
        "status": "PASS" if not errors else "FAIL",
        "manifest_sha256": sha256_canonical_lf(manifest_p),
        "populations": manifest.get("populations", {}),
        "provenance_totals": dict(sorted(provenance_totals.items())),
        "real_public_total": real_public_rows,
        "curated_total": curated_rows,
        "cross_split_normalized_overlap": cross_norm_overlap,
        "unseen_org_overlap": unseen_overlap,
        "future_time_min_date": min_future,
        "sparse_cal_val_strata_lt5": sparse_cal_val_strata,
        "errors": errors,
    }
