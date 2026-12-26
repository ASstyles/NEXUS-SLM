"""Pair-level exact, normalized, char_wb/word TF-IDF, and cross-script duplicate & leakage audit."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.kaggle_closure.dataset_audit import load_jsonl
from scripts.kaggle_closure.paths import ClosurePaths

# Deterministic minimal Devanagari -> Latin transliteration map strictly for cross-script candidate discovery.
_DEVA_MAP: dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "ः": "h", "्": "", "़": "", "।": " ",
}

PAIR_CSV_COLUMNS = [
    "pair_id",
    "record_a_id",
    "record_b_id",
    "original_text_a",
    "original_text_b",
    "normalized_text_a",
    "normalized_text_b",
    "char_wb_similarity",
    "word_similarity",
    "cross_script_similarity",
    "dataset",
    "split_a",
    "split_b",
    "is_cross_split",
    "split_leakage_type",
    "source_a",
    "source_b",
    "license_a",
    "license_b",
    "label_a",
    "label_b",
    "labels_match",
    "template_skeleton_match",
    "candidate_classification",
    "final_disposition",
    "reviewer_requirement",
    "duplicate_family_id",
]

_PLACEHOLDER_RE = re.compile(r"\b(?:\d+|rs\.?\s*\d+|inr\s*\d+|usd\s*\d+|₹\s*\d+|#\w+|[A-Z]{2,}\d{3,})\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]")


def normalize_text(text: str) -> str:
    """Unicode-NFKC + lowercase + punctuation/whitespace normalized text matching lineage audit."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _PUNCT_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def raw_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def normalized_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def template_skeleton(text: str) -> str:
    return _WS_RE.sub(" ", _PLACEHOLDER_RE.sub("<NUM>", normalize_text(text))).strip()


def transliterate_deva_lite(text: str) -> str:
    norm = normalize_text(text)
    if not any(0x0900 <= ord(c) <= 0x097F for c in norm):
        return norm
    return "".join(_DEVA_MAP.get(ch, ch) for ch in norm)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _split_role(sp: str) -> str:
    if sp.endswith("/train"):
        return "train"
    if sp.endswith("/val") or sp.endswith("/cal"):
        return "val_cal"
    return "eval"


def _classify_pair(
    *,
    raw_eq: bool,
    norm_eq: bool,
    char_sim: float,
    word_sim: float,
    xscript_sim: float,
    lang_a: str,
    lang_b: str,
    label_a: str,
    label_b: str,
    skel_eq: bool,
    is_cross_split: bool,
    leakage_type: str,
) -> tuple[str, str, str]:
    """Classify candidate pair conservatively without auto-deleting valid independent examples."""
    same_label = label_a == label_b
    diff_script = (lang_a != lang_b) and ({lang_a, lang_b} <= {"hindi", "hinglish", "english"})

    if raw_eq or norm_eq:
        if not same_label:
            return ("label_conflict", "quarantine_for_human_adjudication", "HUMAN_REVIEW_REQUIRED")
        disp = "group_split_leak_candidate" if is_cross_split else "confirmed_within_split_duplicate"
        return ("confirmed_duplicate", disp, "SPLIT_GROUP_ASSIGNMENT_REQUIRED" if is_cross_split else "OPTIONAL_REVIEW")

    if diff_script and xscript_sim >= 0.85:
        if not same_label:
            return ("label_conflict", "quarantine_cross_script_conflict", "HUMAN_REVIEW_REQUIRED")
        return ("cross_script_equivalent", "keep_documented_monitor_split", "HUMAN_REVIEW_REQUIRED")

    if not same_label and (char_sim >= 0.90 or word_sim >= 0.90):
        return ("label_conflict", "quarantine_high_sim_label_conflict", "HUMAN_REVIEW_REQUIRED")

    if skel_eq and not same_label:
        return ("shared_template_distinct_intent", "retain_both_distinct_intent", "LOW_PRIORITY_REVIEW")

    if char_sim >= 0.93 or word_sim >= 0.92:
        disp = (
            "quarantine_cross_split_review"
            if leakage_type == "cross_split_train_eval_leak"
            else "human_review_near_duplicate"
        )
        return ("human_review_required", disp, "HUMAN_REVIEW_REQUIRED")

    if skel_eq and same_label:
        return ("near_duplicate_independent", "retain_documented_template_family", "OPTIONAL_REVIEW")

    return ("near_duplicate_independent", "retain_documented", "NONE_AUTOMATED_FLAG_ONLY")


def audit_dataset_duplicates(
    base_dir: Path,
    dataset_name: str,
    provenance_register: dict[str, Any],
    *,
    threshold: float = 0.85,
    chunk_size: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact, normalized, char_wb (3,5), word (1,2), and cross-script TF-IDF candidate discovery."""
    core_splits = sorted(
        p.relative_to(base_dir).as_posix().replace(".jsonl", "")
        for p in base_dir.glob("*/*.jsonl")
        if not p.relative_to(base_dir).as_posix().startswith("challenge/")
    )
    records: list[dict[str, Any]] = []
    for sp in core_splits:
        for r in load_jsonl(base_dir / f"{sp}.jsonl"):
            prov = str(r.get("provenance", "UNKNOWN"))
            p_meta = provenance_register.get(prov, {})
            txt = str(r.get("text", ""))
            records.append(
                {
                    "id": str(r.get("id", "")),
                    "split": sp,
                    "text": txt,
                    "norm": normalize_text(txt),
                    "raw_hash": raw_hash(txt),
                    "norm_hash": normalized_hash(txt),
                    "skel": template_skeleton(txt),
                    "xscript": transliterate_deva_lite(txt),
                    "lang": str(r.get("language", "unknown")),
                    "label": str(r.get("category", "unknown")),
                    "source": prov,
                    "license": str(p_meta.get("license_id", "LICENSE_UNVERIFIED")),
                }
            )

    n = len(records)
    if n < 2:
        return [], {"dataset": dataset_name, "record_count": n, "pair_count": 0}

    docs = [rec["norm"] for rec in records]
    xdocs = [rec["xscript"] for rec in records]

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, max_features=60000)
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    x_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, max_features=60000)

    X_char = char_vec.fit_transform(docs)
    X_word = word_vec.fit_transform(docs)
    X_xs = x_vec.fit_transform(xdocs)

    candidate_pairs: dict[tuple[int, int], tuple[float, float, float]] = {}

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_c = (X_char[start:end] @ X_char.T).toarray()
        sim_w = (X_word[start:end] @ X_word.T).toarray()
        rows_idx, cols_idx = np.where((sim_c >= threshold) | (sim_w >= threshold))
        for ri, ci in zip(rows_idx, cols_idx):
            i = start + int(ri)
            j = int(ci)
            if j <= i:
                continue
            if records[i]["split"] == records[j]["split"] and records[i]["norm_hash"] != records[j]["norm_hash"]:
                continue
            sc = float(sim_c[ri, ci])
            sw = float(sim_w[ri, ci])
            sx = float((X_xs[i] @ X_xs[j].T).toarray()[0, 0])
            candidate_pairs[(i, j)] = (sc, sw, sx)

    # Also detect exact / normalized matches even if empty/very short text escaped TF-IDF
    norm_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        norm_buckets[rec["norm_hash"]].append(idx)
    for idxs in norm_buckets.values():
        if len(idxs) > 1:
            for a_pos in range(len(idxs)):
                for b_pos in range(a_pos + 1, len(idxs)):
                    i, j = min(idxs[a_pos], idxs[b_pos]), max(idxs[a_pos], idxs[b_pos])
                    candidate_pairs.setdefault((i, j), (1.0, 1.0, 1.0))

    uf = _UnionFind()
    for i, j in candidate_pairs:
        uf.union(records[i]["id"], records[j]["id"])

    rows_out: list[dict[str, Any]] = []
    class_counts: dict[str, int] = defaultdict(int)
    leak_counts: dict[str, int] = defaultdict(int)
    char_ge_085 = 0
    word_ge_085 = 0
    exact_cross = 0
    norm_cross = 0

    for pair_idx, ((i, j), (sc, sw, sx)) in enumerate(sorted(candidate_pairs.items()), start=1):
        ra, rb = records[i], records[j]
        is_cross = ra["split"] != rb["split"]
        role_a, role_b = _split_role(ra["split"]), _split_role(rb["split"])
        if not is_cross:
            leak_type = "within_split"
        elif role_a == role_b == "train":
            leak_type = "cross_train_subset_overlap"
        elif {role_a, role_b} == {"train", "eval"} or {role_a, role_b} == {"train", "val_cal"}:
            leak_type = "cross_split_train_eval_leak"
        else:
            leak_type = "cross_eval_or_val_overlap"

        raw_eq = ra["raw_hash"] == rb["raw_hash"]
        norm_eq = ra["norm_hash"] == rb["norm_hash"]
        skel_eq = ra["skel"] == rb["skel"]
        if is_cross and raw_eq:
            exact_cross += 1
        if is_cross and norm_eq:
            norm_cross += 1
        if is_cross and sc >= threshold:
            char_ge_085 += 1
        if is_cross and sw >= threshold:
            word_ge_085 += 1

        cand_cls, disp, req = _classify_pair(
            raw_eq=raw_eq,
            norm_eq=norm_eq,
            char_sim=sc,
            word_sim=sw,
            xscript_sim=sx,
            lang_a=ra["lang"],
            lang_b=rb["lang"],
            label_a=ra["label"],
            label_b=rb["label"],
            skel_eq=skel_eq,
            is_cross_split=is_cross,
            leakage_type=leak_type,
        )
        class_counts[cand_cls] += 1
        leak_counts[leak_type] += 1
        fam = f"fam_{hashlib.sha256(uf.find(ra['id']).encode('utf-8')).hexdigest()[:8]}"

        rows_out.append(
            {
                "pair_id": f"{dataset_name}_dup_{pair_idx:04d}",
                "record_a_id": ra["id"],
                "record_b_id": rb["id"],
                "original_text_a": ra["text"][:500],
                "original_text_b": rb["text"][:500],
                "normalized_text_a": ra["norm"][:500],
                "normalized_text_b": rb["norm"][:500],
                "char_wb_similarity": round(sc, 4),
                "word_similarity": round(sw, 4),
                "cross_script_similarity": round(sx, 4),
                "dataset": dataset_name,
                "split_a": ra["split"],
                "split_b": rb["split"],
                "is_cross_split": is_cross,
                "split_leakage_type": leak_type,
                "source_a": ra["source"],
                "source_b": rb["source"],
                "license_a": ra["license"],
                "license_b": rb["license"],
                "label_a": ra["label"],
                "label_b": rb["label"],
                "labels_match": ra["label"] == rb["label"],
                "template_skeleton_match": skel_eq,
                "candidate_classification": cand_cls,
                "final_disposition": disp,
                "reviewer_requirement": req,
                "duplicate_family_id": fam,
            }
        )

    summary = {
        "dataset": dataset_name,
        "core_splits_checked": core_splits,
        "record_count": n,
        "threshold": threshold,
        "total_candidate_pairs": len(rows_out),
        "cross_split_exact_collisions": exact_cross,
        "cross_split_normalized_collisions": norm_cross,
        "cross_split_char_wb_ge_085": char_ge_085,
        "cross_split_word_ge_085": word_ge_085,
        "by_classification": dict(sorted(class_counts.items())),
        "by_leakage_type": dict(sorted(leak_counts.items())),
        "human_review_required_count": sum(1 for r in rows_out if r["reviewer_requirement"] == "HUMAN_REVIEW_REQUIRED"),
        "confirmed_cross_split_leakage": norm_cross > 0 or exact_cross > 0,
    }
    return rows_out, summary


def write_pairs_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in PAIR_CSV_COLUMNS})


def run_duplicate_detection(paths: ClosurePaths) -> dict[str, Any]:
    """Reproduce and export pair-level duplicate CSVs for both research and commercial subsets."""
    import json

    paths.ensure_dirs()
    lic_path = paths.repo_root / "evidence/data_governance/dataset_v5_license_audit.json"
    lic_data = json.loads(lic_path.read_text(encoding="utf-8")) if lic_path.exists() else {}
    prov_reg = lic_data.get("provenance_register", {})

    r_rows, r_sum = audit_dataset_duplicates(paths.repo_root / "data/v5", "data_v5_research", prov_reg)
    c_rows, c_sum = audit_dataset_duplicates(
        paths.repo_root / "data/v5_commercial_subset", "data_v5_commercial", prov_reg
    )

    r_csv = paths.data_quality_dir / "research_duplicate_pairs.csv"
    c_csv = paths.data_quality_dir / "commercial_duplicate_pairs.csv"
    write_pairs_csv(r_csv, r_rows)
    write_pairs_csv(c_csv, c_rows)

    return {
        "schema_version": "duplicate_detection_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_pairs_csv": str(r_csv),
        "commercial_pairs_csv": str(c_csv),
        "research_summary": r_sum,
        "commercial_summary": c_sum,
    }
