#!/usr/bin/env python3
"""Reproducible data-quality, provenance, leakage, and language-audit script for Dataset V5.

Checks:
  - Split sizes, license/source provenance breakdown, LF & raw SHA-256 checksums.
  - Exact and normalized duplicate leakage across train/val/cal/test.
  - Near-duplicate TF-IDF char_wb (3-5) cosine similarity (>= 0.85) train vs test.
  - Per-language class distribution (EN / HI / Hinglish) highlighting zero-support train classes.
  - Label consistency conflicts (identical normalized text mapped to multiple categories).
  - Heuristic script / language-tag mismatch flags (e.g. pure ASCII tweets tagged hinglish without Hindi tokens).

Never modifies any dataset file. Emits JSON report to evidence/research/v5_data_quality_and_leakage_audit.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.constants import CATEGORIES  # noqa: E402

OUT_JSON = ROOT / "evidence" / "research" / "v5_data_quality_and_leakage_audit.json"

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_MARKERS: Set[str] = {
    "mera", "meri", "mere", "nahi", "nhi", "nai", "hai", "hain", "hua", "hui", "hue",
    "kar", "karo", "kardo", "karna", "kiya", "ho", "raha", "rahi", "rahe", "gaya", "gayi",
    "gaye", "mera", "mujhe", "hum", "aap", "aapka", "kya", "kyu", "kyun", "kab", "kaise",
    "bhi", "par", "pe", "se", "ko", "ka", "ki", "ke", "mein", "me", "paisa", "paise",
    "kat", "kata", "wapas", "batao", "bta", "jaldi", "abhi", "bhai", "yaar", "sir",
    "pareshan", "dikkat", "chal", "rha", "rhi", "rhe", "tha", "thi", "the", "hoga",
    "hogi", "honge", "bohot", "bahut", "thoda", "lekin", "magar", "aur", "ya", "wala",
    "wali", "wale", "kr", "krdo", "krna", "h", "ni", "b", "k", "plz", "ji",
}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_text(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _sha_pair(path: Path) -> Dict[str, str]:
    raw = path.read_bytes()
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "lf_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    }


def main() -> int:
    split_files = {
        "nat_train": ROOT / "data" / "v5" / "natural" / "train.jsonl",
        "nat_val": ROOT / "data" / "v5" / "natural" / "val.jsonl",
        "nat_cal": ROOT / "data" / "v5" / "natural" / "cal.jsonl",
        "nat_test": ROOT / "data" / "v5" / "natural" / "test.jsonl",
        "nat_unseen_org": ROOT / "data" / "v5" / "natural" / "test_unseen_org.jsonl",
        "nat_future_time": ROOT / "data" / "v5" / "natural" / "test_future_time.jsonl",
        "ml_train": ROOT / "data" / "v5" / "multilingual" / "train.jsonl",
        "ml_val": ROOT / "data" / "v5" / "multilingual" / "val.jsonl",
        "ml_cal": ROOT / "data" / "v5" / "multilingual" / "cal.jsonl",
        "ml_test": ROOT / "data" / "v5" / "multilingual" / "test.jsonl",
        "challenge": ROOT / "data" / "v5" / "challenge" / "enriched_safety_challenge_v5.jsonl",
    }

    splits: Dict[str, List[Dict[str, Any]]] = {}
    hashes: Dict[str, Dict[str, str]] = {}
    provenance_by_split: Dict[str, Dict[str, int]] = {}
    license_by_split: Dict[str, Dict[str, int]] = {}
    for name, p in split_files.items():
        rows = _load_jsonl(p)
        splits[name] = rows
        hashes[name] = _sha_pair(p)
        provenance_by_split[name] = dict(Counter(str(r.get("source", r.get("provenance", "unknown"))) for r in rows).most_common())
        license_by_split[name] = dict(Counter(str(r.get("license", r.get("license_status", "unknown"))) for r in rows).most_common())

    # Deduplicated global union stats (nat + ml splits only, matching dataset_v5_manifest.json)
    manifest_path = ROOT / "data" / "v5" / "dataset_v5_manifest.json"
    manifest_hashes = _sha_pair(manifest_path)

    # Exact & normalized train->eval leakage
    train_rows = splits["nat_train"] + splits["ml_train"]
    train_exact = {str(r["text"]).strip() for r in train_rows}
    train_norm = {_norm_text(str(r["text"])) for r in train_rows if _norm_text(str(r["text"]))}

    leakage: Dict[str, Dict[str, Any]] = {}
    train_texts_norm = [_norm_text(str(r["text"])) for r in train_rows]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    x_tr = vec.fit_transform(train_texts_norm)

    for ev_name in ("nat_val", "nat_cal", "nat_test", "nat_unseen_org", "nat_future_time", "ml_val", "ml_cal", "ml_test"):
        ev_rows = splits[ev_name]
        ev_norm = [_norm_text(str(r["text"])) for r in ev_rows]
        exact_hits = sum(1 for r in ev_rows if str(r["text"]).strip() in train_exact)
        norm_hits = sum(1 for t in ev_norm if t and t in train_norm)
        x_ev = vec.transform(ev_norm)
        sim = cosine_similarity(x_ev, x_tr)
        max_sims = sim.max(axis=1) if sim.shape[1] > 0 else np.zeros(len(ev_rows))
        near_85_idxs = [int(i) for i in np.where(max_sims >= 0.85)[0]]
        near_90_idxs = [int(i) for i in np.where(max_sims >= 0.90)[0]]
        examples_90 = []
        for idx in near_90_idxs[:5]:
            tr_best = int(np.argmax(sim[idx]))
            examples_90.append({
                "eval_id": ev_rows[idx].get("id", f"{ev_name}_{idx}"),
                "train_id": train_rows[tr_best].get("id", f"train_{tr_best}"),
                "cosine_char_3_5": round(float(max_sims[idx]), 4),
            })
        leakage[ev_name] = {
            "eval_rows": len(ev_rows),
            "exact_text_overlap": exact_hits,
            "normalized_text_overlap": norm_hits,
            "char_ngram_cosine_ge_085": len(near_85_idxs),
            "char_ngram_cosine_ge_090": len(near_90_idxs),
            "max_cosine_observed": round(float(np.max(max_sims)) if len(max_sims) else 0.0, 4),
            "sample_ge_090_pairs": examples_90,
        }

    # Label consistency across identical normalized text
    norm_to_cats: Dict[str, Set[str]] = defaultdict(set)
    norm_to_ids: Dict[str, List[str]] = defaultdict(list)
    for sn, rows in splits.items():
        if sn == "challenge":
            continue
        for r in rows:
            nt = _norm_text(str(r["text"]))
            if nt:
                norm_to_cats[nt].add(str(r["category"]))
                norm_to_ids[nt].append(f"{sn}:{r.get('id', '?')}")
    label_conflicts = [
        {"ids": norm_to_ids[nt][:6], "categories": sorted(cats)}
        for nt, cats in norm_to_cats.items()
        if len(cats) > 1
    ]

    # Per-language class counts for ml_train & ml_test
    ml_dist: Dict[str, Dict[str, Dict[str, int]]] = {}
    for sn in ("ml_train", "ml_val", "ml_cal", "ml_test"):
        by_lang: Dict[str, Dict[str, int]] = {}
        for lang in ("english", "hindi", "hinglish"):
            c = Counter(str(r["category"]) for r in splits[sn] if str(r.get("language", "")).lower() == lang)
            by_lang[lang] = {cat: int(c.get(cat, 0)) for cat in CATEGORIES}
        ml_dist[sn] = by_lang

    zero_train_present_test: Dict[str, List[Dict[str, Any]]] = {}
    for lang in ("english", "hindi", "hinglish"):
        gaps = []
        for cat in CATEGORIES:
            tr_c = ml_dist["ml_train"][lang][cat]
            te_c = ml_dist["ml_test"][lang][cat]
            if tr_c == 0 and te_c > 0:
                gaps.append({"category": cat, "ml_train": tr_c, "ml_test": te_c})
        zero_train_present_test[lang] = gaps

    # Script / language-tag anomaly audit on ml_train + ml_test
    lang_anomalies: Dict[str, Any] = {}
    for sn in ("ml_train", "ml_test"):
        dev_not_hindi = []
        ascii_hinglish_no_marker = []
        hindi_no_devanagari = []
        for r in splits[sn]:
            txt = str(r["text"])
            lang = str(r.get("language", "")).lower()
            has_dev = bool(DEVANAGARI_RE.search(txt))
            toks = set(re.findall(r"[a-z]+", txt.lower()))
            if has_dev and lang != "hindi":
                dev_not_hindi.append({"id": r.get("id"), "language": lang, "source": r.get("source")})
            if lang == "hindi" and not has_dev:
                hindi_no_devanagari.append({"id": r.get("id"), "source": r.get("source")})
            if lang == "hinglish" and not has_dev and not (toks & HINGLISH_MARKERS):
                ascii_hinglish_no_marker.append({"id": r.get("id"), "source": r.get("source"), "category": r.get("category")})
        lang_anomalies[sn] = {
            "total_rows": len(splits[sn]),
            "devanagari_tagged_non_hindi_count": len(dev_not_hindi),
            "devanagari_tagged_non_hindi": dev_not_hindi[:10],
            "hindi_without_devanagari_count": len(hindi_no_devanagari),
            "hindi_without_devanagari": hindi_no_devanagari[:10],
            "hinglish_no_dev_no_marker_count": len(ascii_hinglish_no_marker),
            "hinglish_no_dev_no_marker_ids": [x["id"] for x in ascii_hinglish_no_marker[:25]],
        }

    # Internal counts by language for ml_train & ml_test
    ml_lang_totals = {
        sn: dict(Counter(str(r.get("language", "unknown")).lower() for r in splits[sn]))
        for sn in ("ml_train", "ml_val", "ml_cal", "ml_test")
    }

    report = {
        "schema_version": "v5_data_quality_and_leakage_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_v5_manifest_hashes": manifest_hashes,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_hashes": hashes,
        "ml_language_totals": ml_lang_totals,
        "provenance_by_split": provenance_by_split,
        "license_by_split": license_by_split,
        "train_to_eval_leakage": leakage,
        "cross_split_label_conflicts_count": len(label_conflicts),
        "cross_split_label_conflicts_sample": label_conflicts[:15],
        "ml_per_language_class_distribution": ml_dist,
        "zero_ml_train_present_ml_test_gaps": zero_train_present_test,
        "language_tag_anomalies": lang_anomalies,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("ML lang totals:", ml_lang_totals)
    print("Zero-train present-test gaps:", zero_train_present_test)
    print("Leakage exact/norm/near>=0.90:", {
        k: (v["exact_text_overlap"], v["normalized_text_overlap"], v["char_ngram_cosine_ge_090"], v["max_cosine_observed"])
        for k, v in leakage.items()
    })
    print("Label conflicts:", len(label_conflicts))
    print("Hinglish no-marker counts:", {
        k: v["hinglish_no_dev_no_marker_count"] for k, v in lang_anomalies.items()
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
