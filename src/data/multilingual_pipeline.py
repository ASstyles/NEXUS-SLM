"""Reusable multilingual data validation, normalization, leakage, and versioning pipeline.

Designed for future V5.1 / V6 authentic multilingual cohorts without mutating hash-locked
`data/v5/` gold splits. Separates:
  - authentic_public
  - partner_consented
  - research_only
  - curated_stress
  - synthetic_dev
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.commercial_guard import load_approved_license_register, validate_commercial_record
from src.utils.constants import CATEGORIES, PRIORITIES

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]")
MULTISPACE_RE = re.compile(r"\s+")
ELONGATION_RE = re.compile(r"([a-z])\1{2,}")

ALLOWED_DATA_CLASSES = {
    "authentic_public",
    "partner_consented",
    "research_only",
    "curated_stress",
    "synthetic_dev",
}

# Broad Romanized Hindi / Hinglish lexical markers (word-boundary anchored)
HINGLISH_MARKERS: Set[str] = {
    "aap", "aapka", "aapki", "aapke", "abhi", "apna", "apni", "apne", "aur", "baad", "baar",
    "baat", "band", "bata", "batao", "bhai", "bhej", "bheja", "bhejo", "bhi", "bilkul", "bina",
    "chahiye", "chal", "diya", "dijiye", "din", "dikha", "ek", "galat", "gayab", "gaya", "gaye",
    "gayi", "hai", "hain", "hamara", "hi", "ho", "hoga", "hogi", "hua", "hui", "hum", "itna",
    "ja", "jab", "jaldi", "ka", "kab", "kahan", "kal", "kam", "kar", "karna", "karne", "karo",
    "karte", "kat", "ke", "kharab", "khata", "khate", "ki", "kisi", "kiya", "ko", "koi", "kr",
    "kro", "krke", "kuch", "kya", "kyun", "lag", "laga", "lekin", "liya", "liye", "mai", "main",
    "mein", "mera", "meri", "mere", "mil", "mila", "mile", "mujhe", "na", "nahi", "nhi", "nahin",
    "nikal", "paisa", "paise", "par", "pe", "pehle", "phir", "pura", "raha", "rahi", "rahe", "rakam",
    "rha", "rhi", "rupya", "sab", "sara", "se", "sirf", "tha", "thi", "the", "to", "toh", "tum",
    "uska", "uski", "vapas", "wala", "wali", "wale", "wapas", "ya", "yaar", "ye", "yeh", "zindagi",
    "zyada",
}

# Lightweight phonetic Romanized-Hindi canonicalization for matching spelling variants
_HINGLISH_CANON_MAP: Dict[str, str] = {
    "nhi": "nahi",
    "nahin": "nahi",
    "kr": "kar",
    "kro": "karo",
    "krke": "karke",
    "krdo": "kardo",
    "krna": "karna",
    "rha": "raha",
    "rhi": "rahi",
    "gyi": "gayi",
    "gya": "gaya",
    "gye": "gaye",
    "h": "hai",
    "hn": "hain",
    "plz": "please",
    "pls": "please",
    "msg": "message",
    "ac": "account",
    "acct": "account",
    "txn": "transaction",
    "refunded": "refund",
    "wapas": "vapas",
    "khaata": "khata",
    "paise": "paisa",
    "rupay": "rupya",
    "rupee": "rupya",
    "rupees": "rupya",
    "kyu": "kyun",
    "kyunki": "kyuki",
    "bht": "bahut",
    "bohot": "bahut",
}

# Minimal Devanagari-to-ASCII transliteration table (consonants/vowels/matras) for cross-script hashing
_DEV_TO_LATIN: Dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "्": "", "़": "", "।": " ",
}


def normalize_multilingual_text(text: str, *, fold_elongations: bool = True, canonicalize_hinglish: bool = True) -> str:
    """Apply Unicode NFC normalization, zero-width stripping, whitespace folding, and optional Hinglish folding."""
    if not isinstance(text, str):
        return ""
    out = unicodedata.normalize("NFC", text)
    out = ZERO_WIDTH_RE.sub("", out)
    out = MULTISPACE_RE.sub(" ", out).strip().lower()
    if fold_elongations:
        out = ELONGATION_RE.sub(r"\1\1", out)
    if canonicalize_hinglish:
        tokens = [_HINGLISH_CANON_MAP.get(tok, tok) for tok in out.split()]
        out = " ".join(tokens)
    return out


def transliterate_devanagari_approx(text: str) -> str:
    """Approximate Devanagari -> Latin skeleton for cross-script near-duplicate screening."""
    norm = unicodedata.normalize("NFC", text or "")
    out_chars: List[str] = []
    for ch in norm:
        if ch in _DEV_TO_LATIN:
            out_chars.append(_DEV_TO_LATIN[ch])
        else:
            out_chars.append(ch.lower())
    return MULTISPACE_RE.sub(" ", "".join(out_chars)).strip()


def validate_language_tag(text: str, declared_language: str) -> Dict[str, Any]:
    """Screen language tags for script/marker consistency without silently rewriting gold data."""
    decl = (declared_language or "").strip().lower()
    has_dev = bool(DEVANAGARI_RE.search(text or ""))
    has_lat = bool(LATIN_ALPHA_RE.search(text or ""))
    low_tokens = set(re.findall(r"[a-z]+", (text or "").lower()))
    marker_hits = sorted(low_tokens & HINGLISH_MARKERS)

    issue: Optional[str] = None
    inferred_bucket = decl
    if has_dev and decl != "hindi":
        if has_lat:
            inferred_bucket = "mixed_script"
            if decl == "english":
                issue = "devanagari_present_tagged_english"
        else:
            inferred_bucket = "hindi"
            issue = "pure_devanagari_tagged_non_hindi"
    elif (not has_dev) and decl == "hindi":
        inferred_bucket = "hinglish" if marker_hits else "english_or_romanized"
        issue = "hindi_tag_missing_devanagari"
    elif decl == "hinglish" and (not has_dev) and len(marker_hits) == 0:
        inferred_bucket = "roman_no_hindi_marker"
        issue = "hinglish_tag_no_devanagari_or_hindi_marker"

    return {
        "declared_language": decl,
        "has_devanagari": has_dev,
        "has_latin": has_lat,
        "hinglish_marker_hits": marker_hits[:10],
        "inferred_bucket": inferred_bucket,
        "consistent": issue is None,
        "issue": issue,
    }


def classify_provenance_bucket(provenance: str, *, commercial_register: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """Classify a source provenance strictly into one of the five canonical data buckets."""
    pv = (provenance or "").strip()
    low = pv.lower()
    if low.startswith("synthetic_") or "synthetic" in low:
        return "synthetic_dev"
    if low.startswith("curated_") or "stress" in low or "challenge" in low:
        return "curated_stress"
    if low.startswith("partner_") or low.startswith("first_party_"):
        return "partner_consented"
    if commercial_register and pv in commercial_register:
        meta = commercial_register[pv]
        if bool(meta.get("commercial_use_permitted", False)):
            return "authentic_public"
        return "research_only"
    return "research_only"


def detect_exact_and_near_duplicates(
    reference_records: Sequence[Dict[str, Any]],
    candidate_records: Sequence[Dict[str, Any]],
    *,
    cosine_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Check exact normalized, transliteration-folded, and char (3-5) cosine near-duplicate overlap."""
    ref_texts = [str(r.get("text", "")) for r in reference_records]
    cand_texts = [str(r.get("text", "")) for r in candidate_records]
    ref_ids = [str(r.get("id", i)) for i, r in enumerate(reference_records)]
    cand_ids = [str(r.get("id", i)) for i, r in enumerate(candidate_records)]

    ref_norm_map: Dict[str, str] = {}
    ref_translit_map: Dict[str, str] = {}
    for rid, txt in zip(ref_ids, ref_texts):
        ref_norm_map.setdefault(normalize_multilingual_text(txt), rid)
        ref_translit_map.setdefault(transliterate_devanagari_approx(normalize_multilingual_text(txt)), rid)

    exact_hits: List[Dict[str, str]] = []
    translit_hits: List[Dict[str, str]] = []
    for cid, txt in zip(cand_ids, cand_texts):
        nm = normalize_multilingual_text(txt)
        if nm in ref_norm_map:
            exact_hits.append({"candidate_id": cid, "reference_id": ref_norm_map[nm]})
        tr = transliterate_devanagari_approx(nm)
        if tr in ref_translit_map and nm not in ref_norm_map:
            translit_hits.append({"candidate_id": cid, "reference_id": ref_translit_map[tr]})

    near_hits: List[Dict[str, Any]] = []
    max_cos = 0.0
    if ref_texts and cand_texts:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        x_ref = vec.fit_transform([normalize_multilingual_text(t) for t in ref_texts])
        x_cand = vec.transform([normalize_multilingual_text(t) for t in cand_texts])
        sim = (x_cand @ x_ref.T).toarray()
        max_per_row = np.max(sim, axis=1)
        arg_per_row = np.argmax(sim, axis=1)
        max_cos = float(np.max(max_per_row))
        for i, score in enumerate(max_per_row):
            if float(score) >= cosine_threshold:
                near_hits.append({
                    "candidate_id": cand_ids[i],
                    "reference_id": ref_ids[int(arg_per_row[i])],
                    "cosine_char_3_5": round(float(score), 4),
                })

    return {
        "reference_count": len(ref_texts),
        "candidate_count": len(cand_texts),
        "exact_normalized_overlaps": len(exact_hits),
        "cross_script_translit_overlaps": len(translit_hits),
        "near_duplicate_pairs": len(near_hits),
        "cosine_threshold": cosine_threshold,
        "max_cosine_observed": round(max_cos, 4),
        "exact_samples": exact_hits[:10],
        "translit_samples": translit_hits[:10],
        "near_samples": near_hits[:10],
    }


def check_label_consistency(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect identical normalized texts assigned conflicting category or priority labels."""
    by_norm_cat: Dict[str, Set[str]] = defaultdict(set)
    by_norm_ids: Dict[str, List[str]] = defaultdict(list)
    invalid_labels: List[Dict[str, str]] = []
    for i, r in enumerate(records):
        rid = str(r.get("id", i))
        cat = str(r.get("category", ""))
        prio = str(r.get("priority", ""))
        if cat not in CATEGORIES or prio not in PRIORITIES:
            invalid_labels.append({"id": rid, "category": cat, "priority": prio})
        nm = normalize_multilingual_text(str(r.get("text", "")))
        by_norm_cat[nm].add(cat)
        by_norm_ids[nm].append(rid)

    conflicts = [
        {"ids": by_norm_ids[nm], "categories": sorted(cats)}
        for nm, cats in by_norm_cat.items()
        if len(cats) > 1
    ]
    return {
        "total_records": len(records),
        "invalid_label_count": len(invalid_labels),
        "conflicting_text_label_count": len(conflicts),
        "invalid_samples": invalid_labels[:10],
        "conflict_samples": conflicts[:10],
    }


@dataclass(frozen=True)
class DatasetVersionStamp:
    """Reproducible content-addressed version stamp for a collection of split JSONL files."""

    version_tag: str
    generated_at_utc: str
    pipeline_version: str
    split_counts: Dict[str, int]
    split_sha256_lf: Dict[str, str]
    combined_sha256_lf: str
    provenance_buckets: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_and_version_splits(
    splits: Dict[str, Path],
    *,
    version_tag: str,
    train_split_names: Sequence[str] = ("nat_train", "ml_train"),
    commercial_mode: bool = False,
    ledger_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Run full provenance, license, language-tag, consistency, leakage, and version-stamp audit."""
    register: Optional[Dict[str, Dict[str, Any]]] = None
    if ledger_path is not None and ledger_path.is_file():
        register, _ = load_approved_license_register(ledger_path)

    loaded: Dict[str, List[Dict[str, Any]]] = {}
    sha_lf: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    bucket_counts: Counter[str] = Counter()
    lang_issues: Dict[str, int] = {}
    license_errors: List[str] = []

    for sname, spath in sorted(splits.items()):
        raw = spath.read_bytes().replace(b"\r\n", b"\n")
        sha_lf[sname] = hashlib.sha256(raw).hexdigest()
        recs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        loaded[sname] = recs
        counts[sname] = len(recs)
        issues = 0
        for r in recs:
            pv = str(r.get("provenance", ""))
            bucket = classify_provenance_bucket(pv, commercial_register=register)
            bucket_counts[bucket] += 1
            if not validate_language_tag(str(r.get("text", "")), str(r.get("language", "")))["consistent"]:
                issues += 1
            if commercial_mode and register is not None:
                try:
                    validate_commercial_record(r, register)
                except Exception as exc:
                    license_errors.append(f"{sname}:{r.get('id', '?')}: {exc}")
        lang_issues[sname] = issues

    all_records = [r for recs in loaded.values() for r in recs]
    consistency = check_label_consistency(all_records)

    train_records = [r for sn in train_split_names if sn in loaded for r in loaded[sn]]
    leakage: Dict[str, Dict[str, Any]] = {}
    for sname, recs in loaded.items():
        if sname in train_split_names:
            continue
        leakage[sname] = detect_exact_and_near_duplicates(train_records, recs, cosine_threshold=cosine_threshold)

    combined = hashlib.sha256(
        json.dumps(sha_lf, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stamp = DatasetVersionStamp(
        version_tag=version_tag,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        pipeline_version="multilingual_pipeline_v1",
        split_counts=counts,
        split_sha256_lf=sha_lf,
        combined_sha256_lf=combined,
        provenance_buckets=dict(sorted(bucket_counts.items())),
    )
    return {
        "version_stamp": stamp.to_dict(),
        "language_tag_issues_by_split": lang_issues,
        "label_consistency": consistency,
        "train_to_eval_leakage": leakage,
        "commercial_mode_checked": commercial_mode,
        "commercial_license_errors": license_errors[:25],
        "commercial_license_error_count": len(license_errors),
    }


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def iter_canonical_pairs(records: Iterable[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Deterministic helper returning `(normalized_text, category)` pairs for reproducible transforms."""
    return [(normalize_multilingual_text(str(r.get("text", ""))), str(r.get("category", ""))) for r in records]
