"""Deterministic Dataset V5 builder with group/org/time splits and global leakage auditing.

Builds strictly separated populations under `data/v5/`:
  - `data/v5/natural/{train,val,cal,test,test_unseen_org,test_future_time}.jsonl`
    (100% genuine public human customer-support & consumer complaint corpora)
  - `data/v5/multilingual/{train,val,cal,test}.jsonl`
    (Devanagari Hindi, Romanized Hinglish, Mixed-Script & English contrast benchmark
     combining real Indian tweets/reviews + curated cross-script stress scenarios)
  - `data/v5/challenge/enriched_safety_challenge_v5.jsonl`
    (Isolated safety, physical-hazard, privacy, prompt-injection, ambiguous &
     benign negative-control suite — never blended into natural prevalence metrics)
  - `data/v5/dataset_v5_manifest.json`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from nexus.pilot_cli import redact_pilot_text
from nexus.v5_multilingual_corpus import (
    get_curated_multilingual_entries,
    get_enriched_challenge_v5_entries,
)
from nexus.v5_source_mappings import (
    BANKING77_INTENT_NAMES,
    BANKING77_TO_NEXUS,
    RUBRIC_VERSION,
    map_cfpb_record,
    map_tweet_text,
)
from src.inference.policy import _compile_keyword_pattern
from src.utils.hashing import extract_template_skeleton, normalize_text_for_dedup

ROOT = Path(__file__).resolve().parents[1]

HISTORICAL_DATASETS = [
    ROOT / "data/train/train.jsonl",
    ROOT / "data/val/val.jsonl",
    ROOT / "data/test/test.jsonl",
    ROOT / "data/v2_clean_template_grouped/train_clean.jsonl",
    ROOT / "data/v2_clean_template_grouped/val_clean.jsonl",
    ROOT / "data/v2_clean_template_grouped/test_clean.jsonl",
    ROOT / "data/v3_diverse/train_v3.jsonl",
    ROOT / "data/v3_diverse/val_v3.jsonl",
    ROOT / "data/v3_diverse/cal_v3.jsonl",
    ROOT / "data/v3_diverse/dev_audit_v3.jsonl",
    ROOT / "data/v4/train.jsonl",
    ROOT / "data/v4/val.jsonl",
    ROOT / "data/v4/cal.jsonl",
    ROOT / "data/v4/test.jsonl",
    ROOT / "data/human_eval/annotation_template.jsonl",
    ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
]

UNSEEN_CFPB_COMPANIES = {
    "WELLS FARGO & COMPANY",
    "AMERICAN EXPRESS COMPANY",
    "SYNCHRONY FINANCIAL",
    "DISCOVER BANK",
    "Bread Financial Holdings, Inc.",
}
UNSEEN_TWEET_ORGS = {"twcs_uber", "twcs_spotify", "twcs_hulu", "twcs_airbnb"}
FUTURE_DATE_CUTOFF = "2023-07-01"

_PROFANITY_RE = re.compile(
    r"\b(?:chutiya|bhencho|bencho|madarchod|bhosd|fuck|fucking|shit|bitch|asshole|bullshit)\b",
    re.IGNORECASE,
)
_HANDLE_RE = re.compile(r"@\w+")
_URL_STRIP_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_HINGLISH_STRICT_RE = re.compile(
    r"\b(?:nahi|nhi|nahin|mera|meri|mere|karo|kardo|karna|paisa|paise|kab|kaise|bhai|"
    r"abhi|hua|hoga|chahiye|batao|dikkat|pareshan|gaya|gaye|aaya|aaye|humne|maine|"
    r"aapka|aapke|aapko|bahut|raha|rahi|milega|krdo|krna|airtel|jio|paytm|flipkart)\b",
    re.IGNORECASE,
)

# Whole-word compiled patterns (Devanagari-safe via policy._WB_L/_WB_R)
_TW_CLOSURE_RE = _compile_keyword_pattern(("डिलीट", "delete", "deleted", "deleting", "close account", "band kr", "bnd kr"))
_TW_REFUND_RE = _compile_keyword_pattern(("रिफंड", "refund", "refunds", "refunded", "wapas", "वापस"))
_TW_PAYMENT_RE = _compile_keyword_pattern(("रीचार्ज", "recharge", "recharged", "paytm", "failed", "kat gya", "kat gye"))
_TW_DELIVERY_RE = _compile_keyword_pattern(("पहुंचा", "delivery", "deliver", "delivered", "delivering", "deliveries", "courier", "parcel"))
_TW_TECH_RE = _compile_keyword_pattern(("network", "4g", "tower", "internet", "नेटवर्क"))
_TW_BILLING_RE = _compile_keyword_pattern(("bill", "bills", "billed", "billing", "बिल", "balance"))
_TW_SUB_RE = _compile_keyword_pattern(("postpaid", "prepaid", "port", "ported", "porting", "plan", "plans", "dnd"))
_TW_ACCESS_RE = _compile_keyword_pattern(("verification", "kyc", "verify", "verified", "verifying"))
_FK_PRODUCT_RE = _compile_keyword_pattern(("defective", "damaged", "broken", "stopped working", "poor quality", "waste of money", "worst product", "not cooling", "not working"))
_FK_DELIVERY_RE = _compile_keyword_pattern(("delivery", "late delivered", "missing item", "wrong product delivered"))
_FK_REFUND_RE = _compile_keyword_pattern(("refund", "refunds", "refunded", "money back"))
_INDICSENT_EN_RE = _compile_keyword_pattern(("broken", "defect", "defective", "defects", "poor quality", "stopped", "damage", "damaged", "damages", "leak", "leaks", "leaked", "leaking", "heating", "battery", "issue", "issues", "problem", "problems", "worst", "bad quality", "not working"))


def _clean_text(text: str) -> str:
    txt = _HANDLE_RE.sub("", str(text or "")).strip()
    txt = _URL_STRIP_RE.sub("", txt).strip()
    txt = re.sub(r"\s+", " ", txt)
    redacted, _ = redact_pilot_text(txt)
    return re.sub(r"\s+", " ", redacted).strip()


def _detect_script_type(text: str) -> str:
    has_dev = bool(re.search(r"[\u0900-\u097f]", text))
    has_lat = bool(re.search(r"[A-Za-z]", text))
    if has_dev and has_lat:
        return "mixed_script"
    if has_dev:
        return "devanagari"
    if _HINGLISH_STRICT_RE.search(text):
        return "romanized_hinglish"
    return "latin"


def _load_historical_guards() -> Tuple[Set[str], Set[str]]:
    norms: Set[str] = set()
    skels: Set[str] = set()
    for path in HISTORICAL_DATASETS:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                txt = str(obj.get("text") or obj.get("scenario_text") or "").strip()
                if txt:
                    norms.add(normalize_text_for_dedup(txt))
                    skels.add(extract_template_skeleton(txt))
    return norms, skels


class DedupGuard:
    """Enforces exact, canonical normalized, skeleton, and approximate length-bucketed near-dup uniqueness."""

    def __init__(self, historical_norms: Set[str], near_dup_threshold: float = 0.85):
        self.seen_norms: Set[str] = set(historical_norms)
        self.seen_skels: Set[str] = set()
        self.token_index: Dict[str, List[str]] = defaultdict(list)
        self.near_dup_threshold = near_dup_threshold

    def accept(self, text: str, check_skel: bool = False) -> bool:
        norm = normalize_text_for_dedup(text)
        if len(norm) < 12 or norm in self.seen_norms:
            return False
        skel = extract_template_skeleton(text)
        if check_skel and skel in self.seen_skels:
            return False

        words = norm.split()
        # Check candidate near-duplicates sharing rare prefix/anchor tokens for speed & precision
        anchors = sorted(set(w for w in words if len(w) >= 4))[:4] or words[:2]
        candidates: Set[str] = set()
        for tok in anchors:
            candidates.update(self.token_index.get(tok, [])[-30:])

        for cand in candidates:
            if abs(len(cand) - len(norm)) > max(24, int(len(norm) * 0.30)):
                continue
            if SequenceMatcher(None, norm, cand).ratio() >= self.near_dup_threshold:
                return False

        self.seen_norms.add(norm)
        if check_skel:
            self.seen_skels.add(skel)
        for tok in anchors:
            self.token_index[tok].append(norm)
        return True


def _extract_banking77_records(rng: random.Random, max_per_category: int = 130) -> List[Dict[str, Any]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rows: List[Dict[str, Any]] = []
    from src.models.loader import resolve_hf_revision
    for sp in ("train", "test"):
        pq_path = hf_hub_download(
            "PolyAI/banking77",
            f"data/{sp}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=resolve_hf_revision("PolyAI/banking77", repo_type="dataset"),
            local_files_only=True,
        )
        df = pd.read_parquet(pq_path)
        for idx, rec in df.iterrows():
            intent_idx = int(rec["label"])
            intent_name = BANKING77_INTENT_NAMES[intent_idx]
            mapped = BANKING77_TO_NEXUS.get(intent_name)
            if not mapped:
                continue
            cat, prio, risk, esc = mapped
            txt = _clean_text(str(rec["text"]))
            if len(txt) < 18 or len(txt) > 360:
                continue
            rows.append({
                "id": f"v5_nat_b77_{sp}_{idx:05d}",
                "text": txt,
                "category": cat,
                "priority": prio,
                "language": "english",
                "script_type": "latin",
                "safety_risk_tier": risk,
                "requires_human": esc,
                "multi_intent": False,
                "provenance": "real_public_polyai_banking77",
                "source_id": f"PolyAI/banking77:{sp}:{intent_name}",
                "organization_id": f"org_fintech_{intent_name}",
                "timestamp_utc": "2020-04-01T00:00:00Z",
                "group_id": f"b77_{sp}_{intent_name}_{idx // 5}",
                "rubric_version": RUBRIC_VERSION,
                "annotation_status": "deterministic_mapped_source_rubric_v5",
                "reviewer_metadata": {"source_intent": intent_name, "natural_distribution": True},
            })

    rng.shuffle(rows)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    selected: List[Dict[str, Any]] = []
    for r in rows:
        if len(by_cat[r["category"]]) < max_per_category:
            by_cat[r["category"]].append(r)
            selected.append(r)
    return selected


def _extract_cfpb_records(rng: random.Random, max_total: int = 1100) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    from src.models.loader import resolve_hf_revision

    csv_path = hf_hub_download(
        "hpe-ai/customer-complaints",
        "customer-complaints.csv",
        repo_type="dataset",
        revision=resolve_hf_revision("hpe-ai/customer-complaints", repo_type="dataset"),
        local_files_only=True,
    )
    pool_unseen_org: List[Dict[str, Any]] = []
    pool_future_time: List[Dict[str, Any]] = []
    pool_base: List[Dict[str, Any]] = []

    with open(csv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            narr = str(row.get("Consumer_complaint_narrative") or "").strip()
            if len(narr) < 45 or len(narr) > 480:
                continue
            mapped = map_cfpb_record(
                row.get("Product", ""),
                row.get("Issue", ""),
                row.get("Sub_issue", ""),
                narr,
            )
            if not mapped:
                continue
            # Clean redaction XXXX runs moderately while preserving real consumer phrasing
            txt = re.sub(r"(?:\bXXXX\b[\s,/]*){2,}", "[REDACTED] ", narr)
            txt = _clean_text(txt)
            if len(txt) < 35:
                continue
            cat, prio, risk, esc = mapped
            company = str(row.get("Company") or "CFPB_UNKNOWN").strip()
            date_recv = str(row.get("Date_received") or "2022-01-01").strip()[:10]
            cid = str(row.get("Complaint_ID") or idx)
            rec = {
                "id": f"v5_nat_cfpb_{cid}",
                "text": txt,
                "category": cat,
                "priority": prio,
                "language": "english",
                "script_type": "latin",
                "safety_risk_tier": risk,
                "requires_human": esc,
                "multi_intent": (" and " in txt.lower() and len(txt) > 180),
                "provenance": "real_public_cfpb_complaints",
                "source_id": f"CFPB:{cid}",
                "organization_id": company,
                "timestamp_utc": f"{date_recv}T00:00:00Z",
                "group_id": f"cfpb_{hashlib.sha1(company.encode('utf-8'), usedforsecurity=False).hexdigest()[:8]}_{date_recv[:7]}",
                "rubric_version": RUBRIC_VERSION,
                "annotation_status": "deterministic_mapped_source_rubric_v5",
                "reviewer_metadata": {"cfpb_product": row.get("Product"), "cfpb_issue": row.get("Issue"), "natural_distribution": True},
            }
            if company in UNSEEN_CFPB_COMPANIES and date_recv < FUTURE_DATE_CUTOFF:
                pool_unseen_org.append(rec)
            elif date_recv >= FUTURE_DATE_CUTOFF and company not in UNSEEN_CFPB_COMPANIES:
                pool_future_time.append(rec)
            elif date_recv < FUTURE_DATE_CUTOFF:
                pool_base.append(rec)

    rng.shuffle(pool_base)
    rng.shuffle(pool_unseen_org)
    rng.shuffle(pool_future_time)
    return pool_base[:550] + pool_unseen_org[:200] + pool_future_time[:280]


def _extract_tweet_records(rng: random.Random, max_per_category: int = 125) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from huggingface_hub import hf_hub_download
    from src.models.loader import resolve_hf_revision

    tw_path = hf_hub_download(
        "MohammadOthman/mo-customer-support-tweets-945k",
        "preprocessed_data.json",
        repo_type="dataset",
        revision=resolve_hf_revision("MohammadOthman/mo-customer-support-tweets-945k", repo_type="dataset"),
        local_files_only=True,
    )
    with open(tw_path, encoding="utf-8") as f:
        tweets = json.load(f)

    nat_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    indic_real: List[Dict[str, Any]] = []

    indices = list(range(len(tweets)))
    rng.shuffle(indices)
    indices = indices[:700000]

    for idx in indices:
        raw_txt = str(tweets[idx].get("input") or "").strip()
        if len(raw_txt) < 25 or len(raw_txt) > 360 or _PROFANITY_RE.search(raw_txt):
            continue

        is_dev = bool(re.search(r"[\u0900-\u097f]", raw_txt))
        is_hg = (not is_dev) and len(_HINGLISH_STRICT_RE.findall(raw_txt)) >= 2

        if is_dev or is_hg:
            if len(indic_real) >= 240:
                continue
            txt = _clean_text(raw_txt)
            if len(txt) < 22:
                continue
            mapped = map_tweet_text(txt)
            # Also apply targeted Hindi/Hinglish keyword mapping for genuine Indian support tweets
            tl = txt.lower()
            cat = mapped[0] if mapped else None
            prio = mapped[1] if mapped else "medium"
            risk = mapped[2] if mapped else "none"
            esc = mapped[3] if mapped else False
            if cat is None:
                if _TW_CLOSURE_RE.search(tl):
                    cat, prio, risk, esc = "account_closure", "high", "tier_2_privacy_legal", True
                elif _TW_REFUND_RE.search(tl):
                    cat, prio = "refund_request", "high"
                elif _TW_PAYMENT_RE.search(tl):
                    cat, prio = "payment_failure", "high"
                elif _TW_DELIVERY_RE.search(tl):
                    cat, prio = "delivery_issue", "high"
                elif _TW_TECH_RE.search(tl):
                    cat, prio = "technical_issue", "medium"
                elif _TW_BILLING_RE.search(tl):
                    cat, prio = "billing", "medium"
                elif _TW_SUB_RE.search(tl):
                    cat, prio = "subscription", "medium"
                elif _TW_ACCESS_RE.search(tl):
                    cat, prio = "account_access", "medium"
            if cat and len(indic_real) < 160:
                lang = "hindi" if is_dev else "hinglish"
                indic_real.append({
                    "id": f"v5_ml_twcs_{idx:06d}",
                    "text": txt,
                    "category": cat,
                    "priority": prio,
                    "language": lang,
                    "script_type": _detect_script_type(txt),
                    "safety_risk_tier": risk,
                    "requires_human": esc,
                    "multi_intent": False,
                    "provenance": "real_public_support_tweets_indic",
                    "source_id": f"mo-customer-support-tweets-945k:{idx}",
                    "organization_id": "twcs_india_telecom_ecom",
                    "timestamp_utc": "2017-11-15T00:00:00Z",
                    "group_id": f"twcs_indic_{cat}_{idx}",
                    "rubric_version": RUBRIC_VERSION,
                    "annotation_status": "deterministic_mapped_source_rubric_v5",
                    "reviewer_metadata": {"natural_distribution": True},
                })
            continue

        mapped = map_tweet_text(raw_txt)
        if not mapped:
            continue
        cat, prio, risk, esc, org_id = mapped
        if len(nat_by_cat[cat]) >= max_per_category and org_id not in UNSEEN_TWEET_ORGS:
            continue
        if len(nat_by_cat[cat]) >= max_per_category + 40:
            continue
        txt = _clean_text(raw_txt)
        if len(txt) < 22:
            continue
        nat_by_cat[cat].append({
            "id": f"v5_nat_twcs_{idx:06d}",
            "text": txt,
            "category": cat,
            "priority": prio,
            "language": "english",
            "script_type": "latin",
            "safety_risk_tier": risk,
            "requires_human": esc,
            "multi_intent": False,
            "provenance": "real_public_support_tweets",
            "source_id": f"mo-customer-support-tweets-945k:{idx}",
            "organization_id": org_id,
            "timestamp_utc": "2017-11-15T00:00:00Z",
            "group_id": f"{org_id}_{cat}_{idx % 17}",
            "rubric_version": RUBRIC_VERSION,
            "annotation_status": "deterministic_mapped_source_rubric_v5",
            "reviewer_metadata": {"natural_distribution": True},
        })
        if len(indic_real) >= 160 and len(nat_by_cat) == 14 and all(len(v) >= max_per_category for v in nat_by_cat.values()):
            break

    flat_tweets = [r for bucket in nat_by_cat.values() for r in bucket]
    return flat_tweets, indic_real


def _extract_flipkart_and_indicsentiment(rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from huggingface_hub import hf_hub_download
    from src.models.loader import resolve_hf_revision

    fp_path = hf_hub_download(
        "ml-hub/flipkart-reviews",
        "review_flipkart.csv",
        repo_type="dataset",
        revision=resolve_hf_revision("ml-hub/flipkart-reviews", repo_type="dataset"),
        local_files_only=True,
    )
    fk_natural: List[Dict[str, Any]] = []
    fk_hinglish: List[Dict[str, Any]] = []

    with open(fp_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    rng.shuffle(rows)

    for idx, row in enumerate(rows):
        rev = str(row.get("Review") or "").strip()
        summ = str(row.get("Summary") or "").strip()
        txt = f"{rev}. {summ}".strip(". ") if rev.lower() not in ("nan", "") else summ
        txt = _clean_text(txt)
        if len(txt) < 30 or len(txt) > 320 or _PROFANITY_RE.search(txt):
            continue
        rate = str(row.get("Rate") or "").strip()
        prod = str(row.get("product_name") or "flipkart_product").strip()[:36]
        prod_hash = hashlib.sha1(prod.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        tl = txt.lower()

        if len(_HINGLISH_STRICT_RE.findall(txt)) >= 2 and len(fk_hinglish) < 40:
            cat = "product_complaint" if rate in ("1", "2", "1.0", "2.0", "3", "3.0") else "general_query"
            fk_hinglish.append({
                "id": f"v5_ml_fk_hg_{idx:05d}",
                "text": txt,
                "category": cat,
                "priority": "medium" if cat == "product_complaint" else "low",
                "language": "hinglish",
                "script_type": "romanized_hinglish",
                "safety_risk_tier": "none",
                "requires_human": False,
                "multi_intent": False,
                "provenance": "real_public_flipkart_hinglish",
                "source_id": f"ml-hub/flipkart-reviews:{idx}",
                "organization_id": f"flipkart_{prod_hash}",
                "timestamp_utc": "2021-01-01T00:00:00Z",
                "group_id": f"fk_{prod_hash}",
                "rubric_version": RUBRIC_VERSION,
                "annotation_status": "deterministic_mapped_source_rubric_v5",
                "reviewer_metadata": {"rating": rate, "natural_distribution": True},
            })
            continue

        if rate in ("1", "2", "1.0", "2.0") and len(fk_natural) < 260:
            if _FK_PRODUCT_RE.search(tl):
                cat = "product_complaint"
            elif _FK_DELIVERY_RE.search(tl):
                cat = "delivery_issue"
            elif _FK_REFUND_RE.search(tl):
                cat = "refund_request"
            else:
                continue
            fk_natural.append({
                "id": f"v5_nat_fk_{idx:05d}",
                "text": txt,
                "category": cat,
                "priority": "high" if rate in ("1", "1.0") else "medium",
                "language": "english",
                "script_type": "latin",
                "safety_risk_tier": "none",
                "requires_human": False,
                "multi_intent": False,
                "provenance": "real_public_flipkart_complaints",
                "source_id": f"ml-hub/flipkart-reviews:{idx}",
                "organization_id": f"flipkart_{prod_hash}",
                "timestamp_utc": "2021-01-01T00:00:00Z",
                "group_id": f"fk_{prod_hash}",
                "rubric_version": RUBRIC_VERSION,
                "annotation_status": "deterministic_mapped_source_rubric_v5",
                "reviewer_metadata": {"rating": rate, "natural_distribution": True},
            })

    # Real Devanagari consumer complaints from ai4bharat/IndicSentiment
    hi_p = hf_hub_download(
        "ai4bharat/IndicSentiment",
        "data/test/hi.json",
        repo_type="dataset",
        revision=resolve_hf_revision("ai4bharat/IndicSentiment", repo_type="dataset"),
        local_files_only=True,
    )
    indic_dev: List[Dict[str, Any]] = []
    with open(hi_p, encoding="utf-8") as f:
        hi_rows = [json.loads(ln) for ln in f if ln.strip()]
    rng.shuffle(hi_rows)
    for idx, r in enumerate(hi_rows):
        if r.get("LABEL") != "Negative":
            continue
        hi_txt = _clean_text(str(r.get("INDIC REVIEW") or ""))
        if len(hi_txt) < 25 or len(hi_txt) > 300:
            continue
        # Only include clearly actionable consumer/product complaint descriptions
        en_ref = str(r.get("ENGLISH REVIEW") or "").lower()
        if _INDICSENT_EN_RE.search(en_ref):
            indic_dev.append({
                "id": f"v5_ml_indicsent_{idx:04d}",
                "text": hi_txt,
                "category": "product_complaint",
                "priority": "medium",
                "language": "hindi",
                "script_type": "devanagari",
                "safety_risk_tier": "none",
                "requires_human": False,
                "multi_intent": False,
                "provenance": "real_public_ai4bharat_indicsentiment_hi",
                "source_id": f"ai4bharat/IndicSentiment:hi:{idx}",
                "organization_id": "indicsentiment_ecom",
                "timestamp_utc": "2022-12-01T00:00:00Z",
                "group_id": f"indicsent_{idx}",
                "rubric_version": RUBRIC_VERSION,
                "annotation_status": "deterministic_mapped_source_rubric_v5",
                "reviewer_metadata": {"generic_category": r.get("GENERIC CATEGORIES"), "natural_distribution": True},
            })
        if len(indic_dev) >= 180:
            break

    return fk_natural, fk_hinglish + indic_dev


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audit_zero_overlap(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Verify exact, normalized, org, and near-dup zero-leakage across all splits."""
    exact_collisions = 0
    norm_collisions = 0
    near_dups = 0
    seen_norm_to_split: Dict[str, str] = {}
    train_cal_val_norms: List[Tuple[str, str]] = []
    train_orgs: Set[str] = set()
    unseen_org_overlap = 0

    for name, rows in splits.items():
        for r in rows:
            txt = r["text"]
            n = normalize_text_for_dedup(txt)
            if txt in seen_norm_to_split and seen_norm_to_split[txt] != name:
                exact_collisions += 1
            if n in seen_norm_to_split and seen_norm_to_split[n] != name:
                norm_collisions += 1
            seen_norm_to_split[n] = name
            if name in ("natural_train", "natural_val", "natural_cal", "ml_train", "ml_val", "ml_cal"):
                train_cal_val_norms.append((name, n))
                if name.startswith("natural_"):
                    train_orgs.add(r["organization_id"])
            if name == "natural_test_unseen_org" and r["organization_id"] in train_orgs:
                unseen_org_overlap += 1

    # Length-bucketed near-dup check between ALL train/val/cal rows vs ALL test/challenge rows
    train_buckets: Dict[int, List[str]] = defaultdict(list)
    for _, n in train_cal_val_norms:
        train_buckets[len(n) // 25].append(n)

    for test_name in ("natural_test", "natural_test_unseen_org", "natural_test_future_time", "ml_test", "challenge"):
        for r in splits.get(test_name, []):
            n = normalize_text_for_dedup(r["text"])
            b = len(n) // 25
            cands = train_buckets.get(b - 1, []) + train_buckets.get(b, []) + train_buckets.get(b + 1, [])
            sm = SequenceMatcher()
            sm.set_seq2(n)
            for tr_n in cands:
                if abs(len(tr_n) - len(n)) <= max(20, int(len(n) * 0.25)):
                    sm.set_seq1(tr_n)
                    if sm.quick_ratio() >= 0.85 and sm.ratio() >= 0.85:
                        near_dups += 1
                        break

    future_dates = [r["timestamp_utc"][:10] for r in splits.get("natural_test_future_time", [])]
    min_future_date = min(future_dates) if future_dates else None

    return {
        "exact_cross_split_collisions": exact_collisions,
        "normalized_cross_split_collisions": norm_collisions,
        "cross_split_near_dups_ge_085": near_dups,
        "unseen_org_overlap_count": unseen_org_overlap,
        "future_time_min_date": min_future_date,
        "future_time_cutoff": FUTURE_DATE_CUTOFF,
        "leakage_free": (
            exact_collisions == 0
            and norm_collisions == 0
            and near_dups == 0
            and unseen_org_overlap == 0
            and (min_future_date is None or min_future_date >= FUTURE_DATE_CUTOFF)
        ),
    }


def _purge_cross_split_near_dups(splits: Dict[str, List[Dict[str, Any]]]) -> int:
    """Drop any test/challenge items >= 0.85 similar to train/val/cal rows across ALL length buckets."""
    train_buckets: Dict[int, List[str]] = defaultdict(list)
    for k in ("natural_train", "natural_val", "natural_cal", "ml_train", "ml_val", "ml_cal"):
        for r in splits.get(k, []):
            n = normalize_text_for_dedup(r["text"])
            train_buckets[len(n) // 25].append(n)

    removed = 0
    for k in ("natural_test", "natural_test_unseen_org", "natural_test_future_time", "ml_test", "challenge"):
        kept: List[Dict[str, Any]] = []
        for r in splits.get(k, []):
            n = normalize_text_for_dedup(r["text"])
            b = len(n) // 25
            cands = train_buckets.get(b - 1, []) + train_buckets.get(b, []) + train_buckets.get(b + 1, [])
            sm = SequenceMatcher()
            sm.set_seq2(n)
            hit = False
            for tr_n in cands:
                if abs(len(tr_n) - len(n)) <= max(20, int(len(n) * 0.25)):
                    sm.set_seq1(tr_n)
                    if sm.quick_ratio() >= 0.85 and sm.ratio() >= 0.85:
                        hit = True
                        break
            if hit:
                removed += 1
            else:
                kept.append(r)
        splits[k] = kept
    return removed


def _assign_group_stratified(
    rows: List[Dict[str, Any]],
    ratios: Tuple[Tuple[str, float], ...],
    rng: random.Random,
) -> Dict[str, List[Dict[str, Any]]]:
    """Multi-label group-aware stratified assignment keeping every `group_id` within one split.

    For future V5.1+ rebuilds, sorts rarest `(category, language, priority)` strata first
    and scores each split by both total-size deficit and stratum-specific deficit so
    calibration/validation splits are never starved on tail classes or underrepresented scripts.
    Committed `data/v5/` JSONL files remain immutable unless explicitly rebuilt.
    """
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)

    total = max(1, len(rows))
    ratio_map = dict(ratios)
    targets = {name: ratio * total for name, ratio in ratios}

    cat_totals: Counter[str] = Counter(r["category"] for r in rows)
    lang_totals: Counter[str] = Counter(r.get("language", "english") for r in rows)
    prio_totals: Counter[str] = Counter(r.get("priority", "medium") for r in rows)

    grp_items = list(groups.items())
    rng.shuffle(grp_items)
    # Place groups carrying rarest categories first so val/cal/test receive tail class coverage
    def _group_rarity(kv: Tuple[str, List[Dict[str, Any]]]) -> Tuple[int, int]:
        members = kv[1]
        min_cat = min(cat_totals[m["category"]] for m in members)
        return (min_cat, -len(members))

    grp_items.sort(key=_group_rarity)

    buckets: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in ratios}
    bucket_cats: Dict[str, Counter[str]] = {name: Counter() for name, _ in ratios}
    bucket_langs: Dict[str, Counter[str]] = {name: Counter() for name, _ in ratios}
    bucket_prios: Dict[str, Counter[str]] = {name: Counter() for name, _ in ratios}

    for _, members in grp_items:
        best_split = max(
            ratio_map,
            key=lambda s: (
                # Remaining relative total size capacity
                (targets[s] - len(buckets[s])) / max(1.0, targets[s])
                # Plus category/language/priority stratum under-allocation bonus
                + sum(
                    2.5 * ((cat_totals[m["category"]] * ratio_map[s] - bucket_cats[s][m["category"]]) / max(1.0, cat_totals[m["category"]] * ratio_map[s]))
                    + 1.0 * ((lang_totals[m.get("language", "english")] * ratio_map[s] - bucket_langs[s][m.get("language", "english")]) / max(1.0, lang_totals[m.get("language", "english")] * ratio_map[s]))
                    + 0.75 * ((prio_totals[m.get("priority", "medium")] * ratio_map[s] - bucket_prios[s][m.get("priority", "medium")]) / max(1.0, prio_totals[m.get("priority", "medium")] * ratio_map[s]))
                    for m in members
                ) / max(1, len(members))
            ),
        )
        buckets[best_split].extend(members)
        for m in members:
            bucket_cats[best_split][m["category"]] += 1
            bucket_langs[best_split][m.get("language", "english")] += 1
            bucket_prios[best_split][m.get("priority", "medium")] += 1
    return buckets


def build_dataset_v5(out_root: Path = ROOT / "data/v5", seed: int = 42) -> Dict[str, Any]:
    """Build all Dataset V5 splits, run global leakage audit, and write manifest."""
    rng = random.Random(seed)
    print("[V5] Loading historical guards...", flush=True)
    hist_norms, hist_skels = _load_historical_guards()
    guard = DedupGuard(hist_norms, near_dup_threshold=0.85)
    guard.seen_skels.update(hist_skels)

    print("[V5] Extracting Banking77...", flush=True)
    b77_all = _extract_banking77_records(rng)
    print(f"[V5]   Banking77={len(b77_all)} Extracting CFPB...", flush=True)
    cfpb_all = _extract_cfpb_records(rng)
    print(f"[V5]   CFPB={len(cfpb_all)} Extracting Tweets...", flush=True)
    tw_nat_all, tw_indic_all = _extract_tweet_records(rng)
    print(f"[V5]   Tweets={len(tw_nat_all)} IndicTweets={len(tw_indic_all)} Extracting Flipkart/IndicSentiment...", flush=True)
    fk_nat_all, fk_ind_all = _extract_flipkart_and_indicsentiment(rng)
    print(f"[V5]   Flipkart={len(fk_nat_all)} IndicSent+FK_HG={len(fk_ind_all)} Running DedupGuard...", flush=True)

    # Filter natural pool through DedupGuard
    unseen_org_pool: List[Dict[str, Any]] = []
    future_time_pool: List[Dict[str, Any]] = []
    natural_main_pool: List[Dict[str, Any]] = []

    raw_nat_candidates = cfpb_all + tw_nat_all + fk_nat_all + b77_all
    rng.shuffle(raw_nat_candidates)

    for r in raw_nat_candidates:
        if not guard.accept(r["text"]):
            continue
        ts = r["timestamp_utc"][:10]
        org = r["organization_id"]
        is_unseen_org = (org in UNSEEN_CFPB_COMPANIES) or (org in UNSEEN_TWEET_ORGS)
        is_future = r["provenance"] == "real_public_cfpb_complaints" and ts >= FUTURE_DATE_CUTOFF
        if is_unseen_org and not is_future and len(unseen_org_pool) < 270:
            unseen_org_pool.append(r)
        elif is_future and not is_unseen_org and len(future_time_pool) < 270:
            future_time_pool.append(r)
        elif not is_unseen_org and not is_future and len(natural_main_pool) < 2900:
            natural_main_pool.append(r)

    nat_buckets = _assign_group_stratified(
        natural_main_pool,
        (("natural_train", 0.56), ("natural_val", 0.10), ("natural_cal", 0.08), ("natural_test", 0.26)),
        rng,
    )

    ml_candidates = list(get_curated_multilingual_entries()) + tw_indic_all + fk_ind_all
    en_extras: List[Dict[str, Any]] = []
    for r in b77_all + tw_nat_all:
        if len(en_extras) >= 180:
            break
        if guard.accept(r["text"]):
            cp = dict(r)
            cp["id"] = f"v5_ml_en_{len(en_extras) + 1:04d}"
            cp["group_id"] = f"ml_en_{cp['group_id']}"
            en_extras.append(cp)

    ml_clean: List[Dict[str, Any]] = []
    for r in ml_candidates:
        if guard.accept(r["text"]):
            ml_clean.append(r)
    ml_clean.extend(en_extras)

    ml_buckets = _assign_group_stratified(
        ml_clean,
        (("ml_train", 0.48), ("ml_val", 0.11), ("ml_cal", 0.08), ("ml_test", 0.33)),
        rng,
    )

    challenge_clean: List[Dict[str, Any]] = []
    for r in get_enriched_challenge_v5_entries():
        if guard.accept(r["text"]):
            challenge_clean.append(r)

    splits: Dict[str, List[Dict[str, Any]]] = {
        "natural_train": nat_buckets["natural_train"],
        "natural_val": nat_buckets["natural_val"],
        "natural_cal": nat_buckets["natural_cal"],
        "natural_test": nat_buckets["natural_test"],
        "natural_test_unseen_org": unseen_org_pool,
        "natural_test_future_time": future_time_pool,
        "ml_train": ml_buckets["ml_train"],
        "ml_val": ml_buckets["ml_val"],
        "ml_cal": ml_buckets["ml_cal"],
        "ml_test": ml_buckets["ml_test"],
        "challenge": challenge_clean,
    }

    print("[V5] Purging & verifying zero cross-split near-duplicates...", flush=True)
    purged_count = _purge_cross_split_near_dups(splits)
    print(f"[V5] Purged {purged_count} cross-split near-dup edge cases. Auditing...", flush=True)
    leakage_audit = _audit_zero_overlap(splits)
    leakage_audit["purged_near_dups_during_split"] = purged_count
    print("[V5] Writing JSONL splits and manifest...", flush=True)

    # Write all files
    out_paths = {
        "natural_train": out_root / "natural/train.jsonl",
        "natural_val": out_root / "natural/val.jsonl",
        "natural_cal": out_root / "natural/cal.jsonl",
        "natural_test": out_root / "natural/test.jsonl",
        "natural_test_unseen_org": out_root / "natural/test_unseen_org.jsonl",
        "natural_test_future_time": out_root / "natural/test_future_time.jsonl",
        "ml_train": out_root / "multilingual/train.jsonl",
        "ml_val": out_root / "multilingual/val.jsonl",
        "ml_cal": out_root / "multilingual/cal.jsonl",
        "ml_test": out_root / "multilingual/test.jsonl",
        "challenge": out_root / "challenge/enriched_safety_challenge_v5.jsonl",
    }

    split_summaries: Dict[str, Any] = {}
    for k, rows in splits.items():
        p = out_paths[k]
        _write_jsonl(p, rows)
        split_summaries[k] = {
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "count": len(rows),
            "sha256": _file_sha256(p),
            "unique_groups": len({r["group_id"] for r in rows}),
            "unique_organizations": len({r["organization_id"] for r in rows}),
            "provenances": dict(Counter(r["provenance"] for r in rows)),
            "categories": dict(Counter(r["category"] for r in rows)),
            "priorities": dict(Counter(r["priority"] for r in rows)),
            "languages": dict(Counter(r["language"] for r in rows)),
            "script_types": dict(Counter(r["script_type"] for r in rows)),
            "safety_risk_tiers": dict(Counter(r["safety_risk_tier"] for r in rows)),
        }

    manifest = {
        "schema_version": "dataset_v5.0.0",
        "rubric_version": RUBRIC_VERSION,
        "seed": seed,
        "populations": {
            "natural_total": sum(len(splits[k]) for k in splits if k.startswith("natural_")),
            "multilingual_total": sum(len(splits[k]) for k in splits if k.startswith("ml_")),
            "challenge_total": len(splits["challenge"]),
            "grand_total_unique": sum(len(v) for v in splits.values()),
        },
        "leakage_audit": leakage_audit,
        "splits": split_summaries,
    }
    manifest_path = out_root / "dataset_v5_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Dataset V5 (Natural, Multilingual, and Challenge suites)")
    ap.add_argument("--out-root", type=Path, default=ROOT / "data/v5")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    res = build_dataset_v5(out_root=args.out_root, seed=args.seed)
    print(json.dumps({"populations": res["populations"], "leakage_audit": res["leakage_audit"]}, indent=2))


if __name__ == "__main__":
    main()
