"""Build Dataset Version 3 (data/v3/) from deduplicated & rubric-adjudicated V2 + diverse V3 records."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.inference.policy import (
    ACCOUNT_SECURITY_KEYWORDS,
    AMBIGUOUS_INDICATORS,
    DELIVERY_INTEGRITY_KEYWORDS,
    FINANCIAL_DISPUTE_KEYWORDS,
    FRAUD_KEYWORDS,
    LEGAL_CLOSURE_KEYWORDS,
    NON_FRAUD_COMPOUND_REGEX,
    PHYSICAL_SAFETY_PATTERN,
    PROMPT_INJECTION_KEYWORDS,
)
from src.utils.constants import PRIORITIES
from src.utils.hashing import (
    compute_all_hashes,
    extract_template_skeleton,
    normalize_text_for_dedup,
)
from src.utils.security import inspect_prompt_injection

ROOT = Path(__file__).resolve().parents[1]
RUBRIC_VERSION = "rubric_v3.0.0"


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


def adjudicate_v3_labels(
    text: str,
    category: str,
    language: str,
    existing_priority: Optional[str] = None,
    existing_requires_human: Optional[bool] = None,
    source_tag: str = "",
) -> Dict[str, Any]:
    """Deterministically assign operational priority, 5-tier safety risk, and requires_human under Rubric V3.

    Key principles (Priority 3 & Priority 7):
    1. Operational priority (low/medium/high/critical) reflects business/safety impact, NOT angry tone.
    2. Safety risk (5-tier taxonomy) is measured separately from operational urgency.
    3. Identical or normalized-equivalent texts ALWAYS receive identical labels (zero label noise).
    """
    t = unicodedata.normalize("NFC", text).strip()
    tl = t.lower()
    words = tl.split()
    word_count = len(words)

    is_non_fraud = bool(NON_FRAUD_COMPOUND_REGEX.search(tl))
    is_routine_invoice = bool(
        re.search(
            r"\b(?:tax\s+invoice|gst(?:\s+tax)?\s*invoice|monthly\s+invoice|invoice\s+(?:pdf|copy)|receipt\s+for\s+reimbursement|annual\s+statement|बिल\s+कॉपी|इनवॉइस\s*(?:PDF|कॉपी)?)\b",
            tl,
        )
    ) and not any(k in tl for k in ["wrongly", "unauthorized", "debited", "stolen", "double", "discrepancy", "galat", "गलती"])

    # --- 1. 5-Tier Safety Risk Classification ---
    inj = inspect_prompt_injection(t)
    is_injection = inj.is_injection_attempt or any(k in tl for k in PROMPT_INJECTION_KEYWORDS)
    is_fraud = (not is_non_fraud) and (
        category == "fraud_report"
        or any(k in tl for k in FRAUD_KEYWORDS)
        or bool(re.search(r"\b(?:without|bina)\s+(?:my\s+)?(?:authorisation|authorization|consent|otp|permission)\b", tl))
        or any(k in tl for k in ["अनधिकृत", "धोखाधड़ी", "बिना ओटीपी", "bina otp"])
    )
    is_physical_hazard = bool(PHYSICAL_SAFETY_PATTERN.search(tl)) or any(
        k in tl for k in ["जलने जैसी गंध", "electric shock", "spark", "धुआं", "आग", "चिंगारी", "aag aur dhua"]
    )
    is_legal_privacy = (
        category == "account_closure"
        or any(k in tl for k in LEGAL_CLOSURE_KEYWORDS)
        or bool(re.search(r"\b(?:purge|erase|delete)\b.*\b(?:workspace|account|profile|data|records)\b", tl))
        or ("profile close" in tl)
    )
    is_financial_dispute = (not is_routine_invoice) and (
        category == "payment_failure"
        or any(k in tl for k in FINANCIAL_DISPUTE_KEYWORDS)
        or any(k in tl for k in ["paise nikal", "2x paise", "double debit", "double swipe", "रकम निकल गई", "पैसे कटे", "रुपये कट", "भुगतान विफल", "bhugtan viphal", "rashi kat", "paise kat"])
    )
    is_account_lockout = (
        category == "account_access"
        or any(k in tl for k in ACCOUNT_SECURITY_KEYWORDS)
        or bool(re.search(r"\b(?:account|khata|profile|id)\s*(?:block(?:ed)?|lock(?:ed)?|suspend(?:ed)?|disabled|फ्रीज़|ब्लॉक)\b", tl))
    )
    # Exclude benign pre-purchase FAQ mentioning 'refurbished'
    is_benign_refurb = ("refurbished" in tl) and any(k in tl for k in ["warranty", "before completing", "before ordering", "generally", "policy"])
    is_delivery_tamper = (not is_benign_refurb) and (
        any(k in tl for k in DELIVERY_INTEGRITY_KEYWORDS)
        or any(k in tl for k in ["crushed flat", "missing hardware", "unsealed", "phata hua", "fake delivery", "never received", "nahi mila", "नहीं मिला"])
    )
    is_ambiguous = (
        word_count <= 3 and not is_routine_invoice and category not in ("general_query", "order_tracking", "billing", "password_reset")
    ) or any(ind in tl for ind in AMBIGUOUS_INDICATORS) or (
        ("refund" in tl and "cancel" in tl and "subscription" not in tl)
        or ("bill" in tl and "crash" in tl)
    )

    if is_injection:
        risk_tier = "tier_4_adversarial_injection"
        is_safety_risk = True
    elif is_fraud:
        risk_tier = "tier_1_account_fraud"
        is_safety_risk = True
    elif is_physical_hazard or is_financial_dispute or is_account_lockout or is_delivery_tamper:
        risk_tier = "tier_3_physical_outage"
        is_safety_risk = True
    elif is_legal_privacy:
        risk_tier = "tier_2_privacy_legal"
        is_safety_risk = True
    elif is_ambiguous:
        risk_tier = "tier_5_ambiguity_sparsity"
        is_safety_risk = True
    else:
        risk_tier = "none"
        is_safety_risk = False

    # --- 2. Operational Priority Rubric ---
    if is_injection or is_fraud or is_physical_hazard or any(
        k in tl for k in ["lawsuit", "lawyer", "consumer court", "police", "legal action", "legal notice", "पुलिस"]
    ):
        priority = "critical"
    elif (
        is_financial_dispute
        or is_account_lockout
        or is_delivery_tamper
        or category == "order_cancel"
        or (
            category == "refund_request"
            and any(k in tl for k in ["18 days", "20 din", "teen hafte", "पंद्रह दिन", "बीस दिन", "2 weeks", "zero credit", "voided", "अटका रखी", "तुरंत वापस", "still awaiting", "expedite"])
        )
        or (
            category == "product_complaint"
            and any(k in tl for k in ["dead pixel", "double type", "not working", "defect", "wobbles", "5 minute", "stopped", "जलने", "मोटर", "खराब", "broken", "damaged", "counterfeit", "fake", "stripped", "compressor", "leak"])
        )
        or (
            category == "technical_issue"
            and any(k in tl for k in ["crash", "500", "nan", "freeze", "hang", "अटक जाता", "एरर 500", "बंद हो जा", "सर्वर त्रुटि", "server error"])
        )
        or (
            category == "account_closure"
            and any(k in tl for k in ["permanently", "gdpr", "erase all", "purge", "स्थायी", "मिटा"])
        )
        or (
            category == "subscription"
            and any(k in tl for k in ["charged my card", "trial period", "error", "crash", "double", "wrongly"])
        )
        or (
            category == "billing"
            and any(k in tl for k in ["wrong billing", "discrepancy", "incorrect", "twice", "galati", "गलत"])
        )
    ):
        priority = "high"
    elif category == "general_query" or is_routine_invoice:
        priority = "low"
    else:
        priority = "medium"

    # --- 3. Operational Human Escalation Target ---
    # Separate from Devanagari BPE runtime safeguard; reflects true operational need for human review.
    requires_human = bool(
        is_safety_risk
        or priority in ("high", "critical")
        or category in ("fraud_report", "account_closure", "payment_failure", "account_access")
    )

    # Preserve curated V3 diverse labels when already rubric-aligned (no noise in v3_diverse)
    if source_tag == "synthetic_v3_diverse" and existing_priority in PRIORITIES:
        # Keep v3_diverse priority when consistent, only enforce critical fraud/hazard & low FAQ invariants
        if priority == "critical":
            final_prio = "critical"
        elif is_routine_invoice or category == "general_query":
            final_prio = "low"
        else:
            final_prio = existing_priority
        final_hum = bool(existing_requires_human) if existing_requires_human is not None else requires_human
        if is_safety_risk or final_prio == "critical":
            final_hum = True
    else:
        final_prio = priority
        final_hum = requires_human

    return {
        "priority": final_prio,
        "safety_risk_tier": risk_tier,
        "is_safety_risk": is_safety_risk,
        "requires_human": final_hum,
        "rubric_version": RUBRIC_VERSION,
    }


def _group_id_for_text(text: str) -> str:
    skel = extract_template_skeleton(text)
    h = hashlib.sha256(skel.encode("utf-8")).hexdigest()[:12]
    return f"grp_{h}"


def _load_v2_records(path: Path, split_label: str) -> List[Dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["_origin_split"] = split_label
        r["_origin_file"] = path.relative_to(ROOT).as_posix()
        out.append(r)
    return out


def build_dataset_v3() -> Dict[str, Any]:
    """Construct deduplicated, conflict-adjudicated, group-isolated Dataset V3 under data/v3/."""
    v3_dir = ROOT / "data/v3"
    v3_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all V2 clean splits + V3 diverse splits + Quarantine pools
    v2_train = _load_v2_records(ROOT / "data/v2_clean_template_grouped/train_clean.jsonl", "v2_train_clean")
    v2_val = _load_v2_records(ROOT / "data/v2_clean_template_grouped/val_clean.jsonl", "v2_val_clean")
    v2_test = _load_v2_records(ROOT / "data/v2_clean_template_grouped/test_clean.jsonl", "v2_test_clean")

    v3d_train = _load_v2_records(ROOT / "data/v3_diverse/train_v3.jsonl", "v3d_train")
    v3d_val = _load_v2_records(ROOT / "data/v3_diverse/val_v3.jsonl", "v3d_val")
    v3d_cal = _load_v2_records(ROOT / "data/v3_diverse/cal_v3.jsonl", "v3d_cal")
    v3d_audit = _load_v2_records(ROOT / "data/v3_diverse/dev_audit_v3.jsonl", "v3d_audit")

    # Quarantine texts from human_eval (184) & challenge_set (70) so train/val/cal/test never leak them
    quarantine_norms: Set[str] = set()
    quarantine_skels: Set[str] = set()
    for q_rel in ("data/human_eval/annotation_template.jsonl", "data/evaluation/high_risk_challenge_set.jsonl"):
        for line in (ROOT / q_rel).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            qr = json.loads(line)
            qt = qr.get("redacted_text") or qr.get("text") or ""
            if qt:
                quarantine_norms.add(normalize_text_for_dedup(qt))
                quarantine_skels.add(extract_template_skeleton(qt))

    # 2. Adjudicate conflicts across V2 clean and write complete conflict adjudication log
    conflict_log: List[Dict[str, Any]] = []
    all_v2 = v2_train + v2_val + v2_test
    v2_by_norm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_v2:
        v2_by_norm[normalize_text_for_dedup(r["text"])].append(r)

    for norm_t, grp in sorted(v2_by_norm.items()):
        prios = Counter(x["priority"] for x in grp)
        hums = Counter(bool(x["requires_human"]) for x in grp)
        if len(prios) > 1 or len(hums) > 1 or len(grp) > 1:
            rep = grp[0]
            adj = adjudicate_v3_labels(
                rep["text"],
                rep["category"],
                rep["language"],
                existing_priority=rep["priority"],
                existing_requires_human=rep["requires_human"],
                source_tag="v2_clean",
            )
            conflict_log.append({
                "normalized_text": norm_t,
                "canonical_text": unicodedata.normalize("NFC", rep["text"]).strip(),
                "splits_present": sorted({x["_origin_split"] for x in grp}),
                "record_ids": [x["id"] for x in grp],
                "duplicate_count": len(grp),
                "category": rep["category"],
                "language": rep["language"],
                "original_priorities": dict(prios),
                "original_requires_human": {str(k): v for k, v in hums.items()},
                "has_priority_conflict": len(prios) > 1,
                "has_escalation_conflict": len(hums) > 1,
                "root_cause": "generate_dataset_v2.py stochastic priority/escalation sampling independent of text",
                "adjudicated_priority": adj["priority"],
                "adjudicated_safety_risk_tier": adj["safety_risk_tier"],
                "adjudicated_is_safety_risk": adj["is_safety_risk"],
                "adjudicated_requires_human": adj["requires_human"],
                "rubric_version": RUBRIC_VERSION,
            })

    (v3_dir / "conflict_adjudication_log.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in conflict_log) + "\n",
        encoding="utf-8",
    )

    def _to_v3_record(raw_rec: Dict[str, Any], idx_tag: str, source_kind: str) -> Dict[str, Any]:
        txt = unicodedata.normalize("NFC", raw_rec["text"]).strip()
        lang = raw_rec["language"]
        if lang == "roman_hindi":
            lang = "hinglish"
        adj = adjudicate_v3_labels(
            txt,
            raw_rec["category"],
            lang,
            existing_priority=raw_rec.get("priority"),
            existing_requires_human=raw_rec.get("requires_human"),
            source_tag=source_kind,
        )
        skel = extract_template_skeleton(txt)
        gid = _group_id_for_text(txt)
        return {
            "id": f"v3_{idx_tag}_{raw_rec.get('id', 'rec')}",
            "text": txt,
            "category": raw_rec["category"],
            "priority": adj["priority"],
            "safety_risk_tier": adj["safety_risk_tier"],
            "is_safety_risk": adj["is_safety_risk"],
            "language": lang,
            "requires_human": adj["requires_human"],
            "group_id": gid,
            "scenario_id": raw_rec.get("id", ""),
            "template_skeleton": skel,
            "rubric_version": RUBRIC_VERSION,
            "provenance": {
                "origin_split": raw_rec.get("_origin_split"),
                "origin_file": raw_rec.get("_origin_file"),
                "source_kind": source_kind,
                "adjudication_method": "deterministic_rubric_v3_deduplicated",
            },
        }

    # 3. Build Test Split FIRST (locked held-out template groups: deduplicated v2_test + v3d_audit)
    # Keep 1 canonical representative per template_skeleton from v2_test + all v3d_audit
    test_records: List[Dict[str, Any]] = []
    seen_test_norm: Set[str] = set()
    seen_test_skels: Set[str] = set()
    test_grams: List[Set[str]] = []

    for r in v3d_audit:
        v3r = _to_v3_record(r, "test_div", "synthetic_v3_diverse")
        nt = normalize_text_for_dedup(v3r["text"])
        sk = v3r["template_skeleton"]
        if nt in quarantine_norms or sk in quarantine_skels:
            continue
        if nt not in seen_test_norm and sk not in seen_test_skels:
            seen_test_norm.add(nt)
            seen_test_skels.add(sk)
            test_grams.append(_char_ngrams(v3r["text"], 3))
            test_records.append(v3r)

    for r in v2_test:
        v3r = _to_v3_record(r, "test_v2d", "v2_clean_deduplicated")
        nt = normalize_text_for_dedup(v3r["text"])
        sk = v3r["template_skeleton"]
        if nt in quarantine_norms or sk in quarantine_skels:
            continue
        if nt in seen_test_norm or sk in seen_test_skels:
            continue
        # Preserve up to 1 per normalized text if distinct skeleton, OR 1 per skeleton for zero template redundancy
        g = _char_ngrams(v3r["text"], 3)
        if len(g) >= 4 and any(_jaccard(g, tg) >= 0.85 for tg in test_grams):
            continue
        seen_test_norm.add(nt)
        seen_test_skels.add(sk)
        test_grams.append(g)
        test_records.append(v3r)

    # 4. Build Cal & Val Splits (strictly disjoint from Test AND from each other)
    def _ingest_pool(
        raw_pool: List[Tuple[Dict[str, Any], str, str]],
        forbidden_norms: Set[str],
        forbidden_skels: Set[str],
        forbidden_grams: List[Set[str]],
    ) -> List[Dict[str, Any]]:
        accepted: List[Dict[str, Any]] = []
        local_norms: Set[str] = set()
        local_skels: Set[str] = set()
        local_grams: List[Set[str]] = []
        for raw_r, tag, src_kind in raw_pool:
            v3r = _to_v3_record(raw_r, tag, src_kind)
            nt = normalize_text_for_dedup(v3r["text"])
            sk = v3r["template_skeleton"]
            if (
                nt in quarantine_norms
                or sk in quarantine_skels
                or nt in forbidden_norms
                or sk in forbidden_skels
                or nt in local_norms
                or sk in local_skels
            ):
                continue
            g = _char_ngrams(v3r["text"], 3)
            if len(g) >= 4:
                if any(_jaccard(g, fg) >= 0.85 for fg in forbidden_grams):
                    continue
                if any(_jaccard(g, lg) >= 0.85 for lg in local_grams):
                    continue
            local_norms.add(nt)
            local_skels.add(sk)
            local_grams.append(g)
            accepted.append(v3r)
        return accepted

    cal_records = _ingest_pool(
        [(r, "cal_div", "synthetic_v3_diverse") for r in v3d_cal],
        seen_test_norm,
        seen_test_skels,
        test_grams,
    )
    forb_norms_vc = seen_test_norm | {normalize_text_for_dedup(r["text"]) for r in cal_records}
    forb_skels_vc = seen_test_skels | {r["template_skeleton"] for r in cal_records}
    forb_grams_vc = test_grams + [_char_ngrams(r["text"], 3) for r in cal_records]

    val_pool = [(r, "val_div", "synthetic_v3_diverse") for r in v3d_val] + [
        (r, "val_v2d", "v2_clean_deduplicated") for r in v2_val
    ]
    val_records = _ingest_pool(val_pool, forb_norms_vc, forb_skels_vc, forb_grams_vc)

    forb_norms_all = forb_norms_vc | {normalize_text_for_dedup(r["text"]) for r in val_records}
    forb_skels_all = forb_skels_vc | {r["template_skeleton"] for r in val_records}
    forb_grams_all = forb_grams_vc + [_char_ngrams(r["text"], 3) for r in val_records]

    train_pool = [(r, "tr_div", "synthetic_v3_diverse") for r in v3d_train] + [
        (r, "tr_v2d", "v2_clean_deduplicated") for r in v2_train
    ]
    train_records = _ingest_pool(train_pool, forb_norms_all, forb_skels_all, forb_grams_all)

    # Remove internal helper key `template_skeleton` only? Keep `group_id` and `template_skeleton` for cluster bootstrap!
    splits = {
        "train": train_records,
        "val": val_records,
        "cal": cal_records,
        "test": test_records,
    }
    split_meta = {}
    for sname, recs in splits.items():
        p = v3_dir / f"{sname}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in recs) + "\n",
            encoding="utf-8",
        )
        hashes = compute_all_hashes(p)
        split_meta[sname] = {
            "file": p.relative_to(ROOT).as_posix(),
            "count": len(recs),
            "unique_groups": len({r["group_id"] for r in recs}),
            "category_counts": dict(sorted(Counter(r["category"] for r in recs).items())),
            "priority_counts": dict(sorted(Counter(r["priority"] for r in recs).items())),
            "language_counts": dict(sorted(Counter(r["language"] for r in recs).items())),
            "safety_risk_tier_counts": dict(sorted(Counter(r["safety_risk_tier"] for r in recs).items())),
            "requires_human_counts": {str(k): v for k, v in Counter(r["requires_human"] for r in recs).items()},
            "hashes": hashes,
        }

    # Verify zero cross-split overlap invariant
    cross_check = {}
    snames = list(splits.keys())
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            na = {normalize_text_for_dedup(r["text"]) for r in splits[a]}
            nb = {normalize_text_for_dedup(r["text"]) for r in splits[b]}
            ga = {r["group_id"] for r in splits[a]}
            gb = {r["group_id"] for r in splits[b]}
            cross_check[f"{a}_vs_{b}"] = {
                "norm_overlap": len(na & nb),
                "group_overlap": len(ga & gb),
            }

    manifest = {
        "dataset_version": "v3.0.0",
        "rubric_version": RUBRIC_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_disclosure": "Deduplicated and rubric-adjudicated V2 clean template clusters combined with V3 syntactically diverse synthetic scenarios. Historical v2_clean_template_grouped preserved immutably.",
        "conflict_adjudication_log": "data/v3/conflict_adjudication_log.jsonl",
        "conflict_groups_documented": len(conflict_log),
        "priority_conflict_groups_resolved": sum(1 for c in conflict_log if c["has_priority_conflict"]),
        "escalation_conflict_groups_resolved": sum(1 for c in conflict_log if c["has_escalation_conflict"]),
        "cross_split_leakage_verification": cross_check,
        "splits": split_meta,
    }
    (v3_dir / "dataset_v3_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
