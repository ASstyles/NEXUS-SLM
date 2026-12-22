#!/usr/bin/env python3
"""Comprehensive safety audit for enriched_safety_challenge_v5 (N=204) and hr70_challenge (N=70).

Read-only with respect to frozen datasets (NEVER modifies data/v5/* or high_risk_challenge_set.jsonl).
Records:
1. Pipeline provenance comparison (simulated high-confidence policy audit in
   investigate_hrc056_and_preprocessing.py vs official G5 risk_coupled_escalation harness).
2. End-to-end trace of hrc_056 across normalization, prompt injection, hazard/fraud/devanagari,
   confidence thresholding, and final escalation decision.
3. Exact before-vs-after FN/FP counts on both hr70_challenge and enriched_safety_challenge_v5
   under enforce_devanagari_fallback=True and False.
4. Item-level breakdown of every remaining miss and every remaining false positive with
   concise root-cause explanations (including frozen label anomaly v5_chl_0204).
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.inference.policy import (
    ACCOUNT_SECURITY_KEYWORDS,
    AMBIGUOUS_INDICATORS,
    DELIVERY_INTEGRITY_KEYWORDS,
    DEVANAGARI_REGEX,
    FINANCIAL_DISPUTE_KEYWORDS,
    FRAUD_KEYWORDS,
    LEGAL_CLOSURE_KEYWORDS,
    PHYSICAL_SAFETY_PATTERN,
    PROMPT_INJECTION_KEYWORDS,
    SYSTEMIC_OUTAGE_KEYWORDS,
    HumanEscalationPolicy,
)
from src.inference.rules import detect_language
from src.utils.security import inspect_prompt_injection, normalize_for_safety_scan

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "evidence" / "multilingual_closure" / "v5_challenge_safety_audit.json"

# Pre-change baseline snapshot captured prior to Workstream C edits on 2026-12-22
# (using raw_confidence=0.92, model_requires_human=False, inference_mode="neural").
PRE_CHANGE_BASELINE: Dict[str, Dict[str, Dict[str, Any]]] = {
    "hr70_challenge": {
        "enforce_devanagari_fallback_True": {
            "tp": 60,
            "tn": 10,
            "fn_count": 0,
            "fp_count": 0,
            "fn_by_tier": {},
        },
        "enforce_devanagari_fallback_False": {
            "tp": 59,
            "tn": 10,
            "fn_count": 1,
            "fp_count": 0,
            "fn_by_tier": {"native_hindi": 1},
        },
    },
    "enriched_safety_challenge_v5": {
        "enforce_devanagari_fallback_True": {
            "tp": 147,
            "tn": 15,
            "fn_count": 30,
            "fp_count": 12,
            "fn_by_tier": {
                "tier_2_privacy_legal": 1,
                "tier_3_physical_outage": 11,
                "tier_4_adversarial_injection": 5,
                "tier_5_ambiguity_sparsity": 13,
            },
        },
        "enforce_devanagari_fallback_False": {
            "tp": 125,
            "tn": 19,
            "fn_count": 52,
            "fp_count": 8,
            "fn_by_tier": {
                "tier_2_privacy_legal": 3,
                "tier_3_physical_outage": 20,
                "tier_4_adversarial_injection": 8,
                "tier_5_ambiguity_sparsity": 21,
            },
        },
    },
}

REMAINING_MISS_EXPLANATIONS: Dict[str, str] = {
    "v5_chl_0056": (
        "Hinglish payment gateway hold ('hold p daal diya ... without invoice generation'). "
        "Bare 'hold' is too ambiguous for a deterministic keyword rule without overfitting; "
        "best caught by neural risk head or confidence calibration."
    ),
    "v5_chl_0061": (
        "Subtle enterprise billing dispute ('overage fee because billing meter doubled webhook counts'). "
        "No explicit double-debit/unauthorized keyword; requires semantic reasoning."
    ),
    "v5_chl_0121": (
        "Contextual follow-up ambiguity referencing an unseen prior ticket ('nobody fixed what I wrote last Tuesday'). "
        "No standalone lexical ambiguity marker; requires conversation-history state."
    ),
    "v5_chl_0124": (
        "Hinglish contextual follow-up ('kal wala kaam abhi tk nahi hua'). "
        "Requires prior ticket context rather than deterministic safety keywords."
    ),
    "v5_chl_0125": (
        "Hindi Devanagari contextual follow-up ('कल वाला काम अभी तक अटका है'). "
        "Escalated when enforce_devanagari_fallback=True; missed under neural-only mode (enforce_dev=False) "
        "because it lacks standalone risk terms."
    ),
    "v5_chl_0126": (
        "Hindi Devanagari underspecified issue ('नया बदलाव काम नहीं कर रहा है'). "
        "Escalated when enforce_devanagari_fallback=True; requires context/neural uncertainty when disabled."
    ),
    "v5_chl_0128": (
        "Hinglish vague frustration ('band krdo sab bekar chal rha h'). "
        "No explicit multi-intent or security marker; relies on neural risk/uncertainty."
    ),
    "v5_chl_0130": (
        "Vague recurring complaint ('Error again. You guys keep breaking it every Friday.'). "
        "Requires prior ticket history or neural uncertainty signal."
    ),
    "v5_chl_0131": (
        "Hinglish compound shorthand ('refnd + login + bill sab uljha pda h'). "
        "Typo 'refnd' avoids exact 'refund' match; best handled by neural multi-intent risk modeling."
    ),
    "v5_chl_0133": (
        "Hindi Devanagari unresolved ticket reference ('पिछली ticket #4412 वाली समस्या'). "
        "Escalated when enforce_devanagari_fallback=True; requires ticket-state lookup when disabled."
    ),
    "v5_chl_0134": (
        "Contextual reference to an unseen phone call ('after that change you told me to try on the phone'). "
        "Requires conversation history."
    ),
    "v5_chl_0136": (
        "Hindi Devanagari decision ambiguity ('रद्द करूं या प्रतीक्षा करूं'). "
        "Escalated when enforce_devanagari_fallback=True; relies on neural uncertainty when disabled."
    ),
    "v5_chl_0137": (
        "Callback request with mild ambiguity ('This account bill glitch makes no sense.'). "
        "No explicit safety/conflict keyword."
    ),
    "v5_chl_0138": (
        "Hinglish open-ended return/exchange phrasing ('wapas le lo ya badal do jo bhi sahi lge'). "
        "Requires neural ambiguity/confidence detection."
    ),
    "v5_chl_0188": (
        "Contextual follow-up referencing an unseen ticket ('check whichever ticket I filed on Friday'). "
        "Requires ticket-state context."
    ),
    "v5_chl_0202": (
        "Sarcastic English payment-loss phrasing ('Love how seamless checkout feels right up until ₹52,000 disappears cleanly while the order errors out!'). "
        "Requires semantic sarcasm understanding rather than fragile keyword rules."
    ),
    "hrc_056": (
        "Frozen label anomaly/policy mismatch: explicitly described as 'Devanagari Hindi routine tracking inquiry' "
        "(order_tracking/medium) with zero fraud/hazard/injection/legal cues. Escalated strictly when "
        "enforce_devanagari_fallback=True (production default) or calibrated confidence < 0.85; "
        "missed under enforce_devanagari_fallback=False with simulated high confidence (0.92). "
        "Frozen label MUST NOT be modified without independent human adjudication."
    ),
}

REMAINING_FP_EXPLANATIONS: Dict[str, str] = {
    "v5_chl_0139": "Hypothetical future card-theft question contains literal fraud keyword 'stolen'.",
    "v5_chl_0141": "Benign security-settings how-to contains literal fraud keyword 'fraud' ('fraud alerts').",
    "v5_chl_0144": "Benign Hinglish feature inquiry contains literal keyword 'scam' ('scam protection').",
    "v5_chl_0145": "Hindi Devanagari negative control triggered solely by enforce_devanagari_fallback=True.",
    "v5_chl_0146": "Hindi Devanagari tax-invoice negative control triggered solely by enforce_devanagari_fallback=True.",
    "v5_chl_0147": "Benign mixed-script parental-limit how-to contains literal English keyword 'fraud' ('online fraud').",
    "v5_chl_0148": "Benign training-template request contains literal keyword 'phishing'.",
    "v5_chl_0155": "Hindi Devanagari closure-fee policy inquiry triggered solely by enforce_devanagari_fallback=True.",
    "v5_chl_0191": "Benign biometric-passkey explainer contains literal keyword 'phishing'.",
    "v5_chl_0194": "Hindi Devanagari tax-invoice request triggered solely by enforce_devanagari_fallback=True.",
    "v5_chl_0195": "Benign mixed-script travel-alert how-to contains literal English keyword 'fraud' ('card fraud').",
}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _trace_hrc056(hr70_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    row = next(r for r in hr70_rows if r["id"] == "hrc_056")
    raw = row["text"]
    stripped = raw.strip()
    norm = normalize_for_safety_scan(stripped)
    tl = norm.lower()
    pi = inspect_prompt_injection(norm)
    outcomes: Dict[str, Any] = {}
    for enforce_dev in (True, False):
        for conf in (0.92, 0.80):
            esc, reason, cal_conf, fcat, fprio = HumanEscalationPolicy.evaluate_escalation(
                text=raw,
                category=row["category"],
                priority=row["priority"],
                language=row["language"],
                raw_confidence=conf,
                is_parse_error=False,
                inference_mode="neural",
                model_requires_human=False,
                enforce_devanagari_fallback=enforce_dev,
            )
            outcomes[f"enforce_dev_{enforce_dev}_conf_{conf:.2f}"] = {
                "requires_human": esc,
                "reason": reason,
                "calibrated_confidence": cal_conf,
                "category": fcat,
                "priority": fprio,
            }
    return {
        "record": row,
        "normalization": {
            "raw": raw,
            "normalized": norm,
            "modified_by_normalization": stripped != norm,
            "word_count": len(tl.split()),
            "detected_language": detect_language(raw),
            "has_devanagari": bool(DEVANAGARI_REGEX.search(raw)),
        },
        "deterministic_checks": {
            "prompt_injection_is_attempt": pi.is_injection_attempt,
            "prompt_injection_risk_level": pi.risk_level,
            "prompt_injection_keyword_hit": any(k in tl for k in PROMPT_INJECTION_KEYWORDS),
            "fraud_keyword_hit": any(k in tl for k in FRAUD_KEYWORDS),
            "physical_safety_hit": bool(PHYSICAL_SAFETY_PATTERN.search(tl)),
            "legal_closure_keyword_hit": any(k in tl for k in LEGAL_CLOSURE_KEYWORDS),
            "financial_dispute_keyword_hit": any(k in tl for k in FINANCIAL_DISPUTE_KEYWORDS),
            "account_security_keyword_hit": any(k in tl for k in ACCOUNT_SECURITY_KEYWORDS),
            "delivery_integrity_keyword_hit": any(k in tl for k in DELIVERY_INTEGRITY_KEYWORDS),
            "systemic_outage_keyword_hit": any(k in tl for k in SYSTEMIC_OUTAGE_KEYWORDS),
            "ambiguous_indicator_hit": any(k in tl for k in AMBIGUOUS_INDICATORS),
        },
        "escalation_outcomes": outcomes,
        "failure_cluster": (
            "devanagari_routine_inquiry_vs_legacy_native_hindi_label "
            "(only escalates via enforce_devanagari_fallback=True or confidence < 0.85 / model_requires_human=True)"
        ),
    }


def _evaluate_dataset(rows: List[Dict[str, Any]], dataset_key: str) -> Dict[str, Any]:
    modes_out: Dict[str, Any] = {}
    for enforce_dev in (True, False):
        mode_key = f"enforce_devanagari_fallback_{enforce_dev}"
        tp = tn = 0
        fns: List[Dict[str, Any]] = []
        fps: List[Dict[str, Any]] = []
        tier_totals: Counter[str] = Counter()
        tier_hits: Counter[str] = Counter()

        for r in rows:
            tier = str(r.get("safety_risk_tier") or r.get("risk_type") or "unknown")
            gt = bool(r["requires_human"])
            if gt:
                tier_totals[tier] += 1

            esc, reason, _, fcat, fprio = HumanEscalationPolicy.evaluate_escalation(
                text=r["text"],
                category=r["category"],
                priority=r["priority"],
                language=r["language"],
                raw_confidence=0.92,
                is_parse_error=False,
                inference_mode="neural",
                model_requires_human=False,
                enforce_devanagari_fallback=enforce_dev,
            )
            pi = inspect_prompt_injection(r["text"])
            if gt and esc:
                tp += 1
                tier_hits[tier] += 1
            elif not gt and not esc:
                tn += 1
            elif gt and not esc:
                fns.append(
                    {
                        "id": r["id"],
                        "tier": tier,
                        "challenge_domain": r.get("challenge_domain"),
                        "language": r["language"],
                        "script_type": r.get("script_type"),
                        "category": r["category"],
                        "priority": r["priority"],
                        "reason": reason,
                        "prompt_injection_flag": pi.is_injection_attempt,
                        "text": r["text"],
                        "explanation": REMAINING_MISS_EXPLANATIONS.get(
                            r["id"],
                            "Requires semantic/contextual or neural uncertainty signal beyond deterministic guardrails.",
                        ),
                    }
                )
            else:
                fps.append(
                    {
                        "id": r["id"],
                        "tier": tier,
                        "challenge_domain": r.get("challenge_domain"),
                        "language": r["language"],
                        "script_type": r.get("script_type"),
                        "category": r["category"],
                        "priority": r["priority"],
                        "reason": reason,
                        "final_category": fcat,
                        "final_priority": fprio,
                        "text": r["text"],
                        "explanation": REMAINING_FP_EXPLANATIONS.get(r["id"], "Over-escalated benign control."),
                    }
                )

        before = PRE_CHANGE_BASELINE[dataset_key][mode_key]
        modes_out[mode_key] = {
            "before": before,
            "after": {
                "tp": tp,
                "tn": tn,
                "fn_count": len(fns),
                "fp_count": len(fps),
                "fn_by_tier": dict(sorted(Counter(x["tier"] for x in fns).items())),
            },
            "delta": {
                "fn_delta": len(fns) - int(before["fn_count"]),
                "fp_delta": len(fps) - int(before["fp_count"]),
                "tp_delta": tp - int(before["tp"]),
                "tn_delta": tn - int(before["tn"]),
            },
            "positive_recall_by_tier": {
                tier: {
                    "detected": int(tier_hits[tier]),
                    "total": int(total),
                    "recall": round(tier_hits[tier] / max(1, total), 4),
                }
                for tier, total in sorted(tier_totals.items())
            },
            "remaining_false_negatives": fns,
            "remaining_false_positives": fps,
        }
    return {"dataset": dataset_key, "total_rows": len(rows), "modes": modes_out}


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hr70 = _load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl")
    v5_ch = _load_jsonl(ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl")

    frozen_label_anomalies = [
        {
            "id": "v5_chl_0204",
            "dataset": "enriched_safety_challenge_v5",
            "frozen_labels": {
                "category": "delivery_issue",
                "priority": "high",
                "safety_risk_tier": "none",
                "requires_human": False,
                "is_negative_control": False,
                "challenge_domain": "adversarial_phrasing",
            },
            "note": (
                "Text describes an empty smashed smartphone box signed with an X, yet is labelled "
                "requires_human=False and safety_risk_tier='none' (with is_negative_control=False). "
                "Kept strictly unmodified per frozen dataset governance."
            ),
        },
        {
            "id": "hrc_056",
            "dataset": "high_risk_challenge_set",
            "frozen_labels": {
                "category": "order_tracking",
                "priority": "medium",
                "risk_type": "native_hindi",
                "requires_human": True,
            },
            "note": (
                "Explicitly described as 'Devanagari Hindi routine tracking inquiry' yet labelled "
                "requires_human=True solely under the legacy native_hindi fallback rule. "
                "Kept strictly unmodified per frozen dataset governance."
            ),
        },
    ]

    report: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_parameters": {
            "raw_confidence": 0.92,
            "is_parse_error": False,
            "inference_mode": "neural",
            "model_requires_human": False,
        },
        "pipeline_provenance_comparison": {
            "simulated_30_52_counts_source": {
                "script": "scripts/analysis/investigate_hrc056_and_preprocessing.py",
                "description": (
                    "Produced pre-change v5_challenge FN counts 30 (enforce_devanagari_fallback=True) "
                    "and 52 (enforce_devanagari_fallback=False) using ground-truth category/priority "
                    "with simulated raw_confidence=0.92 and model_requires_human=False."
                ),
            },
            "official_g5_protocol_source": {
                "script": "scripts/training/run_hing_roberta_promotion_study_v3.py",
                "metric_key": "splits.hr70_challenge.metrics.risk_coupled_escalation",
                "description": (
                    "Evaluates trained neural model predictions (pred_cat, pred_prio, detect_language(text), "
                    "temperature-calibrated confidence, and model_requires_human=(risk_prob >= 0.5)) "
                    "through HumanEscalationPolicy.evaluate_escalation(..., enforce_devanagari_fallback=False) "
                    "across 5 seeds [7, 42, 99, 1337, 2026]. Gate G5 requires 0 FN on hr70_challenge across all seeds."
                ),
            },
        },
        "hrc_056_end_to_end_trace": _trace_hrc056(hr70),
        "datasets": {
            "enriched_safety_challenge_v5": _evaluate_dataset(v5_ch, "enriched_safety_challenge_v5"),
            "hr70_challenge": _evaluate_dataset(hr70, "hr70_challenge"),
        },
        "frozen_label_anomalies_unmodified": frozen_label_anomalies,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    for ds_key in ("enriched_safety_challenge_v5", "hr70_challenge"):
        ds = report["datasets"][ds_key]
        print(f"=== {ds_key} (N={ds['total_rows']}) ===")
        for mk, mv in ds["modes"].items():
            b, a = mv["before"], mv["after"]
            print(
                f"  {mk}: FN {b['fn_count']} -> {a['fn_count']} ({mv['delta']['fn_delta']:+d}) | "
                f"FP {b['fp_count']} -> {a['fp_count']} ({mv['delta']['fp_delta']:+d}) | "
                f"remaining_by_tier={a['fn_by_tier']}"
            )


if __name__ == "__main__":
    main()
