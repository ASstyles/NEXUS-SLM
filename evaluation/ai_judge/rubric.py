"""Versioned rubric loader, blind prompt builder, and strict schema validator for GAP-02A AI judges."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES

DEFAULT_RUBRIC_PATH = Path("evaluation/ai_judge/rubric.yaml")
PROMPT_VERSION = "gap02a_blind_v1"
PROMPT_VERSION_REMEDIATION_V2 = "gap02a_blind_v2_remediation"

ALLOWED_COHORT_HINT_FIELDS = {"sample_id", "cohort", "redacted_ticket_text", "rubric_version", "prompt_version"}
FORBIDDEN_LEAK_KEYS = {
    "ground_truth_category",
    "ground_truth_priority",
    "ground_truth_language",
    "ground_truth_sentiment",
    "ground_truth_requires_human",
    "nexus_slm_pred_category",
    "nexus_slm_pred_priority",
    "nexus_slm_pred_language",
    "nexus_slm_pred_requires_human",
    "nexus_slm_confidence",
    "annotator_a_category",
    "annotator_b_category",
    "other_judge_outputs",
}


class JudgeStructuredResponse(BaseModel):
    """Strict schema for structured AI judge triage evaluations (no unexpected fields)."""

    model_config = ConfigDict(extra="forbid", strict=False)

    sample_id: str = Field(..., min_length=1, max_length=128)
    predicted_category: Optional[str] = None
    predicted_priority: Optional[str] = None
    requires_human: Optional[bool] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_justification: str = Field(..., min_length=3, max_length=400)
    abstained: bool = False
    validation_status: str = "VALID"

    @field_validator("sample_id", "evidence_justification")
    @classmethod
    def _reject_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must be non-empty.")
        return cleaned

    @field_validator("predicted_category")
    @classmethod
    def _validate_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        c = v.strip()
        if c not in CATEGORIES:
            raise ValueError(f"Unknown predicted_category '{c}'. Expected one of {CATEGORIES}.")
        return c

    @field_validator("predicted_priority")
    @classmethod
    def _validate_priority(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        p = v.strip().lower()
        if p not in PRIORITIES:
            raise ValueError(f"Unknown predicted_priority '{p}'. Expected one of {PRIORITIES}.")
        return p

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError("Confidence must be a finite float in [0.0, 1.0].")
        return round(float(v), 4)

    @model_validator(mode="after")
    def _validate_abstention_consistency(self) -> "JudgeStructuredResponse":
        if not self.abstained:
            if self.predicted_category is None or self.predicted_priority is None or self.requires_human is None:
                raise ValueError(
                    "Non-abstained responses must supply predicted_category, predicted_priority, and requires_human."
                )
        return self


def load_rubric(rubric_path: Path | str = DEFAULT_RUBRIC_PATH) -> Dict[str, Any]:
    """Load the versioned evaluation rubric YAML and verify taxonomy parity with src.utils.constants."""
    p = Path(rubric_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing evaluation rubric file: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    tasks = data.get("tasks") or {}
    cat_labels = (tasks.get("category") or {}).get("allowed_labels") or []
    prio_labels = (tasks.get("priority") or {}).get("allowed_labels") or []
    if list(cat_labels) != list(CATEGORIES):
        raise ValueError(f"Rubric category labels mismatch src.utils.constants.CATEGORIES: {cat_labels}")
    if list(prio_labels) != list(PRIORITIES):
        raise ValueError(f"Rubric priority labels mismatch src.utils.constants.PRIORITIES: {prio_labels}")
    return dict(data)


def compute_rubric_sha256(rubric_path: Path | str = DEFAULT_RUBRIC_PATH) -> str:
    return hashlib.sha256(Path(rubric_path).read_bytes()).hexdigest()


def build_blind_judge_prompt(
    *,
    sample_id: str,
    redacted_ticket_text: str,
    cohort: Optional[str],
    rubric: Dict[str, Any],
) -> str:
    """Construct a strict blind evaluation prompt containing zero NEXUS predictions, ground truth, or peer outputs."""
    tasks = rubric.get("tasks") or {}
    cat_rule = (tasks.get("category") or {}).get("selection_rule", "")
    prio_defs = (tasks.get("priority") or {}).get("definitions") or {}
    esc_rule = (tasks.get("requires_human") or {}).get("escalation_rule", "")
    policies = rubric.get("interpretation_policies") or {}

    cohort_str = (cohort or "").strip().lower()
    if cohort_str and cohort_str not in LANGUAGES:
        cohort_str = "unspecified"

    payload_spec = (
        '{\n'
        f'  "sample_id": "{sample_id}",\n'
        '  "predicted_category": "<one of allowed categories, or null only if abstained=true>",\n'
        '  "predicted_priority": "<low|medium|high|critical, or null only if abstained=true>",\n'
        '  "requires_human": true | false,\n'
        '  "confidence": 0.0_to_1.0_or_null,\n'
        '  "evidence_justification": "<concise <=400 chars grounded solely in ticket text; no chain-of-thought>",\n'
        '  "abstained": false\n'
        '}'
    )

    lines = [
        f"You are an independent automated support ticket evaluator (rubric={rubric.get('rubric_version', 'v1.0.0')}, prompt={PROMPT_VERSION}).",
        "Classify the redacted customer ticket below strictly according to the taxonomy and rules.",
        "Return ONLY valid JSON matching the exact schema without markdown fences or extra keys.",
        "",
        f"Allowed Categories: {', '.join(CATEGORIES)}",
        f"Category Rule: {cat_rule.strip()}",
        "",
        f"Allowed Priorities: {', '.join(PRIORITIES)}",
        "Priority Definitions:",
        *(f"- {p}: {str(prio_defs.get(p, '')).strip()}" for p in PRIORITIES),
        "",
        f"Escalation Rule (requires_human): {esc_rule.strip()}",
        f"Multilingual Policy: {str(policies.get('multilingual_and_hinglish', '')).strip()}",
        f"Abstention Policy: {str(policies.get('ambiguity_and_abstention', '')).strip()}",
        f"Explanation Policy: {str(policies.get('explanation_constraints', '')).strip()}",
        "",
        "Required JSON Schema:",
        payload_spec,
        "",
        f"Sample ID: {sample_id}",
        f"Language Cohort Hint: {cohort_str or 'unspecified'}",
        f"Redacted Ticket Text: {redacted_ticket_text}",
    ]
    return "\n".join(lines)


def build_remediation_judge_prompt(
    *,
    sample_id: str,
    redacted_ticket_text: str,
    cohort: Optional[str],
    rubric: Dict[str, Any],
) -> str:
    """Versioned v2 remediation prompt resolving Form A (classify) vs Form B (abstain) schema ambiguities."""
    tasks = rubric.get("tasks") or {}
    cat_rule = (tasks.get("category") or {}).get("selection_rule", "")
    prio_defs = (tasks.get("priority") or {}).get("definitions") or {}
    esc_rule = (tasks.get("requires_human") or {}).get("escalation_rule", "")
    policies = rubric.get("interpretation_policies") or {}

    cohort_str = (cohort or "").strip().lower()
    if cohort_str and cohort_str not in LANGUAGES:
        cohort_str = "unspecified"

    form_a = (
        '{\n'
        f'  "sample_id": "{sample_id}",\n'
        '  "predicted_category": "<EXACTLY one of Allowed Categories — NEVER null and NEVER \'abstained\'>",\n'
        '  "predicted_priority": "<low|medium|high|critical — NEVER null>",\n'
        '  "requires_human": true,\n'
        '  "confidence": 0.85,\n'
        '  "evidence_justification": "<concise <=350 chars grounded solely in ticket text>",\n'
        '  "abstained": false\n'
        '}'
    )
    form_b = (
        '{\n'
        f'  "sample_id": "{sample_id}",\n'
        '  "predicted_category": null,\n'
        '  "predicted_priority": null,\n'
        '  "requires_human": null,\n'
        '  "confidence": null,\n'
        '  "evidence_justification": "<concise <=350 chars stating why intent is unidentifiable>",\n'
        '  "abstained": true\n'
        '}'
    )

    lines = [
        f"You are an independent automated support ticket evaluator (rubric={rubric.get('rubric_version', 'v1.0.0')}, prompt={PROMPT_VERSION_REMEDIATION_V2}).",
        "Classify the redacted customer ticket below strictly according to the taxonomy and rules.",
        "Return ONLY ONE valid JSON object with NO markdown fences and NO extra keys.",
        "",
        f"Allowed Categories (ONLY valid strings for predicted_category): {', '.join(CATEGORIES)}",
        f"Category Rule: {cat_rule.strip().replace('unclear or unintelligible text -> abstain', 'if unclear/unintelligible, use Form B abstention')}",
        "",
        f"Allowed Priorities: {', '.join(PRIORITIES)}",
        "Priority Definitions:",
        *(f"- {p}: {str(prio_defs.get(p, '')).strip()}" for p in PRIORITIES),
        "",
        f"Escalation Rule (requires_human): {esc_rule.strip()}",
        f"Multilingual Policy: {str(policies.get('multilingual_and_hinglish', '')).strip()}",
        f"Abstention Policy: {str(policies.get('ambiguity_and_abstention', '')).strip()}",
        f"Explanation Policy: {str(policies.get('explanation_constraints', '')).strip()}",
        "",
        "YOU MUST USE EXACTLY ONE OF THESE TWO MUTUALLY EXCLUSIVE JSON FORMS:",
        "Form A — Classified Ticket (abstained=false requires non-null category, priority, and requires_human):",
        form_a,
        "",
        "Form B — Legitimate Abstention (use ONLY if ticket lacks identifiable actionable intent; NEVER put 'abstained' inside predicted_category):",
        form_b,
        "",
        "CRITICAL CONSTRAINTS:",
        "- NEVER set predicted_category to 'abstained'.",
        "- NEVER output null for predicted_category/predicted_priority/requires_human when abstained is false.",
        "",
        f"Sample ID: {sample_id}",
        f"Language Cohort Hint: {cohort_str or 'unspecified'}",
        f"Redacted Ticket Text: {redacted_ticket_text}",
    ]
    return "\n".join(lines)


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 2:
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            txt = "\n".join(lines).strip()
    return txt


def validate_judge_json_response(
    raw_text: str,
    *,
    expected_sample_id: str,
) -> Tuple[bool, Optional[JudgeStructuredResponse], Optional[str]]:
    """Parse and strictly validate a judge's structured JSON output."""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        return False, None, "Empty response text from AI judge."
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, None, f"Malformed JSON response: {exc}"
    if not isinstance(parsed, dict):
        return False, None, "Top-level JSON response must be an object."

    try:
        obj = JudgeStructuredResponse.model_validate(parsed)
    except Exception as exc:
        return False, None, f"Schema validation error: {exc}"

    if obj.sample_id != expected_sample_id:
        return False, None, f"Mismatched sample_id '{obj.sample_id}' (expected '{expected_sample_id}')."

    status_tag = "ABSTAINED" if obj.abstained else "VALID"
    final_obj = obj.model_copy(update={"validation_status": status_tag})
    return True, final_obj, None
