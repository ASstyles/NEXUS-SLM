"""Configurable multi-provider and local Kaggle HF AI judge adapters with fail-closed auth and PII redaction."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from evaluation.ai_judge.rubric import (
    DEFAULT_RUBRIC_PATH,
    FORBIDDEN_LEAK_KEYS,
    PROMPT_VERSION,
    PROMPT_VERSION_REMEDIATION_V2,
    JudgeStructuredResponse,
    build_blind_judge_prompt,
    build_remediation_judge_prompt,
    compute_rubric_sha256,
    validate_judge_json_response,
)
from src.pilot.privacy_redactor import PrivacyRedactor

EXTERNAL_PROCESSING_ENV_VAR = "NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED"
KAGGLE_HF_PROVIDERS = {"kaggle_hf", "local_hf", "huggingface_local"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_external_processing_approved() -> bool:
    """Fail-closed authorization gate controlling any outbound/external ticket processing."""
    return os.getenv(EXTERNAL_PROCESSING_ENV_VAR, "false").strip().lower() == "true"


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration metadata for an independent AI evaluator."""

    judge_id: str
    provider: str
    model_family: str
    model_id: str
    api_key_env: str = ""
    temperature: float = 0.0
    max_tokens: int = 256
    input_cost_per_1m_usd: Optional[float] = None
    output_cost_per_1m_usd: Optional[float] = None
    base_url: Optional[str] = None
    prompt_version: str = PROMPT_VERSION
    revision: str = "main"
    tokenizer_revision: Optional[str] = None
    quantization: str = "4bit_nf4"
    torch_dtype: str = "auto"
    trust_remote_code: bool = False
    device_map: str = "auto"
    license_name: Optional[str] = None
    gated: bool = False
    max_input_tokens: int = 2048
    use_cache: Optional[bool] = None


@dataclass
class JudgeExecutionResult:
    """Auditable single evaluation record for one (sample_id, judge_id) request."""

    sample_id: str
    cohort: str
    judge_id: str
    provider: str
    model_family: str
    model_id: str
    model_version_reported: Optional[str]
    prompt_version: str
    rubric_sha256: str
    timestamp_utc: str
    temperature: float
    request_id: str
    validation_status: str
    attempts: int
    retry_count: int
    predicted_category: Optional[str] = None
    predicted_priority: Optional[str] = None
    requires_human: Optional[bool] = None
    confidence: Optional[float] = None
    evidence_justification: Optional[str] = None
    abstained: bool = False
    error_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "cohort": self.cohort,
            "judge_id": self.judge_id,
            "provider": self.provider,
            "model_family": self.model_family,
            "model_id": self.model_id,
            "model_version_reported": self.model_version_reported,
            "prompt_version": self.prompt_version,
            "rubric_sha256": self.rubric_sha256,
            "timestamp_utc": self.timestamp_utc,
            "temperature": self.temperature,
            "request_id": self.request_id,
            "validation_status": self.validation_status,
            "attempts": self.attempts,
            "retry_count": self.retry_count,
            "predicted_category": self.predicted_category,
            "predicted_priority": self.predicted_priority,
            "requires_human": self.requires_human,
            "confidence": self.confidence,
            "evidence_justification": self.evidence_justification,
            "abstained": self.abstained,
            "error_reason": self.error_reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }


def load_judge_configs(
    config_path: Path | str = Path("evaluation/ai_judge/judge_config.example.yaml"),
) -> Tuple[List[JudgeConfig], Dict[str, Any]]:
    """Load judge definitions and execution/cost controls from YAML config."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing judge config file: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    judges: List[JudgeConfig] = []
    for entry in raw.get("judges") or []:
        judges.append(
            JudgeConfig(
                judge_id=str(entry["judge_id"]),
                provider=str(entry["provider"]).strip().lower(),
                model_family=str(entry.get("model_family") or entry["provider"]).strip().lower(),
                model_id=str(entry["model_id"]),
                api_key_env=str(entry.get("api_key_env") or ""),
                temperature=float(entry.get("temperature", 0.0)),
                max_tokens=int(entry.get("max_tokens", 256)),
                input_cost_per_1m_usd=(
                    float(entry["input_cost_per_1m_usd"]) if entry.get("input_cost_per_1m_usd") is not None else None
                ),
                output_cost_per_1m_usd=(
                    float(entry["output_cost_per_1m_usd"]) if entry.get("output_cost_per_1m_usd") is not None else None
                ),
                base_url=entry.get("base_url"),
                prompt_version=str(raw.get("prompt_version") or PROMPT_VERSION),
                revision=str(entry.get("revision") or "main"),
                tokenizer_revision=(
                    str(entry["tokenizer_revision"]) if entry.get("tokenizer_revision") is not None else None
                ),
                quantization=str(entry.get("quantization") or "4bit_nf4"),
                torch_dtype=str(entry.get("torch_dtype") or "auto"),
                trust_remote_code=bool(entry.get("trust_remote_code", False)),
                device_map=str(entry.get("device_map") or "auto"),
                license_name=(str(entry["license_name"]) if entry.get("license_name") is not None else None),
                gated=bool(entry.get("gated", False)),
                max_input_tokens=int(entry.get("max_input_tokens", 2048)),
                use_cache=(bool(entry["use_cache"]) if entry.get("use_cache") is not None else None),
            )
        )
    controls = dict(raw.get("execution_controls") or {})
    return judges, controls


def check_judge_independence(judges: Sequence[JudgeConfig]) -> Dict[str, Any]:
    """Audit whether configured evaluators come from distinct model families and providers."""
    families = [j.model_family for j in judges]
    providers = [j.provider for j in judges]
    distinct_families = len(set(families))
    distinct_providers = len(set(providers))
    shared_family = distinct_families < len(families)
    shared_provider = distinct_providers < len(providers)
    if shared_family:
        warning = (
            "Shared model family detected; evaluator errors are correlated and not statistically independent."
        )
    elif shared_provider:
        warning = (
            "Distinct model families configured on a shared inference runtime/provider; "
            "correlated systematic LLM bias and shared runtime constraints can still persist."
        )
    else:
        warning = "Distinct model families and providers configured; correlated systematic LLM bias can still persist."
    return {
        "judge_count": len(judges),
        "distinct_model_families": distinct_families,
        "distinct_providers": distinct_providers,
        "has_shared_model_family": shared_family,
        "has_shared_provider": shared_provider,
        "independence_warning": warning,
    }


def build_blind_outbound_payload(
    *,
    sample_id: str,
    raw_ticket_text: str,
    cohort: Optional[str],
    rubric: Dict[str, Any],
    source_row: Optional[Dict[str, Any]] = None,
    prompt_version: str = PROMPT_VERSION,
) -> Dict[str, Any]:
    """Scrub ticket via PrivacyRedactor and construct strictly blinded outbound judge prompt."""
    clean_text, redaction_counts = PrivacyRedactor.redact_sensitive_data(raw_ticket_text or "")
    if prompt_version == PROMPT_VERSION_REMEDIATION_V2:
        prompt = build_remediation_judge_prompt(
            sample_id=sample_id,
            redacted_ticket_text=clean_text,
            cohort=cohort,
            rubric=rubric,
        )
    else:
        prompt = build_blind_judge_prompt(
            sample_id=sample_id,
            redacted_ticket_text=clean_text,
            cohort=cohort,
            rubric=rubric,
        )

    payload: Dict[str, Any] = {
        "sample_id": sample_id,
        "cohort": (cohort or "").strip().lower(),
        "redacted_ticket_text": clean_text,
        "rubric_version": str(rubric.get("rubric_version", "v1.0.0")),
        "prompt_version": prompt_version,
        "prompt": prompt,
        "redaction_counts": {k: int(v) for k, v in redaction_counts.items() if v > 0},
    }
    for key in payload:
        if key in FORBIDDEN_LEAK_KEYS:
            raise ValueError(f"Forbidden key '{key}' detected in outbound blind payload.")
    if source_row:
        for leaked_k in FORBIDDEN_LEAK_KEYS:
            val = str(source_row.get(leaked_k) or "").strip()
            if val and leaked_k in prompt:
                raise ValueError(f"Forbidden field name '{leaked_k}' leaked into judge prompt.")
    return payload


class BaseJudgeAdapter:
    """Shared fail-closed authorization, bounded retries, and strict JSON validation loop."""

    error_status_label: str = "API_ERROR"

    def __init__(
        self,
        config: JudgeConfig,
        *,
        rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
        max_retries: int = 2,
        allow_synthetic_only_without_external_auth: bool = False,
    ):
        self.config = config
        self.rubric_path = Path(rubric_path)
        self.rubric_sha256 = compute_rubric_sha256(self.rubric_path)
        self.max_retries = max(0, int(max_retries))
        self.allow_synthetic_only_without_external_auth = bool(allow_synthetic_only_without_external_auth)

    def is_configured(self) -> bool:
        raise NotImplementedError

    def get_status(self) -> Dict[str, Any]:
        raise NotImplementedError

    def open_session(self, *, is_test_fixture: bool = False) -> Optional[Dict[str, Any]]:
        """Optional lifecycle hook for backends that load local GPU weights per judge."""
        return None

    def close_session(self) -> Optional[Dict[str, Any]]:
        """Optional lifecycle hook for backends that release local GPU weights after a judge."""
        return None

    def _estimate_cost(self, input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
        if input_tokens is None or output_tokens is None:
            return None
        if self.config.input_cost_per_1m_usd is None or self.config.output_cost_per_1m_usd is None:
            return None
        cost = (
            (float(input_tokens) / 1_000_000.0) * self.config.input_cost_per_1m_usd
            + (float(output_tokens) / 1_000_000.0) * self.config.output_cost_per_1m_usd
        )
        return round(cost, 6)

    def _missing_configuration_error(self) -> str:
        return f"Backend not configured for judge '{self.config.judge_id}'."

    def _invoke_attempt(self, prompt: str, attempt: int, last_error: Optional[str]) -> Dict[str, Any]:
        raise NotImplementedError

    def _build_success_metadata(self, raw_resp: Dict[str, Any], is_test_fixture: bool) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        if "provider_request_id" in raw_resp:
            meta["provider_request_id"] = raw_resp.get("provider_request_id")
        extra = raw_resp.get("metadata")
        if isinstance(extra, dict):
            meta.update(extra)
        if is_test_fixture:
            meta["fixture_type"] = "TEST_FIXTURE"
        return meta

    def evaluate_sample(
        self,
        *,
        sample_id: str,
        cohort: str,
        outbound_payload: Dict[str, Any],
        is_test_fixture: bool = False,
    ) -> JudgeExecutionResult:
        """Execute a strictly authorized, bounded-retry structured evaluation for one sample."""
        req_id = f"aij_{uuid.uuid4().hex[:16]}"
        now = _utc_now_iso()

        synthetic_exempt = (
            self.allow_synthetic_only_without_external_auth
            and is_test_fixture
            and str(sample_id).startswith("syn_")
        )
        if not synthetic_exempt and not is_external_processing_approved():
            raise PermissionError(
                f"External ticket processing blocked: {EXTERNAL_PROCESSING_ENV_VAR} is not 'true'."
            )

        if not self.is_configured():
            raise RuntimeError(self._missing_configuration_error())

        prompt = str(outbound_payload["prompt"])
        if sample_id != outbound_payload.get("sample_id"):
            raise ValueError("Outbound payload sample_id mismatch.")

        total_in_tok = 0
        total_out_tok = 0
        has_tokens = False
        last_err: Optional[str] = None
        last_status = "INVALID_SCHEMA"
        last_model_ver: Optional[str] = None
        t0 = time.perf_counter()

        for attempt in range(1, self.max_retries + 2):
            try:
                raw_resp = self._invoke_attempt(prompt, attempt, last_err)
                raw_text = str(raw_resp.get("raw_text") or "")
                last_model_ver = raw_resp.get("model_version_reported") or self.config.model_id
                in_t = raw_resp.get("input_tokens")
                out_t = raw_resp.get("output_tokens")
                if in_t is not None and out_t is not None:
                    total_in_tok += int(in_t)
                    total_out_tok += int(out_t)
                    has_tokens = True

                ok, parsed_obj, err = validate_judge_json_response(raw_text, expected_sample_id=sample_id)
                if ok and parsed_obj is not None:
                    lat_ms = round((time.perf_counter() - t0) * 1000, 2)
                    cost_usd = self._estimate_cost(total_in_tok, total_out_tok) if has_tokens else None
                    meta = self._build_success_metadata(raw_resp, is_test_fixture)
                    return JudgeExecutionResult(
                        sample_id=sample_id,
                        cohort=cohort,
                        judge_id=self.config.judge_id,
                        provider=self.config.provider,
                        model_family=self.config.model_family,
                        model_id=self.config.model_id,
                        model_version_reported=last_model_ver,
                        prompt_version=self.config.prompt_version,
                        rubric_sha256=self.rubric_sha256,
                        timestamp_utc=now,
                        temperature=self.config.temperature,
                        request_id=req_id,
                        validation_status=parsed_obj.validation_status,
                        attempts=attempt,
                        retry_count=attempt - 1,
                        predicted_category=parsed_obj.predicted_category,
                        predicted_priority=parsed_obj.predicted_priority,
                        requires_human=parsed_obj.requires_human,
                        confidence=parsed_obj.confidence,
                        evidence_justification=parsed_obj.evidence_justification,
                        abstained=parsed_obj.abstained,
                        input_tokens=total_in_tok if has_tokens else None,
                        output_tokens=total_out_tok if has_tokens else None,
                        estimated_cost_usd=cost_usd,
                        latency_ms=lat_ms,
                        metadata=meta,
                    )
                last_status = "INVALID_SCHEMA"
                last_err = err or "Schema validation failed."
            except Exception as exc:
                last_status = self.error_status_label
                last_err = f"{type(exc).__name__}: {exc}"

        lat_ms = round((time.perf_counter() - t0) * 1000, 2)
        cost_usd = self._estimate_cost(total_in_tok, total_out_tok) if has_tokens else None
        meta_fail: Dict[str, Any] = {}
        if is_test_fixture:
            meta_fail["fixture_type"] = "TEST_FIXTURE"
        return JudgeExecutionResult(
            sample_id=sample_id,
            cohort=cohort,
            judge_id=self.config.judge_id,
            provider=self.config.provider,
            model_family=self.config.model_family,
            model_id=self.config.model_id,
            model_version_reported=last_model_ver,
            prompt_version=self.config.prompt_version,
            rubric_sha256=self.rubric_sha256,
            timestamp_utc=now,
            temperature=self.config.temperature,
            request_id=req_id,
            validation_status=last_status,
            attempts=self.max_retries + 1,
            retry_count=self.max_retries,
            error_reason=(last_err or "")[:300],
            input_tokens=total_in_tok if has_tokens else None,
            output_tokens=total_out_tok if has_tokens else None,
            estimated_cost_usd=cost_usd,
            latency_ms=lat_ms,
            metadata=meta_fail,
        )


class ProviderHttpJudgeAdapter(BaseJudgeAdapter):
    """Multi-provider HTTP blind judge client with fail-closed external processing gate and bounded retries."""

    error_status_label = "API_ERROR"

    def __init__(
        self,
        config: JudgeConfig,
        *,
        rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        transport_fn: Optional[Callable[[JudgeConfig, str], Dict[str, Any]]] = None,
        allow_test_transport: bool = False,
    ):
        super().__init__(config, rubric_path=rubric_path, max_retries=max_retries)
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.transport_fn = transport_fn
        self.allow_test_transport = bool(allow_test_transport)

    def resolve_api_key(self) -> Optional[str]:
        if not self.config.api_key_env:
            return None
        val = (os.getenv(self.config.api_key_env) or "").strip()
        return val if len(val) > 5 else None

    def is_configured(self) -> bool:
        if self.transport_fn is not None and self.allow_test_transport:
            return True
        if self.config.provider == "ollama":
            return True
        return self.resolve_api_key() is not None

    def _missing_configuration_error(self) -> str:
        return f"Provider credentials missing for judge '{self.config.judge_id}' ({self.config.api_key_env})."

    def get_status(self) -> Dict[str, Any]:
        return {
            "judge_id": self.config.judge_id,
            "provider": self.config.provider,
            "model_family": self.config.model_family,
            "model_id": self.config.model_id,
            "api_key_env": self.config.api_key_env,
            "credentials_present": self.resolve_api_key() is not None,
            "external_processing_approved": is_external_processing_approved(),
            "ready_for_live_calls": is_external_processing_approved() and self.is_configured(),
        }

    def _invoke_attempt(self, prompt: str, attempt: int, last_error: Optional[str]) -> Dict[str, Any]:
        return self._dispatch_http(prompt)

    def _dispatch_http(self, prompt: str) -> Dict[str, Any]:
        if self.transport_fn is not None:
            return self.transport_fn(self.config, prompt)

        import requests

        api_key = self.resolve_api_key() or ""
        provider = self.config.provider

        if provider == "openai":
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.config.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            return {
                "raw_text": data["choices"][0]["message"]["content"],
                "model_version_reported": data.get("model", self.config.model_id),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "provider_request_id": data.get("id"),
            }

        if provider == "anthropic":
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.config.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            return {
                "raw_text": data["content"][0]["text"],
                "model_version_reported": data.get("model", self.config.model_id),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "provider_request_id": data.get("id"),
            }

        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.config.model_id}:generateContent?key={api_key}"
            )
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "response_mime_type": "application/json",
                        "temperature": self.config.temperature,
                        "maxOutputTokens": self.config.max_tokens,
                    },
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usageMetadata") or {}
            return {
                "raw_text": data["candidates"][0]["content"]["parts"][0]["text"],
                "model_version_reported": data.get("modelVersion", self.config.model_id),
                "input_tokens": usage.get("promptTokenCount"),
                "output_tokens": usage.get("candidatesTokenCount"),
                "provider_request_id": None,
            }

        if provider == "groq":
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.config.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            return {
                "raw_text": data["choices"][0]["message"]["content"],
                "model_version_reported": data.get("model", self.config.model_id),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "provider_request_id": data.get("id"),
            }

        if provider == "ollama":
            base = self.config.base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
            resp = requests.post(
                f"{base.rstrip('/')}/api/generate",
                json={"model": self.config.model_id, "prompt": prompt, "stream": False, "format": "json"},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "raw_text": data.get("response", ""),
                "model_version_reported": data.get("model", self.config.model_id),
                "input_tokens": data.get("prompt_eval_count"),
                "output_tokens": data.get("eval_count"),
                "provider_request_id": None,
            }

        raise NotImplementedError(f"Unsupported AI judge provider '{provider}'.")


def build_judge_adapter(
    config: JudgeConfig,
    *,
    rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    seed: int = 42,
    allow_synthetic_only_without_external_auth: bool = False,
) -> BaseJudgeAdapter:
    """Instantiate the appropriate judge backend for the configured provider."""
    if config.provider in KAGGLE_HF_PROVIDERS:
        from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter

        return KaggleHFJudgeAdapter(
            config,
            rubric_path=rubric_path,
            max_retries=max_retries,
            seed=seed,
            allow_synthetic_only_without_external_auth=allow_synthetic_only_without_external_auth,
        )
    return ProviderHttpJudgeAdapter(
        config,
        rubric_path=rubric_path,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def serialize_validated_response(obj: JudgeStructuredResponse) -> str:
    return json.dumps(obj.model_dump(), ensure_ascii=False)
