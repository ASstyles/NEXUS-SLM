"""FastAPI inference service and operational management API for NEXUS-SLM."""

import asyncio
import json
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.auth import verify_admin_access
from api.middleware import (
    ConcurrencyAndTimeoutMiddleware,
    MaxRequestBodySizeMiddleware,
    RateLimitingMiddleware,
    RequestTracingMiddleware,
    SecurityHeadersMiddleware,
    get_active_rate_limiter_status,
)
from api.reviewer_portal import router as human_eval_v2_router
from api.shadow import router as shadow_router, set_shadow_predictor_resolver
from api.schemas import (
    HealthResponse,
    HumanReviewRequest,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    StructuredErrorResponse,
    SupportCategory,
    SupportLanguage,
    SupportPriority,
)
from monitoring.telemetry import TelemetryLogger
from nexus.v4_builder import detect_underspecified_context
from src.benchmarking.comparison_table import BenchmarkComparisonTable
from src.evaluation.human_eval import HumanEvaluator
from src.inference.engine import ClassifierInferenceEngine, InferenceEngine
from src.inference.policy import POLICY_VERSION, HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.models.registry import ModelRegistry
from src.models.loader import resolve_hf_revision
from src.utils.config import get_config
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES
from src.utils.hardware import get_hardware_info
from src.utils.logger import get_logger
from src.utils.security import sanitize_pii

logger = get_logger(__name__)


ACTIVE_VERSION = os.getenv("ACTIVE_MODEL_VERSION", "nexus-qlora-v1")
inference_engine: Optional[Any] = None
telemetry = TelemetryLogger(log_file=os.getenv("NEXUS_TELEMETRY_LOG_FILE", "monitoring/telemetry.jsonl"))
registry = ModelRegistry()
human_evaluator = HumanEvaluator()
METRICS_COUNTERS: Dict[str, int] = {
    "fallback_activations_total": 0,
    "model_load_failures_total": 0,
    "manifest_integrity_failures_total": 0,
    "inference_timeouts_total": 0,
    "inference_invalid_outputs_total": 0,
}
_MANIFEST_INTEGRITY_CACHE: Dict[str, object] = {"verified": False, "details": {}}
_ROLLBACK_HISTORY: list[Dict[str, str]] = []
_MODEL_STATE_LOCK = threading.RLock()
_MODEL_SWAP_LOCK: Optional[asyncio.Lock] = None
_MODEL_SWAP_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _get_swap_lock() -> asyncio.Lock:
    global _MODEL_SWAP_LOCK, _MODEL_SWAP_LOOP
    loop = asyncio.get_running_loop()
    if _MODEL_SWAP_LOCK is None or _MODEL_SWAP_LOOP is not loop:
        _MODEL_SWAP_LOCK = asyncio.Lock()
        _MODEL_SWAP_LOOP = loop
    return _MODEL_SWAP_LOCK


def _get_runtime_snapshot() -> Tuple[str, Optional[Any]]:
    """Atomically capture (active_version, active_engine) under lock."""
    with _MODEL_STATE_LOCK:
        return ACTIVE_VERSION, inference_engine


def _effective_model_version(active_ver: str, active_eng: Optional[Any]) -> str:
    """Report the rules/policy version honestly when no trained model weights are loaded."""
    return active_ver if active_eng is not None else POLICY_VERSION


def _commit_model_state(version: str, engine: Optional[Any]) -> None:
    """Atomically swap module active version and inference engine references under lock."""
    global ACTIVE_VERSION, inference_engine
    with _MODEL_STATE_LOCK:
        ACTIVE_VERSION = version
        inference_engine = engine


def _verify_runtime_manifests() -> Dict[str, object]:
    """Verify Dataset V5 manifest and registered artifact manifest integrity cleanly."""
    from src.utils.hashing import sha256_canonical_lf, sha256_raw

    v5_man_p = Path("data/v5/dataset_v5_manifest.json")
    mod_man_p = Path("models/artifact_manifest.json")
    issues: list[str] = []
    v5_sha: Optional[str] = None
    v5_present = v5_man_p.exists()
    mod_checked = 0
    if v5_present:
        try:
            v5_data = json.loads(v5_man_p.read_text(encoding="utf-8"))
            v5_sha = sha256_canonical_lf(v5_man_p)
            if not v5_data.get("leakage_audit", {}).get("leakage_free", False):
                issues.append("dataset_v5_manifest leakage_free != True")
        except Exception as exc:
            logger.warning("Dataset V5 manifest parse error: %s", exc)
            issues.append("dataset_v5_manifest_parse_error")

    if mod_man_p.exists():
        try:
            mod_data = json.loads(mod_man_p.read_text(encoding="utf-8"))
            repo_root = Path(".").resolve()
            for entry in mod_data.get("local_weight_artifacts", []):
                raw_path = str(entry.get("path", "")).strip()
                if not raw_path:
                    issues.append("artifact_manifest_empty_path")
                    continue
                ep = Path(raw_path)
                if ep.is_absolute():
                    issues.append("artifact_manifest_disallowed_absolute_path")
                    continue
                ep_resolved = ep.resolve()
                if not ep_resolved.is_relative_to(repo_root):
                    issues.append("artifact_manifest_path_traversal_blocked")
                    continue
                if ep_resolved.exists() and ep_resolved.stat().st_size < 100 * 1024 * 1024 and entry.get("sha256"):
                    mod_checked += 1
                    if sha256_raw(ep_resolved) != entry["sha256"]:
                        issues.append(f"artifact_sha_mismatch:{raw_path}")
        except Exception as exc:
            logger.warning("Artifact manifest parse error: %s", exc)
            issues.append("artifact_manifest_parse_error")
    else:
        issues.append("missing models/artifact_manifest.json")

    if issues:
        METRICS_COUNTERS["manifest_integrity_failures_total"] += len(issues)
    return {
        "verified": len(issues) == 0,
        "dataset_v5_manifest_present": v5_present,
        "dataset_v5_manifest_sha256": v5_sha,
        "lightweight_weight_artifacts_checked": mod_checked,
        "issues": issues,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _resolve_hf_base_target(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to a pinned cached snapshot if present cleanly (never contaminated merged weights)."""
    p = Path(model_id)
    if p.exists():
        return str(p)
    if "/" in model_id:
        snap_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
        if snap_root.exists():
            pinned_rev = resolve_hf_revision(model_id)
            if pinned_rev and (snap_root / pinned_rev).is_dir():
                return str(snap_root / pinned_rev)
            if not pinned_rev:
                snaps = sorted([d for d in snap_root.iterdir() if d.is_dir()])
                if snaps:
                    return str(snaps[-1])
    return model_id


def _classify_engine(eng: Optional[Any]) -> Tuple[str, str, bool]:
    """Return (inference_mode, inference_backend, is_trained_model) honestly."""
    if eng is None:
        return "heuristic_fallback", "deterministic_heuristic_fallback", False
    eng_mode = str(getattr(eng, "inference_mode", "neural"))
    if eng_mode == "classical_baseline":
        backend = str(getattr(eng, "inference_backend", "trained_classical_baseline"))
        return "classical_baseline", backend, True
    backend = str(getattr(eng, "inference_backend", "neural_transformer"))
    return "neural", backend, True


def load_model_instance(version_name: str) -> Optional[Any]:
    """Loads model weights for a designated version if available on disk."""
    if os.getenv("NEXUS_FALLBACK_ONLY", "").lower() in ("true", "1", "yes") and not get_config().strict_neural_mode:
        logger.info(f"NEXUS_FALLBACK_ONLY enabled; skipping neural/classical weight loading for {version_name}.")
        return None

    # Opt-in checksum-verified classical TF-IDF baseline (never auto-claimed when absent/corrupt)
    classical_dir_env = os.getenv("NEXUS_CLASSICAL_MODEL_DIR", "").strip()
    enable_classical = os.getenv("NEXUS_ENABLE_CLASSICAL_BASELINE", "").lower() in ("true", "1", "yes")
    if classical_dir_env or enable_classical:
        c_dir = Path(classical_dir_env or "./models/classical_baseline")
        try:
            from src.inference.classical import ClassicalBaselineInferenceEngine

            c_eng = ClassicalBaselineInferenceEngine.from_artifact_dir(
                c_dir,
                version_name=None if version_name in ("nexus-qlora-v1", "default") else version_name,
            )
            return c_eng
        except Exception as exc:
            METRICS_COUNTERS["model_load_failures_total"] += 1
            logger.warning(
                "Could not load classical baseline from %s: %s. Falling back explicitly to deterministic heuristic.",
                c_dir,
                exc,
            )
            if not classical_dir_env:
                pass
            else:
                return None

    adapter_candidates = []
    if os.environ.get('NEXUS_ADAPTER_PATH'):
        adapter_candidates.append(Path(os.environ['NEXUS_ADAPTER_PATH']))
    reg_entry = registry.get_model(version_name)
    if reg_entry and "adapter_path" in reg_entry:
        adapter_candidates.append(Path(reg_entry["adapter_path"]))

    adapter_candidates.extend([
        Path(f"./models/{version_name.replace('-', '_')}"),
        Path(f"./models/{version_name}"),
        Path(f"./models/{version_name.replace('seed42_', 'seed42_gguf_')}"),
    ])
    tr_dir = Path("./experiments/artifacts/training_runs")
    if tr_dir.exists():
        for d in sorted(tr_dir.glob(f"*{version_name}*"), reverse=True):
            if (d / "adapter").exists():
                adapter_candidates.append(d / "adapter")
    if version_name in ("nexus-qlora-v1", "nexus_qlora_v1", "default"):
        adapter_candidates.append(Path("./models/nexus_qlora_v1"))

    max_model_bytes = int(os.getenv("NEXUS_MAX_MODEL_BYTES", str(2 * 1024 * 1024 * 1024)))

    # Check for ScriptAwareDualStreamClassifier PyTorch checkpoint directory
    for cand in adapter_candidates:
        if cand.is_dir() and (cand / "classifier_checkpoint.pt").exists():
            try:
                sha_file = cand / "manifest_sha256.json"
                if sha_file.exists():
                    from src.utils.hashing import sha256_raw
                    cand_resolved = cand.resolve()
                    expected_map = json.loads(sha_file.read_text(encoding="utf-8"))
                    for rel_name, expected_hash in expected_map.items():
                        rel_p = Path(str(rel_name))
                        if rel_p.is_absolute():
                            raise ValueError(f"Disallowed absolute path '{rel_name}' in manifest_sha256.json")
                        target_file = (cand / rel_p).resolve()
                        if not target_file.is_relative_to(cand_resolved):
                            raise ValueError(f"Path traversal blocked for '{rel_name}' in {cand}")
                        if not target_file.exists() or sha256_raw(target_file) != expected_hash:
                            raise ValueError(f"Checksum mismatch or missing file '{rel_name}' in {cand}")
                eng = ClassifierInferenceEngine.from_checkpoint(
                    cand, version_name=version_name, max_model_bytes=max_model_bytes
                )
                logger.info(f"NEXUS-SLM classifier weights loaded successfully for {version_name}.")
                return eng
            except Exception as e:
                METRICS_COUNTERS["model_load_failures_total"] += 1
                logger.warning(f"Could not load classifier weights for {version_name}: {e}. Keeping safe state.")
                return None

    # Check for GGUF quantized model directory or file
    for cand in adapter_candidates:
        gguf_files = list(cand.glob("*.gguf")) if cand.is_dir() else ([cand] if cand.suffix == ".gguf" and cand.exists() else [])
        if gguf_files:
            try:
                import llama_cpp
                from transformers import AutoTokenizer
                logger.info(f"Loading GGUF weights from {gguf_files[0]} for version {version_name}...")
                cand_dir = cand.parent if cand.is_file() else cand
                tok_target = (
                    str(cand_dir)
                    if (cand_dir / "tokenizer.json").exists()
                    else _resolve_hf_base_target("Qwen/Qwen2.5-0.5B-Instruct")
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    tok_target,
                    revision=resolve_hf_revision(tok_target),
                    trust_remote_code=False,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                gguf_model = llama_cpp.Llama(
                    model_path=str(gguf_files[0]),
                    n_ctx=2048,
                    n_threads=8,
                    logits_all=False,
                    verbose=False,
                )
                gguf_eng = InferenceEngine(
                    model=gguf_model,
                    tokenizer=tokenizer,
                    model_version=version_name,
                    max_new_tokens=60,
                    temperature=0.0,
                )
                logger.info(f"NEXUS-SLM GGUF weights loaded successfully for {version_name}.")
                return gguf_eng
            except Exception as e:
                METRICS_COUNTERS["model_load_failures_total"] += 1
                logger.warning(f"Could not load GGUF weights for {version_name}: {e}. Falling back.")

    # Check for ONNX quantized model directory
    for cand in adapter_candidates:
        if cand.exists() and (cand / "model_quantized.onnx").exists():
            try:
                from optimum.onnxruntime import ORTModelForCausalLM
                from transformers import AutoTokenizer
                logger.info(f"Loading ONNX weights from {cand} for version {version_name}...")
                tok_target = str(cand) if (cand / "tokenizer.json").exists() else str(cand.parent / "qwen25_05b_lora_seed42")
                tokenizer = AutoTokenizer.from_pretrained(
                    tok_target,
                    revision=resolve_hf_revision(tok_target),
                    trust_remote_code=False,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                onnx_model = ORTModelForCausalLM.from_pretrained(str(cand), file_name="model_quantized.onnx", trust_remote_code=False)
                onnx_eng = InferenceEngine(model=onnx_model, tokenizer=tokenizer, model_version=version_name)
                logger.info(f"NEXUS-SLM ONNX weights loaded successfully for {version_name}.")
                return onnx_eng
            except Exception as e:
                METRICS_COUNTERS["model_load_failures_total"] += 1
                logger.warning(f"Could not load ONNX weights for {version_name}: {e}. Falling back.")

    adapter_path = None
    for cand in adapter_candidates:
        if cand.exists() and (cand / "adapter_model.safetensors").exists():
            adapter_path = cand
            break


    if adapter_path:
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            base_model_id = "HuggingFaceTB/SmolLM-135M-Instruct"
            adapter_cfg_file = adapter_path / "adapter_config.json"
            if adapter_cfg_file.exists():
                try:
                    with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)
                    base_model_id = cfg_data.get("base_model_name_or_path", base_model_id)
                except Exception:
                    pass

            base_load_target = _resolve_hf_base_target(base_model_id)
            tok_target = (
                str(adapter_path)
                if (adapter_path / "tokenizer.json").exists()
                else base_load_target
            )
            logger.info(f"Loading weights from {adapter_path} on clean base {base_load_target} for version {version_name}...")
            tokenizer = AutoTokenizer.from_pretrained(
                tok_target,
                revision=resolve_hf_revision(tok_target),
                trust_remote_code=False,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            base_model = AutoModelForCausalLM.from_pretrained(
                base_load_target,
                revision=resolve_hf_revision(base_load_target),
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
            peft_model: Any = PeftModel.from_pretrained(base_model, str(adapter_path))
            peft_model.eval()
            lora_eng = InferenceEngine(model=peft_model, tokenizer=tokenizer, model_version=version_name)
            logger.info(f"NEXUS-SLM LoRA weights loaded successfully for {version_name}.")
            return lora_eng
        except Exception as e:
            METRICS_COUNTERS["model_load_failures_total"] += 1
            logger.warning(f"Could not load weights for {version_name}: {e}. Falling back to heuristic engine.")
            return None
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes model resources at startup and cleans up deterministically at shutdown."""
    global _MANIFEST_INTEGRITY_CACHE
    logger.info("Initializing NEXUS-SLM inference service...")
    init_version = os.getenv("ACTIVE_MODEL_VERSION", "nexus-qlora-v1")
    _MANIFEST_INTEGRITY_CACHE = _verify_runtime_manifests()
    init_engine = load_model_instance(init_version)
    _commit_model_state(init_version, init_engine)
    if init_engine is None:
        logger.info(f"Service running with verified deterministic heuristic fallback for {init_version}.")
    try:
        yield
    finally:
        logger.info("Shutting down NEXUS-SLM inference service...")
        _, cur_engine = _get_runtime_snapshot()
        if cur_engine is not None and hasattr(cur_engine, "close"):
            try:
                cur_engine.close()
            except Exception:
                pass
        try:
            from api import shadow as shadow_api
            pipe = getattr(shadow_api, "_shadow_pipeline_instance", None)
            if pipe is not None and hasattr(pipe, "close"):
                pipe.close()
        except Exception:
            pass
        _commit_model_state(init_version, None)


app = FastAPI(
    title="NEXUS-SLM API",
    description="Neural EXecution for Unified Support Intelligence — Production Inference & Telemetry API",
    version="1.0.0",
    lifespan=lifespan,
)

# Exception handler for schema validation failures
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    raw_summary = "; ".join(str(e.get("msg", "Invalid input")) for e in exc.errors()) or "Invalid request payload"
    err_summary = sanitize_pii(raw_summary)
    logger.warning(f"Request validation rejection [ID={req_id}]: {err_summary}")
    active_ver, active_eng = _get_runtime_snapshot()
    telemetry.log_request(
        category="general_query",
        priority="medium",
        language="english",
        requires_human=True,
        confidence=0.0,
        latency_ms=0.5,
        model_version=_effective_model_version(active_ver, active_eng),
        request_id=req_id,
        is_error=True,
        error_type="VALIDATION_ERROR",
        error_msg=err_summary[:256],
        output_validity=False,
    )
    return JSONResponse(
        status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
        content={
            "error": "Request validation failed",
            "error_code": "INVALID_INPUT_SCHEMA",
            "detail": err_summary,
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    safe_exc = sanitize_pii(str(exc))[:300]
    logger.error(f"Unhandled server error [ID={req_id}]: {type(exc).__name__}: {safe_exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal inference server error",
            "error_code": "INTERNAL_SERVER_ERROR",
            "detail": f"An unexpected error occurred during execution. Reference trace request ID: {req_id}",
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


cfg = get_config()

# Middleware order (Starlette executes LIFO — last added runs outermost):
# Outermost: CORSMiddleware -> RequestTracingMiddleware -> SecurityHeadersMiddleware ->
#            MaxRequestBodySizeMiddleware -> RateLimitingMiddleware -> ConcurrencyAndTimeoutMiddleware
# Ensures 413/429/503/504 responses still carry X-Request-ID and security headers, and oversized
# payloads are rejected before consuming rate-limit quota or concurrency semaphore slots.
app.add_middleware(
    ConcurrencyAndTimeoutMiddleware,
    timeout_seconds=cfg.request_timeout_seconds,
    max_concurrency=cfg.concurrency_limit,
)
app.add_middleware(RateLimitingMiddleware)
app.add_middleware(MaxRequestBodySizeMiddleware, max_body_bytes=65536)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestTracingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.allowed_origins,
    allow_credentials=(cfg.allowed_origins != ["*"] and len(cfg.allowed_origins) > 0),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Nexus-Signature", "X-Nexus-Timestamp", "X-Nexus-QA-Token", "X-Reviewer-Token"],
)


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        422: {"model": StructuredErrorResponse, "description": "Validation Error"},
        500: {"model": StructuredErrorResponse, "description": "Inference Error"},
    },
    summary="Triage a customer support ticket",
)
async def predict_ticket(req: PredictRequest, request: Request, response: Response):
    """
    Accepts raw customer ticket text and returns strictly validated structured triage predictions.
    Deterministic safeguards enforce human escalation for safety-critical inputs.
    """
    start_time = time.perf_counter()
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    ticket_text = req.ticket or req.text or ""
    active_cfg = get_config()

    active_ver, active_eng = _get_runtime_snapshot()
    reported_ver = _effective_model_version(active_ver, active_eng)
    try:
        inf_mode, inf_backend, is_trained = _classify_engine(active_eng)
        is_neural = (inf_mode == "neural")
        has_engine = (active_eng is not None)
        if active_cfg.strict_neural_mode and not is_neural:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Strict neural mode enabled and neural inference engine is not loaded; silent fallback prohibited.",
            )
        response.headers["X-Nexus-Inference-Mode"] = inf_mode
        response.headers["X-Nexus-Inference-Backend"] = inf_backend
        raw_category = None
        raw_priority = None
        raw_language = None
        model_cal_conf = None
        if has_engine and active_eng is not None:
            try:
                pred = await asyncio.wait_for(
                    asyncio.to_thread(active_eng.predict, ticket_text),
                    timeout=float(getattr(active_cfg, "request_timeout_seconds", 30.0)),
                )
            except asyncio.TimeoutError:
                METRICS_COUNTERS["inference_timeouts_total"] += 1
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
                telemetry.log_request(
                    category="general_query",
                    priority="medium",
                    language="english",
                    requires_human=True,
                    confidence=None,
                    latency_ms=elapsed_ms,
                    model_version=reported_ver,
                    request_id=req_id,
                    is_error=True,
                    error_type="REQUEST_TIMEOUT",
                    error_msg="Inference execution exceeded configured timeout.",
                    output_validity=False,
                    ticket_length=len(ticket_text),
                )
                return JSONResponse(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    content={
                        "error": "Inference timed out",
                        "error_code": "REQUEST_TIMEOUT",
                        "detail": "Model inference exceeded maximum execution timeout.",
                        "request_id": req_id,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
            cat_str = getattr(pred, "category", "general_query")
            prio_str = getattr(pred, "priority", "medium")
            lang_str = getattr(pred, "language", "english")
            raw_conf = getattr(pred, "confidence", None)
            raw_out = getattr(pred, "raw_output", None)
            model_latency = getattr(pred, "latency_ms", None)
            is_parse_err = (not getattr(pred, "is_valid", True)) or (raw_conf == 0.0 and getattr(pred, "requires_human", None) is True)
            model_req_human = getattr(pred, "requires_human", None)
            raw_p = getattr(pred, "raw_parsed", {}) or {}
            if isinstance(raw_p, dict):
                raw_category = raw_p.get("_raw_category", cat_str)
                raw_priority = raw_p.get("_raw_priority", prio_str)
                raw_language = raw_p.get("_raw_language", lang_str)
                raw_mc = raw_p.get("_calibrated_confidence")
                if isinstance(raw_mc, (int, float)) and not isinstance(raw_mc, bool) and math.isfinite(float(raw_mc)) and 0.0 <= float(raw_mc) <= 1.0:
                    model_cal_conf = round(float(raw_mc), 4)
        else:
            METRICS_COUNTERS["fallback_activations_total"] += 1
            fb = get_fallback_prediction(ticket_text)
            cat_str = fb["category"]
            prio_str = fb["priority"]
            lang_str = fb["language"]
            raw_conf = fb["confidence"]
            raw_out = json.dumps(fb)
            model_latency = round((time.perf_counter() - start_time) * 1000, 2)
            is_parse_err = False
            model_req_human = fb.get("requires_human")
            raw_category = cat_str
            raw_priority = prio_str
            raw_language = lang_str

        # Fail closed cleanly on unexpected labels so invalid outputs never return confident automation
        if cat_str not in CATEGORIES:
            raw_category = str(cat_str)
            cat_str = "general_query"
            is_parse_err = True
        if prio_str not in PRIORITIES:
            raw_priority = str(prio_str)
            prio_str = "medium"
            is_parse_err = True
        if lang_str not in LANGUAGES:
            raw_language = str(lang_str)
            lang_str = "english"
            is_parse_err = True

        conf_is_valid = (
            isinstance(raw_conf, (int, float))
            and not isinstance(raw_conf, bool)
            and math.isfinite(float(raw_conf))
            and 0.0 <= float(raw_conf) <= 1.0
        )
        if is_parse_err or not conf_is_valid:
            METRICS_COUNTERS["inference_invalid_outputs_total"] += 1

        # Layer C OR-gate: mandatory deterministic Layer A OR Layer B semantic risk OR uncertainty
        layered = HumanEscalationPolicy.evaluate_layered_escalation(
            text=ticket_text,
            category=cat_str,
            priority=prio_str,
            language=lang_str,
            raw_confidence=None if is_parse_err else raw_conf,
            is_parse_error=is_parse_err,
            inference_mode=inf_mode,
            model_requires_human=model_req_human,
        )
        req_human = bool(layered["requires_human"])
        esc_reason = str(layered["escalation_reason"])
        cal_conf = layered["calibrated_confidence"]
        cat_str = str(layered["category"])
        prio_str = str(layered["priority"])
        effective_cal_conf = cal_conf if cal_conf is not None else (model_cal_conf if (conf_is_valid and not is_parse_err and not layered["semantic_risk_flag"]) else None)
        api_conf = (
            round(float(raw_conf), 4)
            if (isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) and conf_is_valid and not is_parse_err)
            else None
        )

        # Map to valid Enums
        cat_enum = SupportCategory(cat_str)
        prio_enum = SupportPriority(prio_str)
        lang_enum = SupportLanguage(lang_str)

        total_latency = round((time.perf_counter() - start_time) * 1000, 2)
        ctx_status, _ = detect_underspecified_context(ticket_text, cat_enum.value)

        resp = PredictResponse(
            category=cat_enum,
            priority=prio_enum,
            language=lang_enum,
            requires_human=req_human,
            confidence=api_conf,
            latency_ms=model_latency or total_latency,
            model_version=reported_ver,
            inference_mode=inf_mode,
            inference_backend=inf_backend,
            is_trained_model=is_trained,
            request_id=req_id,
            calibrated_confidence=effective_cal_conf,
            confidence_status=(
                "unavailable"
                if api_conf is None
                else (
                    "calibrated_temperature"
                    if effective_cal_conf is not None
                    else ("uncalibrated_generative_token_prob" if is_neural else "uncalibrated_heuristic")
                )
            ),
            escalation_reason=esc_reason,
            safety_risk_tier=layered.get("safety_risk_tier"),
            deterministic_escalation=bool(layered["deterministic_escalation"]),
            semantic_risk_flag=bool(layered["semantic_risk_flag"]),
            semantic_risk_score=layered.get("semantic_risk_score"),
            semantic_risk_category=layered.get("semantic_risk_category"),
            semantic_risk_status=layered.get("semantic_risk_status"),
            priority_context_status=ctx_status,
            raw_output=raw_out,
            raw_category=raw_category,
            raw_priority=raw_priority,
            raw_language=raw_language,
        )

        # Log operational telemetry (privacy-safe: ticket content not logged)
        telemetry.log_request(
            category=resp.category.value,
            priority=resp.priority.value,
            language=resp.language.value,
            requires_human=resp.requires_human,
            confidence=resp.confidence,
            latency_ms=float(resp.latency_ms or 0.0),
            model_version=str(resp.model_version or reported_ver),
            request_id=req_id,
            is_error=False,
            output_validity=(not is_parse_err and conf_is_valid),
            ticket_length=len(ticket_text),
        )
        return resp

    except HTTPException:
        raise
    except Exception as e:
        total_latency = round((time.perf_counter() - start_time) * 1000, 2)
        telemetry.log_request(
            category="general_query",
            priority="medium",
            language="english",
            requires_human=True,
            confidence=0.0,
            latency_ms=total_latency,
            model_version=reported_ver,
            request_id=req_id,
            is_error=True,
            error_type="INTERNAL_SERVER_ERROR",
            error_msg=sanitize_pii(str(e))[:256],
            output_validity=False,
            ticket_length=len(ticket_text),
        )
        logger.error(f"Inference execution failure [ID={req_id}]: {type(e).__name__}: {sanitize_pii(str(e))[:256]}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution error. Trace request ID: {req_id}",
        )


@app.get("/health", response_model=HealthResponse, summary="System health check")
async def health_check():
    """Returns system diagnostic status, rate-limiter mode, and hardware availability."""
    hw = get_hardware_info()
    rl_status = get_active_rate_limiter_status()
    active_ver, active_eng = _get_runtime_snapshot()
    inf_mode, inf_backend, is_trained = _classify_engine(active_eng)
    overall = "degraded" if rl_status.get("degraded") else "healthy"
    return HealthResponse(
        status=overall,
        model_loaded=(active_eng is not None),
        model_version=_effective_model_version(active_ver, active_eng),
        inference_mode=inf_mode,
        inference_backend=inf_backend,
        is_trained_model=is_trained,
        hardware=hw,
        rate_limiter=rl_status,
    )


@app.get("/ready", summary="System readiness probe")
async def readiness_check():
    """Readiness probe certifying service is initialized and accepting inference traffic."""
    global _MANIFEST_INTEGRITY_CACHE
    if "checked_at_utc" not in _MANIFEST_INTEGRITY_CACHE:
        _MANIFEST_INTEGRITY_CACHE = _verify_runtime_manifests()
    active_cfg = get_config()
    rl_status = get_active_rate_limiter_status()
    active_ver, active_eng = _get_runtime_snapshot()
    inf_mode, inf_backend, is_trained = _classify_engine(active_eng)
    strict_rl_down = rl_status.get("mode") == "strict_reject" and not rl_status.get("healthy", True)
    strict_neural_down = active_cfg.strict_neural_mode and (inf_mode != "neural")
    manifest_bad = not bool(_MANIFEST_INTEGRITY_CACHE.get("verified", True))
    reported_ver = _effective_model_version(active_ver, active_eng)
    if strict_rl_down or strict_neural_down or manifest_bad:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "not_ready",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "active_model_version": reported_ver,
                "model_loaded": (active_eng is not None),
                "inference_mode": inf_mode,
                "inference_backend": inf_backend,
                "is_trained_model": is_trained,
                "rate_limiter": rl_status,
                "manifest_integrity": _MANIFEST_INTEGRITY_CACHE,
                "ready": False,
            },
        )
    return {
        "status": "ready",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "active_model_version": reported_ver,
        "model_loaded": (active_eng is not None),
        "inference_mode": inf_mode,
        "inference_backend": inf_backend,
        "is_trained_model": is_trained,
        "rate_limiter": rl_status,
        "manifest_integrity": _MANIFEST_INTEGRITY_CACHE,
        "ready": True,
    }


@app.get("/live", summary="System liveness probe")
async def liveness_check():
    """Liveness probe verifying that the API worker process is responsive and event loop is healthy."""
    return {
        "status": "alive",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
    }


@app.get("/model", response_model=ModelInfoResponse, summary="Active model metadata")
async def get_model_info():
    """Returns active model metadata, cryptographic hash, and deployment parameters."""
    active_ver, active_eng = _get_runtime_snapshot()
    if active_eng is None:
        return ModelInfoResponse(
            active_version=POLICY_VERSION,
            base_model="HumanEscalationPolicy V3.1 (deterministic rule engine)",
            quantization="none_rules",
            model_hash="heuristic_fallback_no_weights",
            deployment_status="production_heuristic_fallback",
            dataset_version="dataset_v5",
            metrics={},
        )

    active = registry.get_model(active_ver)
    if active:
        return ModelInfoResponse(
            active_version=active["version"],
            base_model=active["base_model"],
            quantization=active["quantization"],
            model_hash=active["model_hash"],
            deployment_status=active.get("deployment_status", active.get("status", "STAGED")),
            dataset_version=active.get("dataset_version", "dataset_v1"),
            metrics=active.get("evaluation_results", {}),
        )

    inf_mode, _, _ = _classify_engine(active_eng)
    return ModelInfoResponse(
        active_version=str(getattr(active_eng, "model_version", active_ver)),
        base_model=str(getattr(active_eng, "encoder_repo", getattr(active_eng, "model_id", active_ver))),
        quantization=str(getattr(active_eng, "precision_mode", "fp32")),
        model_hash=str(getattr(active_eng, "model_hash", "runtime_loaded_unhashed")),
        deployment_status="production_classical_baseline" if inf_mode == "classical_baseline" else "production_neural",
        dataset_version="dataset_v5",
        metrics=dict(getattr(active_eng, "manifest", {}).get("metrics", {})) if inf_mode == "classical_baseline" else {},
    )


@app.post("/model/rollback", summary="Rollback or switch active model version", dependencies=[Depends(verify_admin_access)])
async def rollback_model(target_version: str, strict_load: bool = False):
    """
    Atomically switches active model version between candidates without container rebuilds.
    Rejects corrupted artifacts or strict_neural_mode failures while preserving previous active engine.
    """
    global _MANIFEST_INTEGRITY_CACHE
    model_record = registry.get_model(target_version)
    if not model_record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target model version '{target_version}' not registered.",
        )

    async with _get_swap_lock():
        prev_version, prev_engine = _get_runtime_snapshot()
        _MANIFEST_INTEGRITY_CACHE = _verify_runtime_manifests()
        failures_before = METRICS_COUNTERS["model_load_failures_total"]
        new_engine = await asyncio.to_thread(load_model_instance, target_version)
        failures_after = METRICS_COUNTERS["model_load_failures_total"]
        load_errored = failures_after > failures_before

        if new_engine is None and (get_config().strict_neural_mode or strict_load or load_errored):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Cannot switch to '{target_version}': "
                    f"{'artifact load failed cleanly; ' if load_errored else 'neural weights unavailable; '}"
                    f"kept active version '{prev_version}'."
                ),
            )

        _commit_model_state(target_version, new_engine)
        # Note: Do NOT call prev_engine.close() synchronously during live traffic;
        # in-flight worker threads that captured prev_engine finish safely and GC releases it.

        ts_now = datetime.now(timezone.utc).isoformat()
        new_mode, new_backend, new_trained = _classify_engine(new_engine)
        _ROLLBACK_HISTORY.append({
            "timestamp_utc": ts_now,
            "from_version": prev_version,
            "to_version": target_version,
            "inference_mode": new_mode,
        })
        if len(_ROLLBACK_HISTORY) > 50:
            del _ROLLBACK_HISTORY[:-50]

        return {
            "status": "SUCCESS",
            "action": "MODEL_SWITCH",
            "previous_version": prev_version,
            "active_version": target_version,
            "reported_model_version": _effective_model_version(target_version, new_engine),
            "inference_mode": new_mode,
            "inference_backend": new_backend,
            "is_trained_model": new_trained,
            "rollback_history_count": len(_ROLLBACK_HISTORY),
            "manifest_verified": bool(_MANIFEST_INTEGRITY_CACHE.get("verified", False)),
            "timestamp": ts_now,
        }


@app.get("/metrics", summary="Live telemetry statistics and Prometheus metrics")
async def get_metrics(request: Request, format: Optional[str] = None):
    """Returns aggregated latency percentiles, error rate, and triage telemetry (JSON or Prometheus)."""
    stats = telemetry.get_summary_statistics()
    rl = get_active_rate_limiter_status()
    active_ver, active_eng = _get_runtime_snapshot()
    is_prom = (format == "prometheus") or ("text/plain" in request.headers.get("accept", ""))
    if is_prom:
        from fastapi.responses import PlainTextResponse
        lat_pct = stats.get("latency_percentiles", {})
        p50_ms = lat_pct.get("p50", stats.get("latency_p50_ms", 0.0))
        p95_ms = lat_pct.get("p95", stats.get("latency_p95_ms", 0.0))
        esc_rate = stats.get("human_escalation_rate", stats.get("escalation_rate", 0.0))
        inf_mode, _, _ = _classify_engine(active_eng)
        redis_up = 1 if (rl.get("backend") == "redis" and rl.get("healthy")) else 0
        raw_rl_rejs = rl.get("rate_limit_rejections_total", 0)
        rl_rejs = int(raw_rl_rejs) if isinstance(raw_rl_rejs, (int, float, str)) else 0
        safe_ver = str(_effective_model_version(active_ver, active_eng)).replace('"', '\\"')
        lines = [
            "# HELP nexus_requests_total Total triage inference requests processed",
            "# TYPE nexus_requests_total counter",
            f"nexus_requests_total {stats.get('total_requests', 0)}",
            "# HELP nexus_error_rate Ratio of failed requests",
            "# TYPE nexus_error_rate gauge",
            f"nexus_error_rate {stats.get('error_rate', 0.0)}",
            "# HELP nexus_latency_p50_ms 50th percentile inference latency",
            "# TYPE nexus_latency_p50_ms gauge",
            f"nexus_latency_p50_ms {p50_ms}",
            "# HELP nexus_latency_p95_ms 95th percentile inference latency",
            "# TYPE nexus_latency_p95_ms gauge",
            f"nexus_latency_p95_ms {p95_ms}",
            "# HELP nexus_escalation_rate Ratio of tickets routed to human review",
            "# TYPE nexus_escalation_rate gauge",
            f"nexus_escalation_rate {esc_rate}",
            "# HELP nexus_fallback_activations_total Total predictions served via deterministic heuristic fallback",
            "# TYPE nexus_fallback_activations_total counter",
            f"nexus_fallback_activations_total {METRICS_COUNTERS['fallback_activations_total']}",
            "# HELP nexus_model_load_failures_total Total neural model weight load failures encountered",
            "# TYPE nexus_model_load_failures_total counter",
            f"nexus_model_load_failures_total {METRICS_COUNTERS['model_load_failures_total']}",
            "# HELP nexus_inference_timeouts_total Total inference requests terminated by timeout",
            "# TYPE nexus_inference_timeouts_total counter",
            f"nexus_inference_timeouts_total {METRICS_COUNTERS['inference_timeouts_total']}",
            "# HELP nexus_inference_invalid_outputs_total Total invalid or non-finite neural outputs caught safely",
            "# TYPE nexus_inference_invalid_outputs_total counter",
            f"nexus_inference_invalid_outputs_total {METRICS_COUNTERS['inference_invalid_outputs_total']}",
            "# HELP nexus_rate_limit_rejections_total Total requests rejected by rate limiting (HTTP 429 or strict_reject 503)",
            "# TYPE nexus_rate_limit_rejections_total counter",
            f"nexus_rate_limit_rejections_total {rl_rejs}",
            "# HELP nexus_redis_available Whether distributed Redis rate limiting is healthy (1=up, 0=down/memory)",
            "# TYPE nexus_redis_available gauge",
            f"nexus_redis_available {redis_up}",
            "# HELP nexus_active_model_info Active model version and inference mode",
            "# TYPE nexus_active_model_info gauge",
            f'nexus_active_model_info{{version="{safe_ver}",inference_mode="{inf_mode}"}} 1',
        ]
        return PlainTextResponse("\n".join(lines) + "\n")
    return stats


@app.get("/monitoring/drift", summary="Data drift detection (PSI)")
async def get_data_drift():
    """Returns language, category, and ticket length drift metrics against baseline."""
    return telemetry.compute_data_drift()


@app.get("/monitoring/alerts", summary="Operational degradation alerts")
async def get_monitoring_alerts():
    """Returns active degradation alerts."""
    stats = telemetry.get_summary_statistics()
    alerts = stats.get("active_alerts", [])
    return {
        "active_alerts": alerts,
        "status": "ALERT" if alerts else "HEALTHY",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/version", summary="API and model version")
async def get_version():
    """Returns API and Model version identifiers."""
    active_ver, active_eng = _get_runtime_snapshot()
    return {
        "system": "NEXUS-SLM",
        "api_version": "1.0.0",
        "model_version": _effective_model_version(active_ver, active_eng),
        "taxonomy_categories": len(CATEGORIES),
        "taxonomy_languages": len(LANGUAGES),
    }


@app.get("/labels", summary="Allowed taxonomy labels")
async def get_taxonomy_labels():
    """Returns the full configured classification taxonomy."""
    return {
        "categories": CATEGORIES,
        "priorities": PRIORITIES,
        "languages": LANGUAGES,
    }


@app.get("/demo/fixtures", summary="Documented synthetic demo ticket fixtures")
async def get_demo_fixtures():
    """Returns curated synthetic demo tickets across 14 categories and 3 languages."""
    fixtures_file = Path("data/demo_fixtures.json")
    if fixtures_file.exists():
        with open(fixtures_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"fixtures": []}



@app.get("/registry", summary="Model registry catalog")
async def get_model_registry():
    """Returns all registered model versions."""
    return registry.list_models()


@app.get("/experiments", summary="Recorded experiment runs")
async def get_experiments():
    """Returns all tracked experiment runs from local registry and verified five-seed artifacts."""
    records = []
    runs_file = Path("experiments/runs.json")
    if runs_file.exists():
        try:
            with open(runs_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    records.extend(loaded)
        except Exception:
            pass

    five_seed_file = Path("experiments/five_seed_results.json")
    if not records and five_seed_file.exists():
        try:
            with open(five_seed_file, "r", encoding="utf-8") as f:
                fs = json.load(f)
            for model_key, runs in (fs.get("per_model_runs") or {}).items():
                for r in runs:
                    records.append(
                        {
                            "run_id": r.get("experiment_id", f"{model_key}_s{r.get('seed')}"),
                            "run_name": f"{model_key}_seed{r.get('seed')}",
                            "status": r.get("status", "COMPLETED"),
                            "seed": r.get("seed"),
                            "metrics": (r.get("splits") or {}).get("v5_natural_test", {}).get("metrics", {}),
                        }
                    )
        except Exception:
            pass
    return records


@app.get("/benchmark", summary="Benchmark comparison table")
async def get_benchmark_table():
    """Returns the comparison matrix: Base SLM vs NEXUS-SLM vs Large LLM."""
    table = BenchmarkComparisonTable()
    return table.generate_matrix()


@app.get("/benchmark/model-comparison", summary="Detailed model comparison results")
async def get_model_comparison_benchmark():
    p = Path("experiments/artifacts/model_comparison_results.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/benchmark/quantization", summary="Quantization study results")
async def get_quantization_benchmark():
    p = Path("experiments/artifacts/quantization_benchmark.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/benchmark/latency", summary="Latency profiling breakdown")
async def get_latency_breakdown():
    p = Path("experiments/artifacts/latency_breakdown.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/benchmark/memory", summary="Memory and resident footprint profile")
async def get_memory_profile():
    p = Path("experiments/artifacts/memory_profile.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/benchmark/throughput", summary="Concurrency and throughput benchmark")
async def get_throughput_benchmark():
    p = Path("experiments/artifacts/throughput_benchmark.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/benchmark/cost", summary="Economic cost analysis")
async def get_cost_analysis():
    p = Path("experiments/artifacts/cost_analysis.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NOT_MEASURED"}


@app.get("/error-analysis", summary="Error analysis report")
async def get_error_analysis():
    p = Path("experiments/artifacts/error_analysis_report.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NO_ERROR_REPORT_GENERATED"}


@app.get("/scorecard", summary="Evaluation scorecard")
async def get_scorecard():
    p = Path("experiments/artifacts/evaluation_scorecard.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "NO_SCORECARD_GENERATED"}


@app.post(
    "/human-eval",
    dependencies=[Depends(verify_admin_access)],
    summary="Submit human audit review",
)
async def submit_human_review(review_data: HumanReviewRequest):
    return human_evaluator.record_review(
        ticket_id=review_data.ticket_id,
        text=review_data.text,
        predicted=review_data.predicted,
        ground_truth=review_data.ground_truth,
        human_judgment=review_data.human_judgment,
        reviewer_id=review_data.reviewer_id,
        notes=review_data.notes,
    )


@app.get("/evaluation/summary", summary="Unified machine-readable evaluation & governance summary")
async def get_evaluation_summary():
    """Returns verified evaluation, calibration, safety, runtime, and human eval artifacts for dashboard UI."""
    def _read(rel: str):
        p = Path(rel)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _strip_predictions(obj):
        if isinstance(obj, dict):
            return {k: _strip_predictions(v) for k, v in obj.items() if k != "predictions"}
        if isinstance(obj, list):
            return [_strip_predictions(x) for x in obj]
        return obj

    def _read_research_compact(rel: str):
        raw = _read(rel)
        return _strip_predictions(raw) if raw is not None else None

    return {
        "canonical_v4_heuristic": _read("experiments/results/canonical/canon_v4_test_heuristic.json"),
        "canonical_v4_qwen_hybrid": _read("experiments/results/canonical/canon_v4_test_qwen_hybrid.json"),
        "canonical_v3_heuristic": _read("experiments/results/canonical/canon_v3_test_heuristic.json"),
        "canonical_v3_qwen_hybrid": _read("experiments/results/canonical/canon_v3_test_qwen_hybrid.json"),
        "canonical_synthetic_heuristic": _read("experiments/results/canonical/canon_synthetic_test_heuristic.json"),
        "canonical_human_dev_heuristic": _read("experiments/results/canonical/canon_human_development_heuristic.json"),
        "baseline_ladder": _read("experiments/results/baseline_ladder_results.json"),
        "priority_research": _read("experiments/results/priority_research_results.json"),
        "dataset_v4_manifest": _read("data/v4/dataset_v4_manifest.json"),
        "dataset_v5_manifest": _read("data/v5/dataset_v5_manifest.json"),
        "heuristic_v2_synthetic": _read("experiments/results/eval_synthetic_test_refined_v2.json"),
        "heuristic_v2_human_dev": _read("experiments/results/eval_human_holdout_refined_v2.json"),
        "qwen_true_base": _read("experiments/results/eval_qwen_clean_v2_true_base.json"),
        "qwen_stacked_archive": _read("experiments/artifacts/qwen25_05b_clean_v2_lora_test_results.json"),
        "experiments_v2": _read("experiments/runs_v2.json"),
        "calibration_v2": _read("experiments/artifacts/v2_multiclass_calibration_report.json"),
        "error_taxonomy_v2": _read("experiments/artifacts/neural_error_taxonomy_v2.json"),
        "multilingual_safety_v3": _read("experiments/artifacts/multilingual_and_safety_audit_v3.json"),
        "safety_red_team_v5": _read("experiments/artifacts/safety_red_team_report_v5.json"),
        "runtime_benchmarks_v2": _read("experiments/artifacts/runtime_inference_benchmarks_v2.json"),
        "distributed_reliability": _read("experiments/artifacts/distributed_reliability_live_audit.json"),
        "human_eval_v2_status": _read("experiments/artifacts/human_eval_v2_validation_status.json"),
        "pilot_metrics": _read("experiments/artifacts/pilot_metrics.json"),
        "research_v5_index": _read("experiments/artifacts/research_v5/research_index.json"),
        "research_v5_status": _read("experiments/artifacts/research_v5/experiment_status.json"),
        "research_v5_tokenizer": _read("experiments/artifacts/research_v5/tokenizer_study.json"),
        "research_v5_classical": _read_research_compact("experiments/artifacts/research_v5/classical_baselines.json"),
        "research_v5_neural": _read_research_compact("experiments/artifacts/research_v5/model_ladder_neural.json"),
        "research_v5_ablations": _read_research_compact("experiments/artifacts/research_v5/ablations_and_curves.json"),
        "research_v5_statistical": _read("experiments/artifacts/research_v5/statistical_validation_report.json"),
        "calibrated_ensemble_v3": _read("evidence/research/calibrated_probability_ensemble_v3.json"),
        "safety_tier_eval_v3": _read("evidence/safety_eval/safety_tier_eval_report_v3.json"),
        "onnx_3way_ensemble_latency_v4": _read("evidence/performance/onnx_3way_ensemble_latency_v4.json"),
        "commercial_rights_ledger": _read("evidence/data_quality/commercial_rights_ledger.json"),
        "v5_data_quality_audit": _read("evidence/research/v5_data_quality_and_leakage_audit.json"),
        "final_readiness": _read("reports/final_closure/final_readiness.json"),
        "manifest_integrity": _MANIFEST_INTEGRITY_CACHE,
        "rate_limiter_status": get_active_rate_limiter_status(),
    }


@app.get("/human-eval", summary="Human evaluation summary")
async def get_human_eval_summary():
    return human_evaluator.compute_human_agreement()


# ===========================================================================
# API v1 Versioned Endpoints (Dual-mounted for API contract compliance)
# ===========================================================================
app.add_api_route("/api/v1/predict", predict_ticket, methods=["POST"], response_model=PredictResponse, include_in_schema=True)
app.add_api_route("/api/v1/health", health_check, methods=["GET"], response_model=HealthResponse, include_in_schema=True)
app.add_api_route("/api/v1/ready", readiness_check, methods=["GET"], include_in_schema=True)
app.add_api_route("/api/v1/model", get_model_info, methods=["GET"], response_model=ModelInfoResponse, include_in_schema=True)
app.add_api_route("/api/v1/metrics", get_metrics, methods=["GET"], include_in_schema=True)
app.add_api_route("/api/v1/monitoring/drift", get_data_drift, methods=["GET"], include_in_schema=True)
app.add_api_route("/api/v1/monitoring/alerts", get_monitoring_alerts, methods=["GET"], include_in_schema=True)
app.add_api_route("/api/v1/labels", get_taxonomy_labels, methods=["GET"], include_in_schema=True)
app.add_api_route("/api/v1/evaluation/summary", get_evaluation_summary, methods=["GET"], include_in_schema=True)

app.include_router(human_eval_v2_router)
app.include_router(human_eval_v2_router, prefix="/api/v1")


def _resolve_active_predictor():
    _, eng = _get_runtime_snapshot()
    return eng.predict if eng is not None else None


set_shadow_predictor_resolver(_resolve_active_predictor)
app.include_router(shadow_router)
app.include_router(shadow_router, prefix="/api/v1")


def start():
    """Entry point for CLI or pyproject scripts."""
    import uvicorn
    runtime_cfg = get_config()
    uvicorn.run("api.main:app", host=runtime_cfg.host, port=runtime_cfg.port, reload=False)


if __name__ == "__main__":
    start()
