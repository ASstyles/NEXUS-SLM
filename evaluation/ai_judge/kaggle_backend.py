"""Kaggle GPU open-weight Hugging Face Transformers inference backend for GAP-02A."""

from __future__ import annotations

import gc
import importlib
import inspect
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evaluation.ai_judge.adapters import (
    EXTERNAL_PROCESSING_ENV_VAR,
    BaseJudgeAdapter,
    JudgeConfig,
    is_external_processing_approved,
)
from evaluation.ai_judge.rubric import DEFAULT_RUBRIC_PATH

JSON_SYSTEM_INSTRUCTION = (
    "You are an independent, blind support-ticket evaluator. "
    "Return ONLY a single valid JSON object conforming strictly to the schema. "
    "Do not emit markdown fences, chain-of-thought, preamble, or extra keys."
)


def _safe_import_version(pkg_name: str) -> Optional[str]:
    try:
        mod = importlib.import_module(pkg_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def probe_kaggle_gpu_environment() -> Dict[str, Any]:
    """Detect CUDA GPUs, compute capability, VRAM, and required Hugging Face stack versions."""
    is_kaggle_runtime = Path("/kaggle/working").exists() or bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE"))
    torch_ver = _safe_import_version("torch")
    transformers_ver = _safe_import_version("transformers")
    accelerate_ver = _safe_import_version("accelerate")
    bitsandbytes_ver = _safe_import_version("bitsandbytes")
    hf_hub_ver = _safe_import_version("huggingface_hub")

    cuda_available = False
    cuda_version: Optional[str] = None
    device_count = 0
    devices: List[Dict[str, Any]] = []
    bf16_supported = False
    max_sm_major = 0

    if torch_ver is not None:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            device_count = int(torch.cuda.device_count())
            bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
            bf16_supported = bool(bf16_fn()) if callable(bf16_fn) else False
            for idx in range(device_count):
                cap = torch.cuda.get_device_capability(idx)
                max_sm_major = max(max_sm_major, int(cap[0]))
                try:
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                except Exception:
                    props = torch.cuda.get_device_properties(idx)
                    total_b = int(getattr(props, "total_memory", 0))
                    free_b = total_b
                devices.append(
                    {
                        "index": idx,
                        "name": str(torch.cuda.get_device_name(idx)),
                        "compute_capability": f"sm_{cap[0]}{cap[1]}",
                        "sm_major": int(cap[0]),
                        "sm_minor": int(cap[1]),
                        "total_vram_gb": round(float(total_b) / (1024**3), 2),
                        "free_vram_gb": round(float(free_b) / (1024**3), 2),
                        "native_bf16": bool(cap[0] >= 8 and bf16_supported),
                    }
                )

    if cuda_available and max_sm_major >= 8 and bf16_supported:
        recommended_precision = "bfloat16"
    elif cuda_available and max_sm_major >= 7:
        recommended_precision = "float16"
    else:
        recommended_precision = "float32"

    quantization_4bit_ready = bool(cuda_available and bitsandbytes_ver is not None and max_sm_major >= 7)
    cuda_compatible = bool(cuda_available and max_sm_major >= 7)
    ready_for_gpu_inference = bool(
        torch_ver is not None and transformers_ver is not None and accelerate_ver is not None and cuda_available
    )

    return {
        "is_kaggle_runtime": is_kaggle_runtime,
        "torch_available": torch_ver is not None,
        "torch_version": torch_ver,
        "transformers_available": transformers_ver is not None,
        "transformers_version": transformers_ver,
        "accelerate_available": accelerate_ver is not None,
        "accelerate_version": accelerate_ver,
        "bitsandbytes_available": bitsandbytes_ver is not None,
        "bitsandbytes_version": bitsandbytes_ver,
        "huggingface_hub_version": hf_hub_ver,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "cuda_compatible": cuda_compatible,
        "device_count": device_count,
        "devices": devices,
        "gpu_memory_is_per_device": True,
        "bf16_supported": bf16_supported,
        "recommended_precision": recommended_precision,
        "quantization_4bit_ready": quantization_4bit_ready,
        "ready_for_gpu_inference": ready_for_gpu_inference,
    }


def _collect_cuda_memory_gb() -> Dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "allocated_gb": None,
                "reserved_gb": None,
                "peak_allocated_gb": None,
                "peak_reserved_gb": None,
                "per_device": [],
            }
        alloc = 0
        reserved = 0
        peak_alloc = 0
        peak_res = 0
        per_device: List[Dict[str, Any]] = []
        scale = float(1024**3)
        for idx in range(torch.cuda.device_count()):
            d_alloc = int(torch.cuda.memory_allocated(idx))
            d_res = int(torch.cuda.memory_reserved(idx))
            d_peak_alloc = int(torch.cuda.max_memory_allocated(idx))
            d_peak_res = int(torch.cuda.max_memory_reserved(idx))
            alloc += d_alloc
            reserved += d_res
            peak_alloc += d_peak_alloc
            peak_res += d_peak_res
            per_device.append(
                {
                    "device": f"cuda:{idx}",
                    "allocated_gb": round(d_alloc / scale, 3),
                    "reserved_gb": round(d_res / scale, 3),
                    "peak_allocated_gb": round(d_peak_alloc / scale, 3),
                    "peak_reserved_gb": round(d_peak_res / scale, 3),
                }
            )
        return {
            "allocated_gb": round(alloc / scale, 3),
            "reserved_gb": round(reserved / scale, 3),
            "peak_allocated_gb": round(peak_alloc / scale, 3),
            "peak_reserved_gb": round(peak_res / scale, 3),
            "per_device": per_device,
        }
    except Exception:
        return {
            "allocated_gb": None,
            "reserved_gb": None,
            "peak_allocated_gb": None,
            "peak_reserved_gb": None,
            "per_device": [],
        }


def _summarize_device_map(model: Any) -> Dict[str, Any]:
    raw_map = getattr(model, "hf_device_map", None)
    if not isinstance(raw_map, dict) or not raw_map:
        dev = str(getattr(model, "device", "unknown"))
        return {
            "hf_device_map_present": False,
            "assigned_devices": [dev] if dev != "unknown" else [],
            "cpu_or_disk_offload_detected": dev in {"cpu", "disk", "meta"},
            "layer_count_by_device": {dev: 1} if dev != "unknown" else {},
        }
    counts: Dict[str, int] = {}
    for target in raw_map.values():
        key = f"cuda:{target}" if isinstance(target, int) else str(target)
        counts[key] = counts.get(key, 0) + 1
    assigned = sorted(counts.keys())
    offloaded = any(k in {"cpu", "disk", "meta"} for k in assigned)
    return {
        "hf_device_map_present": True,
        "assigned_devices": assigned,
        "cpu_or_disk_offload_detected": offloaded,
        "layer_count_by_device": counts,
    }


def _clear_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
    except Exception:
        pass


def _resolve_hf_commit_sha(model_id: str, revision: str, loaded_obj: Any = None) -> Optional[str]:
    cfg = getattr(loaded_obj, "config", None)
    commit_hash = getattr(cfg, "_commit_hash", None)
    if commit_hash:
        return str(commit_hash)
    init_kwargs = getattr(loaded_obj, "init_kwargs", None)
    if isinstance(init_kwargs, dict) and init_kwargs.get("_commit_hash"):
        return str(init_kwargs["_commit_hash"])
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_id, revision=revision)
        if getattr(info, "sha", None):
            return str(info.sha)
    except Exception:
        pass
    return None


class KaggleHFJudgeAdapter(BaseJudgeAdapter):
    """Sequential open-weight Hugging Face Transformers evaluator for Kaggle GPU runtimes."""

    error_status_label = "RUNTIME_ERROR"

    def __init__(
        self,
        config: JudgeConfig,
        *,
        rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
        max_retries: int = 2,
        seed: int = 42,
        inference_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        allow_test_transport: bool = False,
        allow_cpu_fallback: bool = False,
        allow_synthetic_only_without_external_auth: bool = False,
        cleanup_hf_cache_on_close: bool = False,
    ):
        super().__init__(
            config,
            rubric_path=rubric_path,
            max_retries=max_retries,
            allow_synthetic_only_without_external_auth=allow_synthetic_only_without_external_auth,
        )
        self.seed = int(seed)
        self.inference_fn = inference_fn
        self.allow_test_transport = bool(allow_test_transport)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.cleanup_hf_cache_on_close = bool(cleanup_hf_cache_on_close)

        self._model: Any = None
        self._tokenizer: Any = None
        self._session_open: bool = False
        self._session_stats: Dict[str, Any] = {}
        self._model_revision_resolved: Optional[str] = None
        self._tokenizer_revision_resolved: Optional[str] = None
        self._effective_dtype: Optional[str] = None
        self._effective_quantization: str = config.quantization

    def _quantization_requested(self) -> str:
        return (self.config.quantization or "none").strip().lower()

    def is_configured(self) -> bool:
        if self.inference_fn is not None and self.allow_test_transport:
            return True
        probe = probe_kaggle_gpu_environment()
        if not (probe["torch_available"] and probe["transformers_available"] and probe["accelerate_available"]):
            return False
        if not probe["cuda_available"] and not self.allow_cpu_fallback:
            return False
        qmode = self._quantization_requested()
        if qmode.startswith("4bit") or qmode.startswith("8bit"):
            if probe["cuda_available"] and not probe["bitsandbytes_available"]:
                return False
            if probe["cuda_available"] and not probe["cuda_compatible"]:
                return False
        return True

    def _missing_configuration_error(self) -> str:
        probe = probe_kaggle_gpu_environment()
        reasons: List[str] = []
        if not probe["torch_available"]:
            reasons.append("torch not installed")
        if not probe["transformers_available"]:
            reasons.append("transformers not installed")
        if not probe["accelerate_available"]:
            reasons.append("accelerate not installed")
        if not probe["cuda_available"] and not self.allow_cpu_fallback:
            reasons.append("CUDA GPU not detected")
        elif probe["cuda_available"] and not probe["cuda_compatible"]:
            reasons.append("CUDA GPU compute capability < sm_70")
        qmode = self._quantization_requested()
        if (qmode.startswith("4bit") or qmode.startswith("8bit")) and not probe["bitsandbytes_available"]:
            reasons.append(f"bitsandbytes required for quantization={self.config.quantization}")
        detail = "; ".join(reasons) if reasons else "runtime requirements unmet"
        return f"Kaggle HF runtime unavailable for judge '{self.config.judge_id}': {detail}."

    def get_status(self) -> Dict[str, Any]:
        probe = probe_kaggle_gpu_environment()
        gpu_ready = self.is_configured()
        return {
            "judge_id": self.config.judge_id,
            "provider": self.config.provider,
            "model_family": self.config.model_family,
            "model_id": self.config.model_id,
            "revision": self.config.revision,
            "tokenizer_revision": self.config.tokenizer_revision or self.config.revision,
            "quantization": self.config.quantization,
            "license_name": self.config.license_name,
            "gated": self.config.gated,
            "credentials_present": True,
            "gpu_ready": gpu_ready,
            "external_processing_approved": is_external_processing_approved(),
            "ready_for_live_calls": is_external_processing_approved() and gpu_ready,
            "cuda_available": probe["cuda_available"],
            "device_count": probe["device_count"],
        }

    def _set_deterministic_seed(self) -> None:
        random.seed(self.seed)
        try:
            import torch

            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
        except Exception:
            pass
        try:
            from transformers import set_seed

            set_seed(self.seed)
        except Exception:
            pass

    def _select_compute_dtype(self, probe: Dict[str, Any]) -> Any:
        import torch

        req = (self.config.torch_dtype or "auto").strip().lower()
        if req == "bfloat16" or req == "bf16":
            if probe["cuda_available"] and not probe["bf16_supported"]:
                return torch.float16
            return torch.bfloat16
        if req == "float16" or req == "fp16":
            return torch.float16 if probe["cuda_available"] else torch.float32
        if req == "float32" or req == "fp32":
            return torch.float32
        rec = probe["recommended_precision"]
        if rec == "bfloat16":
            return torch.bfloat16
        if rec == "float16":
            return torch.float16
        return torch.float32

    def open_session(self, *, is_test_fixture: bool = False) -> Dict[str, Any]:
        """Load one evaluator model and tokenizer onto GPU sequentially."""
        if self._session_open:
            return dict(self._session_stats)

        synthetic_exempt = self.allow_synthetic_only_without_external_auth and is_test_fixture
        if not synthetic_exempt and not is_external_processing_approved():
            raise PermissionError(
                f"External ticket processing blocked: {EXTERNAL_PROCESSING_ENV_VAR} is not 'true'."
            )
        if not self.is_configured():
            raise RuntimeError(self._missing_configuration_error())

        t_load_start = time.perf_counter()
        self._set_deterministic_seed()

        if self.inference_fn is not None and self.allow_test_transport:
            self._model_revision_resolved = self.config.revision
            self._tokenizer_revision_resolved = self.config.tokenizer_revision or self.config.revision
            self._effective_dtype = "test_fixture"
            self._effective_quantization = self.config.quantization
            self._session_open = True
            self._session_stats = {
                "judge_id": self.config.judge_id,
                "model_id": self.config.model_id,
                "model_family": self.config.model_family,
                "model_revision_requested": self.config.revision,
                "model_revision_resolved": self._model_revision_resolved,
                "tokenizer_revision_requested": self.config.tokenizer_revision or self.config.revision,
                "tokenizer_revision_resolved": self._tokenizer_revision_resolved,
                "quantization": self._effective_quantization,
                "compute_dtype": self._effective_dtype,
                "transformers_version": _safe_import_version("transformers"),
                "load_time_s": round(time.perf_counter() - t_load_start, 4),
                "inference_start_perf": time.perf_counter(),
                "samples_evaluated": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "vram_before_load": _collect_cuda_memory_gb(),
                "vram_after_load": _collect_cuda_memory_gb(),
                "gpu_assignment": {"hf_device_map_present": False, "assigned_devices": [], "cpu_or_disk_offload_detected": False, "layer_count_by_device": {}},
            }
            return dict(self._session_stats)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _clear_cuda_memory()
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(idx)
        vram_before_load = _collect_cuda_memory_gb()

        probe = probe_kaggle_gpu_environment()
        compute_dtype = self._select_compute_dtype(probe)
        self._effective_dtype = str(compute_dtype).replace("torch.", "")

        tok_rev = self.config.tokenizer_revision or self.config.revision
        # Verify Hugging Face repository and pinned commit SHA before downloading weights
        hub_verified_sha: Optional[str] = None
        if len(self.config.revision) == 40:
            from huggingface_hub import HfApi

            info = HfApi().model_info(self.config.model_id, revision=self.config.revision)
            hub_verified_sha = getattr(info, "sha", None)
            if hub_verified_sha and hub_verified_sha != self.config.revision:
                raise RuntimeError(
                    f"Pinned revision mismatch for {self.config.model_id}: "
                    f"expected {self.config.revision}, Hub reported {hub_verified_sha}."
                )

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=tok_rev,
            trust_remote_code=self.config.trust_remote_code,
        )
        if getattr(self._tokenizer, "pad_token", None) is None:
            eos = getattr(self._tokenizer, "eos_token", None)
            if eos is not None:
                self._tokenizer.pad_token = eos

        qmode = self._quantization_requested()
        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if probe["cuda_available"]:
            dm_req = (self.config.device_map or "auto").strip().lower()
            if dm_req in {"cuda:0", "gpu0", "0"}:
                model_kwargs["device_map"] = {"": 0}
            elif dm_req in {"cuda:1", "gpu1", "1"}:
                model_kwargs["device_map"] = {"": 1}
            else:
                model_kwargs["device_map"] = self.config.device_map
        if qmode in {"4bit", "4bit_nf4", "nf4"} and probe["cuda_available"]:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            self._effective_quantization = "4bit_nf4"
        elif qmode in {"8bit", "int8"} and probe["cuda_available"]:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            self._effective_quantization = "8bit"
        else:
            self._effective_quantization = self._effective_dtype

        # Prefer `dtype` when supported by newer transformers, falling back to `torch_dtype`.
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                torch_dtype=compute_dtype,
                **model_kwargs,
            )
        except TypeError:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                dtype=compute_dtype,
                **model_kwargs,
            )
        self._model.eval()

        self._model_revision_resolved = _resolve_hf_commit_sha(
            self.config.model_id, self.config.revision, self._model
        ) or hub_verified_sha
        self._tokenizer_revision_resolved = _resolve_hf_commit_sha(
            self.config.model_id, tok_rev, self._tokenizer
        ) or self._model_revision_resolved

        load_time_s = round(time.perf_counter() - t_load_start, 4)
        self._session_open = True
        self._session_stats = {
            "judge_id": self.config.judge_id,
            "model_id": self.config.model_id,
            "model_family": self.config.model_family,
            "download_status": "DOWNLOADED_AND_VERIFIED",
            "loading_status": "LOADED_OK",
            "model_revision_requested": self.config.revision,
            "model_revision_resolved": self._model_revision_resolved,
            "tokenizer_revision_requested": tok_rev,
            "tokenizer_revision_resolved": self._tokenizer_revision_resolved,
            "quantization": self._effective_quantization,
            "compute_dtype": self._effective_dtype,
            "trust_remote_code": self.config.trust_remote_code,
            "transformers_version": probe["transformers_version"],
            "accelerate_version": probe["accelerate_version"],
            "bitsandbytes_version": probe["bitsandbytes_version"],
            "load_time_s": load_time_s,
            "inference_start_perf": time.perf_counter(),
            "samples_evaluated": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "vram_before_load": vram_before_load,
            "vram_after_load": _collect_cuda_memory_gb(),
            "gpu_assignment": _summarize_device_map(self._model),
        }
        return dict(self._session_stats)

    def close_session(self) -> Optional[Dict[str, Any]]:
        """Release loaded model/tokenizer and report peak GPU memory and throughput."""
        if not self._session_open:
            return None

        t_unload_start = time.perf_counter()
        inf_start = float(self._session_stats.pop("inference_start_perf", t_unload_start))
        inference_wall_time_s = round(max(0.0, t_unload_start - inf_start), 4)
        vram_before_unload = _collect_cuda_memory_gb()

        self._model = None
        self._tokenizer = None
        _clear_cuda_memory()
        vram_after_unload = _collect_cuda_memory_gb()

        if self.cleanup_hf_cache_on_close and self.inference_fn is None:
            try:
                import shutil
                from huggingface_hub.constants import HF_HUB_CACHE

                repo_cache = Path(HF_HUB_CACHE) / f"models--{self.config.model_id.replace('/', '--')}"
                if repo_cache.exists():
                    shutil.rmtree(repo_cache, ignore_errors=True)
            except Exception:
                pass

        before_alloc = (self._session_stats.get("vram_before_load") or {}).get("allocated_gb")
        after_alloc = vram_after_unload.get("allocated_gb")
        vram_delta = (
            round(float(after_alloc) - float(before_alloc), 3)
            if (before_alloc is not None and after_alloc is not None)
            else None
        )
        memory_released_cleanly = (vram_delta is not None and vram_delta <= 0.15) if after_alloc is not None else None

        total_out = int(self._session_stats.get("total_output_tokens") or 0)
        tok_per_s = round(total_out / inference_wall_time_s, 2) if inference_wall_time_s > 0 and total_out > 0 else 0.0
        summary = {
            **self._session_stats,
            "use_cache_override": self.config.use_cache,
            "inference_wall_time_s": inference_wall_time_s,
            "unload_time_s": round(time.perf_counter() - t_unload_start, 4),
            "output_tokens_per_second": tok_per_s,
            "vram_before_unload": vram_before_unload,
            "vram_after_unload": vram_after_unload,
            "vram_delta_after_unload_gb": vram_delta,
            "memory_released_cleanly": memory_released_cleanly,
        }
        self._session_open = False
        self._session_stats = {}
        return summary

    def _format_chat_prompt(self, prompt: str, attempt: int, last_error: Optional[str] = None) -> str:
        user_content = prompt
        if attempt > 1:
            err_hint = f" Specific validation error: {last_error[:240]}" if last_error else ""
            user_content += (
                "\n\nRETRY REMINDER: Your previous output failed strict JSON schema validation."
                + err_hint
                + " If you are classifying the ticket, set abstained=false and provide valid non-null "
                "predicted_category, predicted_priority, and requires_human. ONLY if intent is genuinely "
                "unidentifiable, set abstained=true with predicted_category=null, predicted_priority=null, "
                "requires_human=null (never put 'abstained' as predicted_category). Return ONE JSON object only."
            )
        tok = self._tokenizer
        if tok is not None and getattr(tok, "chat_template", None):
            messages = [
                {"role": "system", "content": JSON_SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_content},
            ]
            try:
                return str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            except Exception:
                return str(
                    tok.apply_chat_template(
                        [{"role": "user", "content": f"{JSON_SYSTEM_INSTRUCTION}\n\n{user_content}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return f"{JSON_SYSTEM_INSTRUCTION}\n\n{user_content}"

    def _invoke_attempt(self, prompt: str, attempt: int, last_error: Optional[str]) -> Dict[str, Any]:
        if not self._session_open:
            self.open_session()

        if self.inference_fn is not None and self.allow_test_transport:
            sig = inspect.signature(self.inference_fn)
            if len(sig.parameters) >= 3:
                resp = dict(self.inference_fn(self.config, prompt, attempt))
            else:
                resp = dict(self.inference_fn(self.config, prompt))
            self._session_stats["samples_evaluated"] = int(self._session_stats.get("samples_evaluated", 0)) + (
                1 if attempt == 1 else 0
            )
            self._session_stats["total_input_tokens"] = int(self._session_stats.get("total_input_tokens", 0)) + int(
                resp.get("input_tokens") or 0
            )
            self._session_stats["total_output_tokens"] = int(self._session_stats.get("total_output_tokens", 0)) + int(
                resp.get("output_tokens") or 0
            )
            resp.setdefault("model_version_reported", f"{self.config.model_id}@{self._model_revision_resolved or self.config.revision}")
            resp.setdefault(
                "metadata",
                {
                    "model_revision_requested": self.config.revision,
                    "model_revision_resolved": self._model_revision_resolved,
                    "tokenizer_revision_resolved": self._tokenizer_revision_resolved,
                    "quantization": self._effective_quantization,
                },
            )
            return resp

        import torch

        formatted = self._format_chat_prompt(prompt, attempt, last_error=last_error)
        inputs = self._tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_input_tokens,
        )
        target_device = getattr(self._model, "device", None)
        if target_device is None:
            target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._tokenizer.eos_token_id
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(self.config.max_tokens),
            "pad_token_id": pad_id,
        }
        if self.config.use_cache is not None:
            gen_kwargs["use_cache"] = bool(self.config.use_cache)
        if float(self.config.temperature) <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(self.config.temperature)

        try:
            with torch.inference_mode():
                outputs = self._model.generate(**inputs, **gen_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                _clear_cuda_memory()
            raise

        gen_ids = outputs[0][input_len:]
        output_len = int(gen_ids.shape[0])
        raw_text = str(self._tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()

        self._session_stats["samples_evaluated"] = int(self._session_stats.get("samples_evaluated", 0)) + (
            1 if attempt == 1 else 0
        )
        self._session_stats["total_input_tokens"] = int(self._session_stats.get("total_input_tokens", 0)) + input_len
        self._session_stats["total_output_tokens"] = int(self._session_stats.get("total_output_tokens", 0)) + output_len

        rev_tag = (self._model_revision_resolved or self.config.revision)[:12]
        return {
            "raw_text": raw_text,
            "model_version_reported": f"{self.config.model_id}@{rev_tag}",
            "input_tokens": input_len,
            "output_tokens": output_len,
            "metadata": {
                "model_revision_requested": self.config.revision,
                "model_revision_resolved": self._model_revision_resolved,
                "tokenizer_revision_requested": self.config.tokenizer_revision or self.config.revision,
                "tokenizer_revision_resolved": self._tokenizer_revision_resolved,
                "quantization": self._effective_quantization,
                "compute_dtype": self._effective_dtype,
            },
        }
