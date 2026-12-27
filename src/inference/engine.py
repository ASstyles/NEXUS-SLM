"""Inference engine for NEXUS-SLM with latency tracking and confidence scoring."""

import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
from src.data.schemas import TriagePrediction
from src.inference.parser import OutputParser
from src.inference.rules import detect_language
from src.models.prompt_formatter import PromptFormatter
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.logger import get_logger

logger = get_logger(__name__)


def configure_cpu_threads(num_threads: Optional[int] = None) -> int:
    """Configure PyTorch intra/inter-op CPU threads (defaulting to physical P-core cap <= 4)."""
    if num_threads is None:
        env_val = os.getenv("NEXUS_CPU_THREADS", "").strip()
        if env_val:
            num_threads = int(env_val)
        else:
            num_threads = min(4, max(1, os.cpu_count() or 1))
    resolved = max(1, int(num_threads))
    torch.set_num_threads(resolved)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return resolved


class InferenceEngine:
    """Runs structured support ticket triage inference with real-time latency and confidence."""

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        model_version: str = "nexus-v1.0",
        max_new_tokens: int = 60,
        temperature: float = 0.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_version = model_version
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.parser = OutputParser()

    def _compute_confidence(self, scores: Tuple[torch.Tensor, ...]) -> Optional[float]:
        """
        Computes mean token confidence across generated tokens using softmax probabilities.
        Returns None when scores are missing, non-finite, or cannot be computed.
        """
        if not scores:
            return None
        try:
            probs = []
            for step_logits in scores:
                if not torch.isfinite(step_logits).all():
                    return None
                step_prob = torch.softmax(step_logits[0], dim=-1)
                max_prob = float(torch.max(step_prob).item())
                if not math.isfinite(max_prob) or not (0.0 <= max_prob <= 1.0):
                    return None
                probs.append(max_prob)
            if probs:
                mean_prob = sum(probs) / len(probs)
                if math.isfinite(mean_prob) and 0.0 <= mean_prob <= 1.0:
                    return round(mean_prob, 4)
        except Exception as e:
            logger.warning(f"Confidence computation fallback: {e}")
        return None

    def close(self) -> None:
        """Release model and tokenizer references deterministically during shutdown."""
        self.model = None
        self.tokenizer = None

    def predict(self, text: str) -> TriagePrediction:
        """
        Processes a single customer support ticket and returns structured triage prediction.
        Measures exact wall-clock latency.
        """
        start_time = time.perf_counter()
        model = self.model
        tokenizer = self.tokenizer

        # Handle case where model is not initialized (e.g. unit test or pre-load test)
        if model is None or tokenizer is None:
            raise RuntimeError(
                "InferenceEngine model is not loaded. Load a model before executing inference."
            )

        # 1. Format ChatML prompt
        prompt = PromptFormatter.format_prompt(text, tokenizer=tokenizer)

        if hasattr(model, "create_completion"):
            can_logprobs = getattr(model, "logits_all", getattr(model, "_logits_all", False))
            res = model(
                prompt,
                max_tokens=self.max_new_tokens,
                stop=["<|im_end|>", "<|endoftext|>"],
                temperature=self.temperature if self.temperature > 0 else 0.0,
                logprobs=1 if can_logprobs else None,
            )
            choice = res["choices"][0]
            raw_text = choice["text"].strip()
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            if can_logprobs and choice.get("logprobs"):
                token_logprobs = choice.get("logprobs", {}).get("token_logprobs", [])
                probs = [math.exp(lp) for lp in token_logprobs if lp is not None and math.isfinite(float(lp))]
                mean_lp = (sum(probs) / len(probs)) if probs else None
                confidence = (
                    round(mean_lp, 4)
                    if (mean_lp is not None and math.isfinite(mean_lp) and 0.0 <= mean_lp <= 1.0)
                    else None
                )
            else:
                confidence = None
        else:
            # 2. Tokenize
            inputs = tokenizer(prompt, return_tensors="pt")
            if hasattr(model, "parameters"):
                try:
                    device = next(model.parameters()).device
                except (StopIteration, TypeError):
                    device = getattr(model, "device", torch.device("cpu"))
            else:
                device = getattr(model, "device", torch.device("cpu"))
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_length = inputs["input_ids"].shape[1]

            # 3. Model Generation
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=(self.temperature > 0),
                    temperature=self.temperature if self.temperature > 0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            # 4. Extract generated tokens
            generated_tokens = output.sequences[0][prompt_length:]
            raw_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            confidence = self._compute_confidence(output.scores)

        # 5. Parse and strictly validate JSON
        is_valid, parsed_data, err = self.parser.parse_and_validate(raw_text)

        if not is_valid or parsed_data is None:
            logger.warning(f"Structured output parse error: {err}. Raw output: '{raw_text}'")
            # Never fabricate missing fields; record invalid state
            return TriagePrediction(
                category="general_query",  # Safe triage fallback
                priority="medium",
                language="english",
                requires_human=True,  # Always escalate on parse failure
                confidence=None,
                latency_ms=latency_ms,
                model_version=self.model_version,
                raw_output=raw_text,
                is_valid=False,
                error_message=err,
            )

        return TriagePrediction(
            category=parsed_data["category"],
            priority=parsed_data["priority"],
            language=parsed_data["language"],
            requires_human=parsed_data["requires_human"],
            confidence=confidence,
            latency_ms=latency_ms,
            model_version=self.model_version,
            raw_output=raw_text,
            is_valid=True,
            raw_parsed=parsed_data,
        )


class ClassifierInferenceEngine:
    """Real PyTorch / ONNX Runtime CPU inference engine for ScriptAwareDualStreamClassifier."""

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        model_version: str = "nexus-dual-stream-v1",
        max_len: int = 128,
        abstain_threshold: float = 0.55,
        device: Optional[torch.device] = None,
        max_bytes: Optional[int] = None,
        max_chars: Optional[int] = None,
        onnx_session: Optional[Any] = None,
        temperature_cat: float = 1.0,
        temperature_prio: float = 1.0,
        cpu_threads: Optional[int] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.onnx_session = onnx_session
        self.model_version = model_version
        self.max_len = max(1, int(max_len))
        # Match MultilingualTicketDataset training defaults (max_len=128 -> max_bytes=512, max_chars=256)
        self.max_bytes = max(1, int(max_bytes)) if max_bytes is not None else max(512, self.max_len * 4)
        self.max_chars = max(1, int(max_chars)) if max_chars is not None else max(256, self.max_len * 2)
        self.abstain_threshold = abstain_threshold
        self.temperature_cat = max(0.1, min(10.0, float(temperature_cat)))
        self.temperature_prio = max(0.1, min(10.0, float(temperature_prio)))
        self.device = device or torch.device("cpu")
        self.cpu_threads = configure_cpu_threads(cpu_threads) if cpu_threads is not None else None
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()
            if hasattr(self.model, "get_buffer"):
                try:
                    self.temperature_cat = max(
                        0.1, min(10.0, float(self.model.get_buffer("temperature_cat").item()))
                    )
                    self.temperature_prio = max(
                        0.1, min(10.0, float(self.model.get_buffer("temperature_prio").item()))
                    )
                except Exception:
                    pass

    @staticmethod
    def _create_ort_session(onnx_path: Path, cpu_threads: int = 4) -> Any:
        """Create a tuned CPU ONNX Runtime InferenceSession (graph opt + P-core intra-op threads)."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(cpu_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        version_name: str,
        max_model_bytes: int = 2 * 1024 * 1024 * 1024,
        device: Optional[torch.device] = None,
        cpu_threads: Optional[int] = None,
        prefer_onnx: Optional[bool] = None,
    ) -> "ClassifierInferenceEngine":
        """Load ScriptAwareDualStreamClassifier (ONNX Runtime FP32 if present, else tuned PyTorch)."""
        from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier

        ckpt_dir = Path(checkpoint_dir)
        cfg_path = ckpt_dir / "classifier_config.json"
        weights_path = ckpt_dir / "classifier_checkpoint.pt"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing classifier_config.json in {ckpt_dir}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        encoder = None
        tokenizer = None
        ablation_mode = str(cfg.get("ablation_mode", "full"))
        fusion_type = str(cfg.get("fusion_type", "gated"))
        hidden_size = int(cfg.get("hidden_size", 256))
        proj_dim = int(cfg.get("proj_dim", 256))
        max_len = max(1, int(cfg.get("max_len", 128)))
        max_bytes = cfg.get("max_bytes")
        max_chars = cfg.get("max_chars")
        abstain_threshold = float(cfg.get("abstain_threshold", 0.55))

        if cpu_threads is None:
            env_threads = os.getenv("NEXUS_CPU_THREADS", "").strip()
            resolved_threads = int(env_threads) if env_threads else min(4, max(1, os.cpu_count() or 1))
        else:
            resolved_threads = max(1, int(cpu_threads))
        use_onnx = (
            os.getenv("NEXUS_PREFER_ONNX_RUNTIME", "true").strip().lower() in ("true", "1", "yes")
            if prefer_onnx is None
            else bool(prefer_onnx)
        )

        enc_subdir = ckpt_dir / "encoder"
        tok_subdir = ckpt_dir / "tokenizer"
        enc_source = str(enc_subdir) if enc_subdir.exists() else str(cfg.get("encoder_repo", ""))
        local_only = enc_subdir.exists() or bool(cfg.get("local_files_only", True))
        tok_source = str(tok_subdir) if tok_subdir.exists() else enc_source
        explicit_rev = cfg.get("hf_resolved_revision")

        if ablation_mode not in ("char_script_only", "char_only", "script_only"):
            from transformers import AutoTokenizer
            from src.models.loader import resolve_hf_revision

            tok_rev = resolve_hf_revision(tok_source, explicit_revision=explicit_rev)
            tokenizer = AutoTokenizer.from_pretrained(
                tok_source, revision=tok_rev, local_files_only=local_only, trust_remote_code=False
            )

        onnx_candidate = next(
            (ckpt_dir / name for name in ("model_fp32.onnx", "model.onnx") if (ckpt_dir / name).exists()),
            None,
        )
        if use_onnx and onnx_candidate is not None and (device is None or device.type == "cpu"):
            onnx_size = onnx_candidate.stat().st_size
            if onnx_size <= 0 or onnx_size > max_model_bytes:
                raise ValueError(
                    f"ONNX model size {onnx_size} bytes outside allowed (1, {max_model_bytes}] bounds"
                )
            t_cat = float(cfg.get("temperature_cat", 1.0))
            t_prio = float(cfg.get("temperature_prio", 1.0))
            calib_file = ckpt_dir / "calibration.json"
            if calib_file.exists():
                try:
                    calib_data = json.loads(calib_file.read_text(encoding="utf-8"))
                    t_cat = float(calib_data.get("temperature_cat", t_cat))
                    t_prio = float(calib_data.get("temperature_prio", t_prio))
                except Exception:
                    pass
            try:
                ort_sess = cls._create_ort_session(onnx_candidate, cpu_threads=resolved_threads)
                logger.info(
                    f"Loaded tuned ONNX Runtime FP32 session from {onnx_candidate} "
                    f"(intra_op_num_threads={resolved_threads})."
                )
                return cls(
                    model=None,
                    tokenizer=tokenizer,
                    onnx_session=ort_sess,
                    model_version=version_name,
                    max_len=max_len,
                    abstain_threshold=abstain_threshold,
                    device=torch.device("cpu"),
                    max_bytes=int(max_bytes) if max_bytes is not None else None,
                    max_chars=int(max_chars) if max_chars is not None else None,
                    temperature_cat=t_cat,
                    temperature_prio=t_prio,
                    cpu_threads=resolved_threads,
                )
            except Exception as ort_exc:
                logger.warning(
                    f"ONNX Runtime load failed for {onnx_candidate}; falling back to PyTorch checkpoint: {ort_exc}"
                )

        if not weights_path.exists():
            raise FileNotFoundError(f"Missing classifier_checkpoint.pt in {ckpt_dir}")
        weight_size = weights_path.stat().st_size
        if weight_size <= 0 or weight_size > max_model_bytes:
            raise ValueError(
                f"Classifier checkpoint size {weight_size} bytes outside allowed (1, {max_model_bytes}] bounds"
            )

        if ablation_mode not in ("char_script_only", "char_only", "script_only"):
            from transformers import AutoConfig, AutoModel
            from src.models.loader import resolve_hf_revision

            enc_rev = resolve_hf_revision(enc_source, explicit_revision=explicit_rev)
            enc_cfg = AutoConfig.from_pretrained(
                enc_source, revision=enc_rev, local_files_only=local_only, trust_remote_code=False
            )
            hidden_size = int(getattr(enc_cfg, "hidden_size", hidden_size))
            if cfg.get("init_encoder_from_config_only"):
                encoder = AutoModel.from_config(enc_cfg)
            else:
                encoder = AutoModel.from_pretrained(
                    enc_source,
                    revision=enc_rev,
                    local_files_only=local_only,
                    torch_dtype=torch.float32,
                    trust_remote_code=False,
                )

        model = ScriptAwareDualStreamClassifier(
            encoder=encoder,
            hidden_size=hidden_size,
            num_categories=int(cfg.get("num_categories", len(CATEGORIES))),
            num_priorities=int(cfg.get("num_priorities", len(PRIORITIES))),
            fusion_type=fusion_type,
            ablation_mode=ablation_mode,
            proj_dim=proj_dim,
            dropout=float(cfg.get("dropout", 0.0)),
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("Invalid classifier checkpoint format")

        if "model_state_dict" in state:
            model_state = state["model_state_dict"]
            if not isinstance(model_state, dict):
                raise ValueError("Invalid classifier model_state_dict format")
            model.load_state_dict(model_state, strict=True)
        elif "trainable_state_dict" in state:
            trainable_state = state["trainable_state_dict"]
            if not isinstance(trainable_state, dict):
                raise ValueError("Invalid classifier trainable_state_dict format")
            if model.encoder is not None and any(
                k.startswith("encoder.base_model.") for k in trainable_state
            ):
                from nexus.research_runner import _attach_fp32_lora

                adaptation_mode = str(cfg.get("adaptation_mode") or state.get("adaptation_mode") or "lora_r16")
                r_val = 8 if adaptation_mode in ("lora", "lora_r8") else 16
                all_proj = adaptation_mode not in ("lora", "lora_r8")
                model.encoder = _attach_fp32_lora(
                    model.encoder,
                    str(cfg.get("encoder_repo") or state.get("encoder_repo") or ""),
                    r=r_val,
                    all_proj=all_proj,
                )
            incompat = model.load_state_dict(trainable_state, strict=False)
            if incompat.unexpected_keys:
                raise ValueError(
                    f"Unexpected keys in trainable_state_dict: {incompat.unexpected_keys[:5]}"
                )
            if model.encoder is not None and hasattr(model.encoder, "merge_and_unload"):
                merge_fn = getattr(model.encoder, "merge_and_unload")
                model.encoder = merge_fn()
            model_state = trainable_state
        else:
            model_state = state
            model.load_state_dict(model_state, strict=True)

        if "temperature_cat" in state and "temperature_cat" not in model_state:
            model.get_buffer("temperature_cat").fill_(float(state["temperature_cat"]))
        if "temperature_prio" in state and "temperature_prio" not in model_state:
            model.get_buffer("temperature_prio").fill_(float(state["temperature_prio"]))
        return cls(
            model=model,
            tokenizer=tokenizer,
            model_version=version_name,
            max_len=max_len,
            abstain_threshold=abstain_threshold,
            device=device,
            max_bytes=int(max_bytes) if max_bytes is not None else None,
            max_chars=int(max_chars) if max_chars is not None else None,
            cpu_threads=resolved_threads if (device is None or device.type == "cpu") else None,
        )

    def export_onnx(self, output_path: Path | str, opset_version: int = 14) -> Path:
        """Export the loaded PyTorch ScriptAwareDualStreamClassifier to FP32 ONNX format."""
        from src.models.multilingual_dual_stream import (
            encode_unicode_chars_batch,
            encode_utf8_bytes_batch,
            extract_script_linguistic_features,
        )

        if self.model is None:
            raise RuntimeError("Cannot export ONNX without a loaded PyTorch model.")
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        base_model = self.model
        base_model.eval()

        class _ExportWrapper(torch.nn.Module):
            def __init__(self, inner: Any):
                super().__init__()
                self.inner = inner

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                byte_ids: torch.Tensor,
                byte_mask: torch.Tensor,
                script_feats: torch.Tensor,
                char_ids: torch.Tensor,
                char_mask: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                out = self.inner(input_ids, attention_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
                return out["cat_logits"], out["prio_logits"], out["risk_logit"]

        wrapper = _ExportWrapper(base_model).cpu()
        wrapper.eval()
        sample = "Sample support ticket for ONNX export."
        if self.tokenizer is not None:
            enc = self.tokenizer([sample], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
        else:
            input_ids = torch.zeros((1, 4), dtype=torch.long)
            attention_mask = torch.ones((1, 4), dtype=torch.long)
        byte_ids, byte_mask = encode_utf8_bytes_batch([sample], max_bytes=self.max_bytes)
        char_ids, char_mask = encode_unicode_chars_batch([sample], max_chars=self.max_chars)
        script_feats = torch.tensor(extract_script_linguistic_features([sample]), dtype=torch.float32)

        kwargs: Dict[str, Any] = {
            "input_names": ["input_ids", "attention_mask", "byte_ids", "byte_mask", "script_feats", "char_ids", "char_mask"],
            "output_names": ["cat_logits", "prio_logits", "risk_logit"],
            "dynamic_axes": {
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "byte_ids": {0: "batch"},
                "byte_mask": {0: "batch"},
                "script_feats": {0: "batch"},
                "char_ids": {0: "batch"},
                "char_mask": {0: "batch"},
            },
            "opset_version": opset_version,
            "do_constant_folding": True,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kwargs["dynamo"] = False

        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask),
            str(dest),
            **kwargs,
        )
        return dest

    def _build_calibrated_prediction(
        self,
        *,
        text: str,
        cat_logits_np: np.ndarray,
        prio_logits_np: np.ndarray,
        risk_logit_val: float,
        t0: float,
    ) -> TriagePrediction:
        """Apply temperature scaling, finite checks, and structured output assembly."""
        if not (
            np.isfinite(cat_logits_np).all()
            and np.isfinite(prio_logits_np).all()
            and math.isfinite(risk_logit_val)
        ):
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return TriagePrediction(
                category="general_query",
                priority="medium",
                language=detect_language(text),
                requires_human=True,
                confidence=None,
                latency_ms=latency_ms,
                model_version=self.model_version,
                raw_output="NON_FINITE_LOGITS",
                is_valid=False,
                error_message="Non-finite neural logits detected during inference.",
            )

        scaled_cat = cat_logits_np / self.temperature_cat
        scaled_cat = scaled_cat - np.max(scaled_cat)
        exp_cat = np.exp(scaled_cat)
        cat_probs = exp_cat / np.sum(exp_cat)

        scaled_prio = prio_logits_np / self.temperature_prio
        scaled_prio = scaled_prio - np.max(scaled_prio)
        exp_prio = np.exp(scaled_prio)
        prio_probs = exp_prio / np.sum(exp_prio)

        cat_idx = int(np.argmax(cat_probs))
        prio_idx = int(np.argmax(prio_probs))
        conf_val = float(np.max(cat_probs))
        # Clamp exponent argument for numerical stability before sigmoid
        clamped_risk = max(-60.0, min(60.0, float(risk_logit_val)))
        risk_prob = 1.0 / (1.0 + math.exp(-clamped_risk))
        abstain = bool(conf_val < self.abstain_threshold or risk_prob >= 0.5)

        if not (math.isfinite(conf_val) and 0.0 <= conf_val <= 1.0 and math.isfinite(risk_prob)):
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return TriagePrediction(
                category="general_query",
                priority="medium",
                language=detect_language(text),
                requires_human=True,
                confidence=None,
                latency_ms=latency_ms,
                model_version=self.model_version,
                raw_output="INVALID_CALIBRATED_CONFIDENCE",
                is_valid=False,
                error_message="Non-finite calibrated probability produced.",
            )

        category = CATEGORIES[cat_idx] if 0 <= cat_idx < len(CATEGORIES) else "general_query"
        priority = PRIORITIES[prio_idx] if 0 <= prio_idx < len(PRIORITIES) else "medium"
        language = detect_language(text)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        rounded_conf = round(conf_val, 4)

        raw_parsed = {
            "category": category,
            "priority": priority,
            "language": language,
            "requires_human": abstain,
            "_raw_category": category,
            "_raw_priority": priority,
            "_raw_language": language,
            "_calibrated_confidence": rounded_conf,
            "_risk_prob": round(risk_prob, 4),
        }
        return TriagePrediction(
            category=category,
            priority=priority,
            language=language,
            requires_human=abstain,
            confidence=rounded_conf,
            latency_ms=latency_ms,
            model_version=self.model_version,
            raw_output=json.dumps(
                {"category": category, "priority": priority, "language": language, "confidence": rounded_conf}
            ),
            is_valid=True,
            raw_parsed=raw_parsed,
        )

    def predict(self, text: str) -> TriagePrediction:
        """Execute deterministic neural classifier forward pass (ORT FP32 or PyTorch inference_mode)."""
        from src.models.multilingual_dual_stream import (
            encode_unicode_chars_batch,
            encode_utf8_bytes_batch,
            extract_script_linguistic_features,
        )

        model = self.model
        ort_sess = self.onnx_session
        tokenizer = self.tokenizer
        if model is None and ort_sess is None:
            raise RuntimeError("ClassifierInferenceEngine model is not loaded.")

        t0 = time.perf_counter()
        ablation_mode = str(getattr(model, "ablation_mode", "full")) if model is not None else "full"
        if ort_sess is not None:
            # Preserve configured static/dynamic widths expected by exported ONNX graphs.
            byte_ids, byte_mask = encode_utf8_bytes_batch([text], max_bytes=self.max_bytes)
            char_ids, char_mask = encode_unicode_chars_batch([text], max_chars=self.max_chars)
            script_np = extract_script_linguistic_features([text])
            if tokenizer is not None:
                enc = tokenizer(
                    [text],
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="np",
                )
                in_ids_np = enc["input_ids"].astype(np.int64)
                att_mask_np = enc["attention_mask"].astype(np.int64)
            else:
                in_ids_np = np.zeros((1, 1), dtype=np.int64)
                att_mask_np = np.ones((1, 1), dtype=np.int64)
            all_feeds = {
                "input_ids": in_ids_np,
                "attention_mask": att_mask_np,
                "byte_ids": byte_ids.numpy().astype(np.int64),
                "byte_mask": byte_mask.numpy().astype(np.float32),
                "script_feats": np.asarray(script_np, dtype=np.float32),
                "char_ids": char_ids.numpy().astype(np.int64),
                "char_mask": char_mask.numpy().astype(np.float32),
            }
            if hasattr(ort_sess, "get_inputs"):
                expected_inputs = {inp.name for inp in ort_sess.get_inputs()}
                feed_dict = {k: v for k, v in all_feeds.items() if k in expected_inputs}
            else:
                feed_dict = all_feeds
            c_log, p_log, r_log = ort_sess.run(None, feed_dict)
            return self._build_calibrated_prediction(
                text=text,
                cat_logits_np=np.asarray(c_log, dtype=np.float64).reshape(-1),
                prio_logits_np=np.asarray(p_log, dtype=np.float64).reshape(-1),
                risk_logit_val=float(np.asarray(r_log).reshape(-1)[0]),
                t0=t0,
            )

        assert model is not None
        # Optimization: skip byte/char/script streams when unused (encoder_only), and tightly bound
        # dynamic sequence lengths on CPU/GPU instead of unconditionally unrolling BiGRUs to 512+256.
        use_char = ablation_mode in ("full", "encoder_char", "char_script_only", "char_only")
        use_script = ablation_mode in ("full", "encoder_script", "char_script_only", "script_only")
        if use_char:
            dyn_bytes = min(self.max_bytes, max(16, len(text.encode("utf-8")) + 2))
            dyn_chars = min(self.max_chars, max(16, len(text) + 2))
            byte_ids, byte_mask = encode_utf8_bytes_batch([text], max_bytes=dyn_bytes)
            char_ids, char_mask = encode_unicode_chars_batch([text], max_chars=dyn_chars)
        else:
            byte_ids = torch.zeros((1, 1), dtype=torch.long)
            byte_mask = torch.zeros((1, 1), dtype=torch.float32)
            char_ids = torch.zeros((1, 1), dtype=torch.long)
            char_mask = torch.zeros((1, 1), dtype=torch.float32)
        if use_script:
            script_np = extract_script_linguistic_features([text])
        else:
            script_np = np.zeros((1, 16), dtype=np.float32)
        if tokenizer is not None:
            enc_pt = tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids = enc_pt["input_ids"].to(self.device)
            attention_mask = enc_pt["attention_mask"].to(self.device)
        else:
            input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            attention_mask = torch.ones((1, 1), dtype=torch.long, device=self.device)

        script_feats = torch.tensor(script_np, dtype=torch.float32, device=self.device)

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                byte_ids=byte_ids.to(self.device),
                byte_mask=byte_mask.to(self.device),
                script_feats=script_feats,
                char_ids=char_ids.to(self.device),
                char_mask=char_mask.to(self.device),
            )

        cat_logits = outputs["cat_logits"]
        prio_logits = outputs["prio_logits"]
        risk_logit = outputs["risk_logit"]
        if not (
            torch.isfinite(cat_logits).all()
            and torch.isfinite(prio_logits).all()
            and torch.isfinite(risk_logit).all()
        ):
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return TriagePrediction(
                category="general_query",
                priority="medium",
                language=detect_language(text),
                requires_human=True,
                confidence=None,
                latency_ms=latency_ms,
                model_version=self.model_version,
                raw_output="NON_FINITE_LOGITS",
                is_valid=False,
                error_message="Non-finite neural logits detected during inference.",
            )

        cal = model.calibrated_outputs(outputs, abstain_threshold=self.abstain_threshold)
        cat_idx = int(torch.argmax(cal["cat_probs"][0]).item())
        prio_idx = int(torch.argmax(cal["prio_probs"][0]).item())
        conf_val = float(cal["confidence"][0].item())
        risk_prob = float(cal["risk_prob"][0].item())
        abstain = bool(cal["abstain"][0].item())

        if not (math.isfinite(conf_val) and 0.0 <= conf_val <= 1.0 and math.isfinite(risk_prob)):
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return TriagePrediction(
                category="general_query",
                priority="medium",
                language=detect_language(text),
                requires_human=True,
                confidence=None,
                latency_ms=latency_ms,
                model_version=self.model_version,
                raw_output="INVALID_CALIBRATED_CONFIDENCE",
                is_valid=False,
                error_message="Non-finite calibrated probability produced.",
            )

        category = CATEGORIES[cat_idx] if 0 <= cat_idx < len(CATEGORIES) else "general_query"
        priority = PRIORITIES[prio_idx] if 0 <= prio_idx < len(PRIORITIES) else "medium"
        language = detect_language(text)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        rounded_conf = round(conf_val, 4)

        raw_parsed = {
            "category": category,
            "priority": priority,
            "language": language,
            "requires_human": abstain,
            "_raw_category": category,
            "_raw_priority": priority,
            "_raw_language": language,
            "_calibrated_confidence": rounded_conf,
            "_risk_prob": round(risk_prob, 4),
        }
        return TriagePrediction(
            category=category,
            priority=priority,
            language=language,
            requires_human=abstain,
            confidence=rounded_conf,
            latency_ms=latency_ms,
            model_version=self.model_version,
            raw_output=json.dumps(
                {"category": category, "priority": priority, "language": language, "confidence": rounded_conf}
            ),
            is_valid=True,
            raw_parsed=raw_parsed,
        )

    def close(self) -> None:
        """Release model, ONNX session, and tokenizer references deterministically during shutdown."""
        self.model = None
        self.tokenizer = None
        self.onnx_session = None
