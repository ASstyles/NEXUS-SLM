"""Inference engine for NEXUS-SLM with latency tracking and confidence scoring."""

import json
import math
import time
from pathlib import Path
from typing import Any, Optional, Tuple
import torch
from src.data.schemas import TriagePrediction
from src.inference.parser import OutputParser
from src.inference.rules import detect_language
from src.models.prompt_formatter import PromptFormatter
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.logger import get_logger

logger = get_logger(__name__)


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
            with torch.no_grad():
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
    """Real PyTorch inference engine for ScriptAwareDualStreamClassifier checkpoints."""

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
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_version = model_version
        self.max_len = max(1, int(max_len))
        # Match MultilingualTicketDataset training defaults (max_len=128 -> max_bytes=512, max_chars=256)
        self.max_bytes = max(1, int(max_bytes)) if max_bytes is not None else max(512, self.max_len * 4)
        self.max_chars = max(1, int(max_chars)) if max_chars is not None else max(256, self.max_len * 2)
        self.abstain_threshold = abstain_threshold
        self.device = device or torch.device("cpu")
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        version_name: str,
        max_model_bytes: int = 2 * 1024 * 1024 * 1024,
        device: Optional[torch.device] = None,
    ) -> "ClassifierInferenceEngine":
        """Load ScriptAwareDualStreamClassifier weights + config + optional local encoder/tokenizer."""
        from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier

        ckpt_dir = Path(checkpoint_dir)
        cfg_path = ckpt_dir / "classifier_config.json"
        weights_path = ckpt_dir / "classifier_checkpoint.pt"
        if not cfg_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Missing classifier_config.json or classifier_checkpoint.pt in {ckpt_dir}"
            )
        weight_size = weights_path.stat().st_size
        if weight_size <= 0 or weight_size > max_model_bytes:
            raise ValueError(
                f"Classifier checkpoint size {weight_size} bytes outside allowed (1, {max_model_bytes}] bounds"
            )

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

        enc_subdir = ckpt_dir / "encoder"
        tok_subdir = ckpt_dir / "tokenizer"
        if ablation_mode not in ("char_script_only", "char_only", "script_only"):
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from src.models.loader import resolve_hf_revision

            enc_source = str(enc_subdir) if enc_subdir.exists() else str(cfg["encoder_repo"])
            local_only = enc_subdir.exists() or bool(cfg.get("local_files_only", True))
            tok_source = str(tok_subdir) if tok_subdir.exists() else enc_source
            explicit_rev = cfg.get("hf_resolved_revision")
            tok_rev = resolve_hf_revision(tok_source, explicit_revision=explicit_rev)
            enc_rev = resolve_hf_revision(enc_source, explicit_revision=explicit_rev)
            tokenizer = AutoTokenizer.from_pretrained(
                tok_source, revision=tok_rev, local_files_only=local_only, trust_remote_code=False
            )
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
        )

    def predict(self, text: str) -> TriagePrediction:
        """Execute deterministic neural classifier forward pass with finite-output validation."""
        from src.models.multilingual_dual_stream import (
            encode_unicode_chars_batch,
            encode_utf8_bytes_batch,
            extract_script_linguistic_features,
        )

        model = self.model
        tokenizer = self.tokenizer
        if model is None:
            raise RuntimeError("ClassifierInferenceEngine model is not loaded.")

        t0 = time.perf_counter()
        if tokenizer is not None:
            enc = tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
        else:
            input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            attention_mask = torch.ones((1, 1), dtype=torch.long, device=self.device)

        byte_ids, byte_mask = encode_utf8_bytes_batch([text], max_bytes=self.max_bytes)
        char_ids, char_mask = encode_unicode_chars_batch([text], max_chars=self.max_chars)
        script_feats = torch.tensor(
            extract_script_linguistic_features([text]), dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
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
        """Release model and tokenizer references deterministically during shutdown."""
        self.model = None
        self.tokenizer = None
