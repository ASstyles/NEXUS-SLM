"""Model and Tokenizer loader supporting FP16, INT8, and 4-bit QLoRA."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from src.utils.hardware import get_hardware_info
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelLoader:
    """Loads base SLMs, quantizes weights, and attaches PEFT LoRA adapters."""

    @staticmethod
    def load_tokenizer(
        model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        trust_remote_code: bool = False,
    ) -> Any:
        """Loads and configures the Hugging Face tokenizer."""
        from transformers import AutoTokenizer

        logger.info(f"Loading tokenizer from: {model_name_or_path}")
        p = Path(model_name_or_path)
        if p.is_file() and p.suffix == ".gguf":
            model_name_or_path = str(p.parent)
            p = Path(model_name_or_path)
        if (p.is_absolute() or str(model_name_or_path).startswith("models") or "\\" in str(model_name_or_path)) and not p.exists():
            raise FileNotFoundError(f"Model directory does not exist: {model_name_or_path}")
        if p.is_dir() and not (p / "tokenizer.json").exists() and "qwen25_05b" in p.name:
            canonical_tok = p.parent / "qwen25_05b_lora_seed42"
            if (canonical_tok / "tokenizer.json").exists():
                logger.info(f"Tokenizer files deduplicated; resolving from canonical directory: {canonical_tok}")
                model_name_or_path = str(canonical_tok)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            padding_side="right",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    @staticmethod
    def load_model(
        model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: Optional[str] = None,
        quantization: str = "4bit",  # "4bit", "8bit", "fp16", "fp32"
        device: str = "auto",
        trust_remote_code: bool = False,
    ) -> Tuple[Any, Any]:
        """
        Loads base model with optional quantization and LoRA adapter.
        Returns:
            (model, tokenizer)
        """
        import torch
        from transformers import AutoModelForCausalLM

        tokenizer = ModelLoader.load_tokenizer(model_name_or_path, trust_remote_code)
        hw_info = get_hardware_info()
        cuda_avail = hw_info["cuda_available"]

        # Determine torch dtype and quantization configuration
        bnb_config = None
        torch_dtype = torch.float32

        if cuda_avail and device != "cpu":
            torch_dtype = torch.float16

            if quantization == "4bit" and hw_info["bitsandbytes_available"]:
                from transformers import BitsAndBytesConfig
                logger.info("Configuring 4-bit NormalFloat4 (NF4) quantization...")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            elif quantization == "8bit" and hw_info["bitsandbytes_available"]:
                from transformers import BitsAndBytesConfig
                logger.info("Configuring 8-bit Int8 quantization...")
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            elif quantization == "fp16":
                logger.info("Loading in half-precision FP16 (no quantization)...")
        else:
            logger.info("CUDA or bitsandbytes unavailable; falling back to CPU execution.")
            device = "cpu"
            torch_dtype = torch.float32

        logger.info(f"Loading base model '{model_name_or_path}' with dtype={torch_dtype}...")
        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
        }

        if bnb_config is not None:
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        elif cuda_avail and device != "cpu":
            model_kwargs["device_map"] = device
        else:
            model_kwargs["device_map"] = None

        if quantization.startswith("gguf") or (Path(model_name_or_path).is_file() and Path(model_name_or_path).suffix == ".gguf") or (Path(model_name_or_path).is_dir() and any(Path(model_name_or_path).glob("*.gguf"))):
            import llama_cpp
            p = Path(model_name_or_path)
            gguf_file = p if (p.is_file() and p.suffix == ".gguf") else next(p.glob("*.gguf"))
            logger.info(f"Loading GGUF quantized model from {gguf_file}...")
            model = llama_cpp.Llama(
                model_path=str(gguf_file),
                n_ctx=2048,
                n_threads=8,
                logits_all=False,
                verbose=False,
            )
            return model, tokenizer

        if quantization == "onnx_int8" or (Path(model_name_or_path).is_dir() and (Path(model_name_or_path) / "model_quantized.onnx").exists()):
            from optimum.onnxruntime import ORTModelForCausalLM
            logger.info(f"Loading ONNX quantized model from {model_name_or_path}...")
            model = ORTModelForCausalLM.from_pretrained(
                model_name_or_path,
                file_name="model_quantized.onnx",
            )
            return model, tokenizer

        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )

        # Attach LoRA adapter if provided
        if adapter_path and Path(adapter_path).exists():
            from peft import PeftModel
            logger.info(f"Attaching LoRA adapter from {adapter_path}...")
            model = PeftModel.from_pretrained(model, adapter_path)
            model.eval()

        return model, tokenizer
