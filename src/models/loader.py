"""Model and Tokenizer loader supporting FP16, INT8, and 4-bit QLoRA."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from src.utils.hardware import get_hardware_info
from src.utils.logger import get_logger

logger = get_logger(__name__)


KNOWN_PINNED_HF_REVISIONS: Dict[str, str] = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "HuggingFaceTB/SmolLM-135M-Instruct": "fcc320f490e08fdb4b99d935b2c58d40bf35b0d0",
    "google/muril-base-cased": "afd9f36c7923d54e97903922ff1b260d091d202f",
    "l3cube-pune/hing-roberta": "f714c4bdce6b008a2fbb84193eee99e651c59e15",
    "ai4bharat/IndicBERTv2-MLM-only": "8598f13fe52443bc3fc054fcd665944560145b5c",
    "distilbert/distilbert-base-multilingual-cased": "45c032ab32cc946ad88a166f7cb282f58c753c2e",
    "google-bert/bert-base-multilingual-cased": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
    "FacebookAI/xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
    "microsoft/mdeberta-v3-base": "a0484667b22365f84929a935b5e50a51f71f159d",
    "facebook/nllb-200-distilled-600M": "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
}

KNOWN_PINNED_HF_DATASET_REVISIONS: Dict[str, str] = {
    "PolyAI/banking77": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
    "hpe-ai/customer-complaints": "e5fec64e1f0688e47699b9cf8c26fe4ed350123a",
    "MohammadOthman/mo-customer-support-tweets-945k": "edd299bba12cb076030822ea97b4329d6041f218",
    "ml-hub/flipkart-reviews": "2b7bf77a94b39334fc2fffab7491a3c18ebbf903",
    "ai4bharat/IndicSentiment": "dc8f3f66886531c6897fedffca1e938a68fc5013",
}


def resolve_hf_revision(
    model_name_or_path: str,
    explicit_revision: Optional[str] = None,
    *,
    repo_type: str = "model",
) -> Optional[str]:
    """Return explicit or pinned HF commit SHA for remote repos, or None for verified local directories."""
    if explicit_revision:
        return explicit_revision
    p = Path(model_name_or_path)
    if p.exists():
        return None
    mapping = KNOWN_PINNED_HF_DATASET_REVISIONS if repo_type == "dataset" else KNOWN_PINNED_HF_REVISIONS
    return mapping.get(model_name_or_path)


class ModelLoader:
    """Loads base SLMs, quantizes weights, and attaches PEFT LoRA adapters."""

    @staticmethod
    def load_tokenizer(
        model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        trust_remote_code: bool = False,
        revision: Optional[str] = None,
    ) -> Any:
        """Loads and configures the Hugging Face tokenizer."""
        logger.info(f"Loading tokenizer from: {model_name_or_path}")
        p = Path(model_name_or_path)
        if p.is_file() and p.suffix == ".gguf":
            model_name_or_path = str(p.parent)
            p = Path(model_name_or_path)
        raw_str = str(model_name_or_path)
        looks_local = (
            p.is_absolute()
            or raw_str.startswith((".", "/", "~", "models/", "models\\", "experiments/", "experiments\\", "checkpoints/", "checkpoints\\"))
            or "\\" in raw_str
            or raw_str.count("/") > 1
            or p.suffix in (".gguf", ".onnx", ".pt")
        )
        if looks_local and not p.exists():
            raise FileNotFoundError(f"Model directory does not exist: {model_name_or_path}")
        if p.is_dir() and not (p / "tokenizer.json").exists() and "qwen25_05b" in p.name:
            canonical_tok = p.parent / "qwen25_05b_lora_seed42"
            if (canonical_tok / "tokenizer.json").exists():
                logger.info(f"Tokenizer files deduplicated; resolving from canonical directory: {canonical_tok}")
                model_name_or_path = str(canonical_tok)
        from transformers import AutoTokenizer

        rev = resolve_hf_revision(model_name_or_path, revision)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            revision=rev,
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
        revision: Optional[str] = None,
    ) -> Tuple[Any, Any]:
        """
        Loads base model with optional quantization and LoRA adapter.
        Returns:
            (model, tokenizer)
        """
        import torch
        from transformers import AutoModelForCausalLM

        tokenizer = ModelLoader.load_tokenizer(model_name_or_path, trust_remote_code, revision=revision)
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
            gguf_model: Any = llama_cpp.Llama(
                model_path=str(gguf_file),
                n_ctx=2048,
                n_threads=8,
                logits_all=False,
                verbose=False,
            )
            return gguf_model, tokenizer

        if quantization == "onnx_int8" or (Path(model_name_or_path).is_dir() and (Path(model_name_or_path) / "model_quantized.onnx").exists()):
            from optimum.onnxruntime import ORTModelForCausalLM
            logger.info(f"Loading ONNX quantized model from {model_name_or_path}...")
            ort_model: Any = ORTModelForCausalLM.from_pretrained(
                model_name_or_path,
                file_name="model_quantized.onnx",
                revision=resolve_hf_revision(model_name_or_path, revision),
                trust_remote_code=trust_remote_code,
            )
            return ort_model, tokenizer

        hf_model: Any = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            revision=resolve_hf_revision(model_name_or_path, revision),
            **model_kwargs,
        )

        # Attach LoRA adapter if provided
        if adapter_path and Path(adapter_path).exists():
            from peft import PeftModel
            logger.info(f"Attaching LoRA adapter from {adapter_path}...")
            hf_model = PeftModel.from_pretrained(hf_model, adapter_path)
            hf_model.eval()

        return hf_model, tokenizer
