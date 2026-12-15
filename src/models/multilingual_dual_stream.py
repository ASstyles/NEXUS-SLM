"""Script-Aware Multilingual Dual-Stream Architecture & Linguistic Feature Extractors.

Combines:
  1. Contextual Transformer backbone (XLM-R, MuRIL, IndicBERTv2, mBERT, Distil-mBERT, HingRoBERTa)
  2. Character/byte-level multi-scale CNN + BiGRU morphological stream for code-mixed Hinglish & typos
  3. Explicit Unicode script, code-switch, negation, financial, and urgency metadata stream
  4. Pluggable fusion blocks (`concat`, `gated`, `attention`, `residual`) & ablation switches
  5. Multi-task category + ordinal priority heads with post-hoc Temperature Scaling (Guo et al., ICML 2017)
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_FEATURE_NAMES = [
    "latin_char_ratio",
    "devanagari_char_ratio",
    "other_script_ratio",
    "digit_ratio",
    "punct_burst_ratio",
    "uppercase_ratio",
    "script_switch_rate",
    "hinglish_lexicon_density",
    "negation_density",
    "urgency_density",
    "financial_cue_density",
    "multi_intent_conj_score",
    "log_char_len",
    "log_word_len",
    "avg_word_len_norm",
    "abbreviated_noise_ratio",
]

_HINGLISH_MARKERS = frozenset({
    "nahi", "nhi", "nahin", "mera", "meri", "mere", "karo", "kardo", "krdo",
    "karna", "krna", "paisa", "paise", "kab", "kya", "kaise", "bhai", "abhi",
    "hua", "hoga", "chahiye", "batao", "dikkat", "pareshan", "gaya", "gaye",
    "aaya", "aaye", "hum", "humne", "maine", "aapka", "aapke", "aapko",
    "bahut", "bhi", "raha", "rahi", "milega", "kripya", "yaar", "hai", "hain",
    "kat", "rakha", "bhejo", "jaldi", "turant", "bekar", "bakwas", "band",
})
_NEGATION_MARKERS = frozenset({
    "not", "no", "never", "unable", "can't", "cannot", "won't", "didn't",
    "haven't", "hasn't", "isn't", "failed", "missing", "nahi", "nhi", "nahin",
    "mat", "नहीं", "नही", "ना", "बिना",
})
_URGENCY_MARKERS = frozenset({
    "urgent", "immediately", "asap", "emergency", "critical", "hacked", "stolen",
    "fraud", "unauthorized", "scam", "compromised", "frozen", "locked", "blocked",
    "legal", "ombudsman", "turant", "jaldi", "तुरंत", "तत्काल", "फ्रॉड", "चोरी",
})
_FINANCIAL_MARKERS = frozenset({
    "rs", "inr", "usd", "rupee", "rupees", "debited", "charged", "refund",
    "payment", "card", "upi", "otp", "bank", "account", "statement", "invoice",
    "billing", "paisa", "paise", "cashback", "transaction", "transfer", "रिफंड", "पेमेंट",
})
_ABBREV_NOISE_MARKERS = frozenset({
    "pls", "plz", "msg", "tmrw", "acct", "acc", "pwd", "pswd", "krdo", "kr",
    "nhi", "bcz", "cos", "tho", "smh", "idk", "wtf", "fyi", "asap", "dm",
    "tx", "txn", "pymt", "dlvry", "dlvr", "cncl", "rfnd", "rply", "yr", "u", "ur",
})
_MULTI_INTENT_RE = re.compile(
    r"\b(?:and\s+also|as\s+well\s+as|plus|moreover|additionally|aur\s+bhi|also\s+need|और)\b",
    re.IGNORECASE,
)


def _token_script_kind(tok: str) -> str:
    has_lat = any("a" <= c.lower() <= "z" for c in tok)
    has_dev = any("\u0900" <= c <= "\u097f" for c in tok)
    has_dig = any(c.isdigit() for c in tok)
    if has_dev and has_lat:
        return "MIXED"
    if has_dev:
        return "DEV"
    if has_lat:
        return "LAT"
    if has_dig:
        return "DIG"
    return "OTH"


def extract_script_linguistic_features(texts: Sequence[str]) -> np.ndarray:
    """Compute fixed 16-dimensional script, code-switching, and triage indicators."""
    feats = np.zeros((len(texts), len(SCRIPT_FEATURE_NAMES)), dtype=np.float32)
    for row_idx, raw in enumerate(texts):
        t = str(raw or "")
        total_chars = max(1, len(t))
        alpha_chars = 0
        latin_chars = 0
        dev_chars = 0
        other_alpha = 0
        digits = 0
        upper_chars = 0
        punct_burst = 0

        for ch in t:
            if ch.isdigit():
                digits += 1
            elif ch in "!?*":
                punct_burst += 1
            if ch.isalpha():
                alpha_chars += 1
                if "a" <= ch.lower() <= "z":
                    latin_chars += 1
                    if ch.isupper():
                        upper_chars += 1
                elif "\u0900" <= ch <= "\u097f":
                    dev_chars += 1
                else:
                    other_alpha += 1

        alpha_denom = max(1, alpha_chars)
        words = re.findall(r"[^\s]+", t)
        n_words = max(1, len(words))
        clean_words = [re.sub(r"^[^\w\u0900-\u097f]+|[^\w\u0900-\u097f]+$", "", w).lower() for w in words]
        clean_words = [w for w in clean_words if w]
        n_clean = max(1, len(clean_words))

        switches = 0
        prev_kind: Optional[str] = None
        for tok in words:
            kind = _token_script_kind(tok)
            if kind in ("LAT", "DEV", "MIXED"):
                if kind == "MIXED":
                    switches += 1
                if prev_kind is not None and prev_kind != kind:
                    switches += 1
                prev_kind = kind

        hg_hits = sum(1 for w in clean_words if w in _HINGLISH_MARKERS)
        neg_hits = sum(1 for w in clean_words if w in _NEGATION_MARKERS)
        urg_hits = sum(1 for w in clean_words if w in _URGENCY_MARKERS)
        fin_hits = sum(1 for w in clean_words if w in _FINANCIAL_MARKERS) + t.count("₹") + t.count("$")
        abbrev_hits = sum(1 for w in clean_words if w in _ABBREV_NOISE_MARKERS)
        conj_hits = len(_MULTI_INTENT_RE.findall(t))
        avg_w_len = sum(len(w) for w in clean_words) / n_clean

        feats[row_idx] = [
            latin_chars / alpha_denom,
            dev_chars / alpha_denom,
            other_alpha / alpha_denom,
            min(1.0, digits / total_chars * 4.0),
            min(1.0, punct_burst / total_chars * 10.0),
            upper_chars / max(1, latin_chars),
            min(1.0, switches / max(1, n_words - 1)),
            min(1.0, hg_hits / n_clean * 3.0),
            min(1.0, neg_hits / n_clean * 4.0),
            min(1.0, urg_hits / n_clean * 4.0),
            min(1.0, fin_hits / n_clean * 4.0),
            min(1.0, conj_hits / 3.0),
            min(1.0, math.log1p(len(t)) / 7.5),
            min(1.0, math.log1p(len(words)) / 5.5),
            min(1.0, avg_w_len / 12.0),
            min(1.0, abbrev_hits / n_clean * 4.0),
        ]
    return feats


def encode_utf8_bytes_batch(texts: Sequence[str], max_bytes: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode strings into padded UTF-8 byte IDs [1..256] (0=PAD) + length mask."""
    batch_size = len(texts)
    ids = torch.zeros((batch_size, max_bytes), dtype=torch.long)
    mask = torch.zeros((batch_size, max_bytes), dtype=torch.float32)
    for i, txt in enumerate(texts):
        raw = str(txt or "").encode("utf-8", errors="replace")[:max_bytes]
        if raw:
            arr = [b + 1 for b in raw]
            ids[i, : len(arr)] = torch.tensor(arr, dtype=torch.long)
            mask[i, : len(arr)] = 1.0
    return ids, mask


def encode_unicode_chars_batch(texts: Sequence[str], max_chars: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode Unicode codepoints cleanly into fixed character IDs [1..511] (0=PAD).

    Eliminates 3-byte UTF-8 sequence truncation asymmetry on Devanagari (`\u0900-\u097f`),
    allocating dedicated collision-free slots [128..255] for Devanagari alongside
    ASCII [1..127] and remaining scripts hashed into [256..511].
    """
    batch_size = len(texts)
    ids = torch.zeros((batch_size, max_chars), dtype=torch.long)
    mask = torch.zeros((batch_size, max_chars), dtype=torch.float32)
    for i, txt in enumerate(texts):
        chars = list(str(txt or ""))[:max_chars]
        if chars:
            arr: List[int] = []
            for ch in chars:
                cp = ord(ch)
                if 1 <= cp <= 127:
                    arr.append(cp)
                elif 0x0900 <= cp <= 0x097F:
                    arr.append(128 + (cp - 0x0900))
                else:
                    arr.append(256 + (cp % 255))
            ids[i, : len(arr)] = torch.tensor(arr, dtype=torch.long)
            mask[i, : len(arr)] = 1.0
    return ids, mask


class CharMorphologyEncoder(nn.Module):
    """Multi-scale CNN + BiGRU morphological stream supporting UTF-8 bytes or Unicode codepoints."""

    def __init__(self, embed_dim: int = 48, out_dim: int = 192, dropout: float = 0.2, vocab_size: int = 258):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, 64, kernel_size=k, padding=k // 2) for k in (3, 4, 5)])
        self.gru = nn.GRU(embed_dim, 64, batch_first=True, bidirectional=True)
        in_proj = 64 * 3 * 2 + 128 * 2  # max+mean from 3 convs (384) + max+mean from BiGRU (256)
        self.proj = nn.Sequential(
            nn.Linear(in_proj, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, byte_ids: torch.Tensor, byte_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(byte_ids)  # (B, L, E)
        byte_mask = byte_mask.to(emb.dtype)
        emb = emb * byte_mask.unsqueeze(-1)
        x_t = emb.transpose(1, 2)  # (B, E, L)
        m_exp = byte_mask.unsqueeze(1)  # (B, 1, L)
        denom = byte_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        pooled: List[torch.Tensor] = []
        seq_len = byte_mask.shape[1]
        has_valid = (byte_mask.sum(dim=1, keepdim=True) > 0).to(emb.dtype)
        for conv in self.convs:
            h = F.gelu(conv(x_t))[:, :, :seq_len]
            h_masked_max = (h - (1.0 - m_exp) * 1e4).max(dim=-1).values * has_valid
            h_masked_mean = (h * m_exp).sum(dim=-1) / denom
            pooled.extend([h_masked_max, h_masked_mean])

        gru_out, _ = self.gru(emb)  # (B, L, 128)
        g_t = gru_out.transpose(1, 2)
        g_max = (g_t - (1.0 - m_exp) * 1e4).max(dim=-1).values * has_valid
        g_mean = (g_t * m_exp).sum(dim=-1) / denom
        pooled.extend([g_max, g_mean])
        return self.proj(torch.cat(pooled, dim=-1)) * has_valid


class ScriptAwareDualStreamClassifier(nn.Module):
    """Multi-task multilingual intent + priority classifier with selectable fusion & ablations."""

    def __init__(
        self,
        encoder: Optional[nn.Module],
        hidden_size: int,
        num_categories: int = 14,
        num_priorities: int = 4,
        fusion_type: str = "gated",
        ablation_mode: str = "full",
        proj_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.fusion_type = fusion_type
        supported_ablations = (
            "full",
            "encoder_only",
            "encoder_char",
            "encoder_script",
            "char_script_only",
            "char_only",
            "script_only",
        )
        if ablation_mode not in supported_ablations:
            raise ValueError(f"Unsupported ablation_mode '{ablation_mode}'. Expected one of {supported_ablations}.")
        self.ablation_mode = ablation_mode
        self.proj_dim = proj_dim

        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.char_stream = CharMorphologyEncoder(embed_dim=48, out_dim=proj_dim, dropout=dropout, vocab_size=258)
        self.unicode_char_stream = CharMorphologyEncoder(embed_dim=48, out_dim=proj_dim, dropout=dropout, vocab_size=512)
        self.script_proj = nn.Sequential(
            nn.Linear(len(SCRIPT_FEATURE_NAMES), 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        if fusion_type == "concat":
            self.fuse = nn.Sequential(
                nn.Linear(proj_dim * 3, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif fusion_type == "gated":
            self.gate_net = nn.Linear(proj_dim * 3, 3)
            self.fuse = nn.Sequential(
                nn.Linear(proj_dim * 2, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif fusion_type == "attention":
            self.attn = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=4, dropout=dropout, batch_first=True)
            self.fuse = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif fusion_type == "residual":
            self.res_proj = nn.Linear(proj_dim * 2, proj_dim)
            self.fuse = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(f"Unsupported fusion_type '{fusion_type}'.")

        self.cat_head = nn.Linear(proj_dim, num_categories)
        self.prio_head = nn.Linear(proj_dim, num_priorities)
        self.risk_head = nn.Linear(proj_dim, 1)
        self.register_buffer("temperature_cat", torch.ones(1))
        self.register_buffer("temperature_prio", torch.ones(1))
        self.last_stream_weights: Optional[torch.Tensor] = None

    def _work_dtype(self) -> torch.dtype:
        """Resolve working floating-point dtype safely for FP32, FP16, and dynamically quantized heads."""
        cat_weight = getattr(self.cat_head, "weight", None)
        if isinstance(cat_weight, torch.Tensor):
            return cat_weight.dtype
        return self.char_stream.embedding.weight.dtype

    def _pool_contextual(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        w_dtype = self._work_dtype()
        if self.encoder is None or self.ablation_mode in ("char_script_only", "char_only", "script_only"):
            return torch.zeros((input_ids.shape[0], self.proj_dim), device=input_ids.device, dtype=w_dtype)
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(hidden)
        mean_pool = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.ctx_proj(mean_pool.to(w_dtype))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        byte_ids: torch.Tensor,
        byte_mask: torch.Tensor,
        script_feats: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
        char_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ctx_vec = self._pool_contextual(input_ids, attention_mask)

        use_char = self.ablation_mode in ("full", "encoder_char", "char_script_only", "char_only")
        use_script = self.ablation_mode in ("full", "encoder_script", "char_script_only", "script_only")

        if use_char:
            byte_vec = self.char_stream(byte_ids, byte_mask)
            if char_ids is not None and char_mask is not None:
                char_vec = 0.5 * (byte_vec + self.unicode_char_stream(char_ids, char_mask))
            else:
                char_vec = byte_vec
        else:
            char_vec = torch.zeros_like(ctx_vec)
        script_vec = (
            self.script_proj(script_feats.to(self._work_dtype()))
            if use_script
            else torch.zeros_like(ctx_vec)
        )

        if self.ablation_mode == "encoder_only":
            fused = ctx_vec
            self.last_stream_weights = None
        elif self.ablation_mode == "char_only":
            fused = char_vec
            self.last_stream_weights = None
        elif self.ablation_mode == "script_only":
            fused = script_vec
            self.last_stream_weights = None
        elif self.fusion_type == "concat":
            fused = self.fuse(torch.cat([ctx_vec, char_vec, script_vec], dim=-1))
            self.last_stream_weights = None
        elif self.fusion_type == "gated":
            cat3 = torch.cat([ctx_vec, char_vec, script_vec], dim=-1)
            gates = F.softmax(self.gate_net(cat3), dim=-1)  # (B, 3)
            self.last_stream_weights = gates.detach()
            weighted_sum = (
                gates[:, 0:1] * ctx_vec + gates[:, 1:2] * char_vec + gates[:, 2:3] * script_vec
            )
            dominant = ctx_vec if self.ablation_mode != "char_script_only" else char_vec
            fused = self.fuse(torch.cat([dominant, weighted_sum], dim=-1))
        elif self.fusion_type == "attention":
            seq = torch.stack([ctx_vec, char_vec, script_vec], dim=1)  # (B, 3, D)
            attn_out, attn_w = self.attn(seq, seq, seq, need_weights=True)
            self.last_stream_weights = attn_w[:, 0, :].detach()
            fused = self.fuse(attn_out.mean(dim=1))
        else:  # residual
            delta = self.res_proj(torch.cat([char_vec, script_vec], dim=-1))
            base = ctx_vec if self.ablation_mode != "char_script_only" else char_vec
            fused = self.fuse(base + 0.5 * delta)
            self.last_stream_weights = None

        return {
            "cat_logits": self.cat_head(fused),
            "prio_logits": self.prio_head(fused),
            "risk_logit": self.risk_head(fused).squeeze(-1),
            "fused_repr": fused,
        }

    def calibrated_outputs(
        self,
        outputs: Dict[str, torch.Tensor],
        abstain_threshold: float = 0.55,
    ) -> Dict[str, torch.Tensor]:
        """Compute temperature-scaled category/priority probabilities and abstention flags."""
        t_cat = self.get_buffer("temperature_cat").clamp(min=0.1, max=10.0)
        t_prio = self.get_buffer("temperature_prio").clamp(min=0.1, max=10.0)
        cat_probs = F.softmax(outputs["cat_logits"] / t_cat, dim=-1)
        prio_probs = F.softmax(outputs["prio_logits"] / t_prio, dim=-1)
        max_conf = cat_probs.max(dim=-1).values
        risk_prob = torch.sigmoid(outputs["risk_logit"])
        abstain = (max_conf < abstain_threshold) | (risk_prob >= 0.5)
        return {
            "cat_probs": cat_probs,
            "prio_probs": prio_probs,
            "risk_prob": risk_prob,
            "confidence": max_conf,
            "abstain": abstain,
        }


def fit_temperature_scaler(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit post-hoc positive scalar temperature T minimizing NLL on calibration split."""
    if len(logits) == 0:
        return 1.0
    lg = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def _closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(min=0.1, max=10.0)
        loss = F.cross_entropy(lg / temp, y)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t).clamp(min=0.1, max=10.0).item())
