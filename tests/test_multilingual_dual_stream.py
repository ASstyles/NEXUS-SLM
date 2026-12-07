"""Unit tests for ScriptAwareDualStreamClassifier, fusion variants, ablations, and script features."""

import numpy as np
import torch
import torch.nn as nn

from src.models.multilingual_dual_stream import (
    SCRIPT_FEATURE_NAMES,
    ScriptAwareDualStreamClassifier,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    fit_temperature_scaler,
)


class _TinyDummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.emb = nn.Embedding(128, hidden_size)

    def forward(self, input_ids, attention_mask=None):
        class _Out:
            pass

        out = _Out()
        out.last_hidden_state = self.emb(input_ids % 128)
        return out


def test_script_linguistic_features_distinguish_scripts():
    texts = [
        "My Visa card declined twice at checkout! Urgent help please.",
        "मेरा पासवर्ड रीसेट लिंक काम नहीं कर रहा है तुरंत मदद करें",
        "bhai paytm se 2499 kat gya par order fail dikha rha h plz check!",
        "मेरा UPI payment 5000 रुपये का debit हो गया पर order confirm नहीं हुआ",
    ]
    feats = extract_script_linguistic_features(texts)
    assert feats.shape == (4, len(SCRIPT_FEATURE_NAMES))
    assert np.all(feats >= 0.0) and np.all(feats <= 1.0)
    # Row 0 is high Latin, 0 Devanagari; Row 1 is high Devanagari; Row 2 has Hinglish lexicon density; Row 3 has mixed switches
    assert feats[0, 0] > 0.9 and feats[0, 1] == 0.0
    assert feats[1, 1] > 0.9
    assert feats[2, 7] > 0.2  # hinglish_lexicon_density
    assert feats[3, 6] > 0.05  # script_switch_rate


def test_dual_stream_all_fusions_and_ablations_forward():
    texts = ["card declined urgently!", "paise kat gye order fail", "मेरा खाता लॉक है"]
    input_ids = torch.randint(1, 100, (3, 16))
    attn_mask = torch.ones((3, 16), dtype=torch.long)
    b_ids, b_mask = encode_utf8_bytes_batch(texts, max_bytes=64)
    sc = torch.tensor(extract_script_linguistic_features(texts), dtype=torch.float32)

    for fusion in ("concat", "gated", "attention", "residual"):
        model = ScriptAwareDualStreamClassifier(
            encoder=_TinyDummyEncoder(32),
            hidden_size=32,
            fusion_type=fusion,
            ablation_mode="full",
            proj_dim=32,
        )
        out = model(input_ids, attn_mask, b_ids, b_mask, sc)
        assert out["cat_logits"].shape == (3, 14)
        assert out["prio_logits"].shape == (3, 4)

    for abl in ("encoder_only", "encoder_char", "encoder_script", "char_script_only", "char_only", "script_only"):
        no_enc = abl in ("char_script_only", "char_only", "script_only")
        model = ScriptAwareDualStreamClassifier(
            encoder=_TinyDummyEncoder(32) if not no_enc else None,
            hidden_size=32,
            fusion_type="gated",
            ablation_mode=abl,
            proj_dim=32,
        )
        out = model(input_ids, attn_mask, b_ids, b_mask, sc)
        assert out["cat_logits"].shape == (3, 14)


def test_temperature_scaler_bounds():
    logits = np.array([[4.0, -1.0, -1.0], [3.5, 0.2, -2.0], [-1.0, 5.0, -2.0], [1.0, 2.0, 0.5]])
    targets = np.array([0, 0, 1, 1])
    t = fit_temperature_scaler(logits, targets)
    assert 0.1 <= t <= 10.0


def test_unicode_char_encoding_preserves_long_devanagari_and_risk_head():
    long_hi = "मेरा पेमेंट कट गया है और ऑर्डर अभी तक कन्फर्म नहीं हुआ कृपया मदद करें। " * 3
    assert len(long_hi) > 150
    c_ids, c_mask = encode_unicode_chars_batch([long_hi], max_chars=256)
    assert c_ids.shape == (1, 256)
    # Every Devanagari character up to len(long_hi) is preserved (> 150 active chars vs ~85 under UTF-8 256B limit)
    assert int(c_mask.sum().item()) > 150
    dev_ids = c_ids[0, :50]
    assert torch.any((dev_ids >= 128) & (dev_ids <= 255))

    b_ids, b_mask = encode_utf8_bytes_batch([long_hi], max_bytes=512)
    sc = torch.tensor(extract_script_linguistic_features([long_hi]), dtype=torch.float32)
    in_ids = torch.randint(1, 100, (1, 16))
    att = torch.ones((1, 16), dtype=torch.long)
    model = ScriptAwareDualStreamClassifier(encoder=_TinyDummyEncoder(32), hidden_size=32, proj_dim=32)
    out = model(in_ids, att, b_ids, b_mask, sc, char_ids=c_ids, char_mask=c_mask)
    assert out["risk_logit"].shape == (1,)
    cal = model.calibrated_outputs(out, abstain_threshold=0.55)
    assert cal["cat_probs"].shape == (1, 14)
    assert cal["abstain"].dtype == torch.bool
