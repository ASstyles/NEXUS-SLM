"""Comprehensive architectural unit tests for ScriptAwareDualStreamClassifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.models.multilingual_dual_stream import (
    SCRIPT_FEATURE_NAMES,
    CharMorphologyEncoder,
    ScriptAwareDualStreamClassifier,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    fit_temperature_scaler,
)


def _tiny_encoder_and_inputs(batch_size: int = 2, seq_len: int = 12):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    enc = transformers.BertModel(cfg)
    texts = [
        "Mera payment cut gaya par order confirm nahi hua!",
        "मेरा खाता हैक हो गया है कृपया मदद करें",
    ][:batch_size]
    input_ids = torch.randint(1, 63, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    attention_mask[:, -2:] = 0
    byte_ids, byte_mask = encode_utf8_bytes_batch(texts, max_bytes=64)
    char_ids, char_mask = encode_unicode_chars_batch(texts, max_chars=48)
    script_feats = torch.tensor(extract_script_linguistic_features(texts), dtype=torch.float32)
    return enc, input_ids, attention_mask, byte_ids, byte_mask, char_ids, char_mask, script_feats


def test_char_morphology_encoder_empty_mask_zeroes_cleanly():
    """Verify completely masked/empty inputs do not trigger -1e4 LayerNorm spikes or NaN gradients."""
    enc = CharMorphologyEncoder(embed_dim=16, out_dim=32, dropout=0.0, vocab_size=258)
    enc.train()
    ids = torch.zeros((2, 16), dtype=torch.long)
    mask = torch.zeros((2, 16), dtype=torch.float32)
    out = enc(ids, mask)
    assert out.shape == (2, 32)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros_like(out))
    loss = out.sum()
    loss.backward()
    for p in enc.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("fusion_type", ["concat", "gated", "attention", "residual"])
def test_all_four_fusions_end_to_end_gradient_flow(fusion_type: str):
    """Verify active parameters across all streams + chosen fusion receive finite gradients."""
    enc, input_ids, attn_mask, byte_ids, byte_mask, char_ids, char_mask, script_feats = _tiny_encoder_and_inputs()
    model = ScriptAwareDualStreamClassifier(
        encoder=enc,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type=fusion_type,
        ablation_mode="full",
        proj_dim=32,
        dropout=0.0,
    )
    model.train()
    out = model(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
    loss = out["cat_logits"].sum() + out["prio_logits"].sum() + out["risk_logit"].sum()
    loss.backward()

    # Core shared streams + heads must have non-None finite gradients
    for prefix in ("ctx_proj.", "char_stream.", "unicode_char_stream.", "script_proj.", "cat_head.", "prio_head.", "risk_head."):
        matched = [p for n, p in model.named_parameters() if n.startswith(prefix)]
        assert matched, f"No params for {prefix}"
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in matched), f"Missing/NaN grad for {prefix}"
        assert any(p.grad.abs().sum().item() > 0 for p in matched), f"Zero grad for {prefix}"

    if fusion_type == "gated":
        assert model.last_stream_weights is not None
        assert torch.allclose(model.last_stream_weights.sum(dim=-1), torch.ones(2), atol=1e-4)
    elif fusion_type == "attention":
        assert model.last_stream_weights is not None


@pytest.mark.parametrize(
    "ablation_mode,expect_active,expect_zero_grad",
    [
        ("encoder_only", ("ctx_proj.",), ("char_stream.", "unicode_char_stream.", "script_proj.")),
        ("encoder_char", ("ctx_proj.", "char_stream.", "unicode_char_stream."), ("script_proj.",)),
        ("encoder_script", ("ctx_proj.", "script_proj."), ("char_stream.", "unicode_char_stream.")),
        ("char_only", ("char_stream.", "unicode_char_stream."), ("ctx_proj.", "script_proj.")),
        ("script_only", ("script_proj.",), ("ctx_proj.", "char_stream.", "unicode_char_stream.")),
        ("char_script_only", ("char_stream.", "unicode_char_stream.", "script_proj."), ("ctx_proj.",)),
    ],
)
def test_ablation_stream_isolation_and_gradient_blocking(
    ablation_mode: str,
    expect_active: tuple[str, ...],
    expect_zero_grad: tuple[str, ...],
):
    """Verify inactive ablation streams do not receive signal or non-zero gradients."""
    enc, input_ids, attn_mask, byte_ids, byte_mask, char_ids, char_mask, script_feats = _tiny_encoder_and_inputs()
    use_enc = ablation_mode not in ("char_only", "script_only", "char_script_only")
    model = ScriptAwareDualStreamClassifier(
        encoder=enc if use_enc else None,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode=ablation_mode,
        proj_dim=32,
        dropout=0.0,
    )
    model.train()
    out = model(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
    loss = out["cat_logits"].sum() + out["prio_logits"].sum() + out["risk_logit"].sum()
    loss.backward()

    for prefix in expect_active:
        matched = [p for n, p in model.named_parameters() if n.startswith(prefix)]
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in matched), f"{ablation_mode}: expected active grad on {prefix}"

    for prefix in expect_zero_grad:
        matched = [p for n, p in model.named_parameters() if n.startswith(prefix)]
        for p in matched:
            assert p.grad is None or p.grad.abs().sum().item() == 0.0, f"{ablation_mode}: leaked grad into {prefix}"


def test_mask_padding_invariance_eval_determinism_serialization_and_amp(tmp_path: Path):
    """Verify padding invariance, eval determinism, state_dict roundtrip, max_len truncation, and half precision stability."""
    enc, input_ids, attn_mask, byte_ids, byte_mask, char_ids, char_mask, script_feats = _tiny_encoder_and_inputs()
    model = ScriptAwareDualStreamClassifier(
        encoder=enc,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode="full",
        proj_dim=32,
        dropout=0.25,
    )
    model.eval()

    # 1. Changing padded token values where mask == 0 (per-sample) must not alter outputs
    altered_ids = input_ids.clone()
    altered_ids[:, -2:] = 55
    altered_bytes = byte_ids.clone()
    for row_idx in range(byte_ids.shape[0]):
        altered_bytes[row_idx, byte_mask[row_idx] == 0] = 99
    with torch.no_grad():
        o1 = model(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
        o2 = model(altered_ids, attn_mask, altered_bytes, byte_mask, script_feats, char_ids, char_mask)
        o3 = model(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
    assert torch.allclose(o1["cat_logits"], o2["cat_logits"], atol=1e-5)
    assert torch.allclose(o1["cat_logits"], o3["cat_logits"], atol=1e-6)

    # 2. Serialization roundtrip preserves exact logits & temperature buffers
    model.temperature_cat.fill_(1.37)
    ckpt = tmp_path / "dual_roundtrip.pt"
    torch.save(model.state_dict(), ckpt)
    reloaded = ScriptAwareDualStreamClassifier(
        encoder=enc, hidden_size=32, fusion_type="gated", ablation_mode="full", proj_dim=32, dropout=0.25
    )
    reloaded.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    reloaded.eval()
    with torch.no_grad():
        o_reload = reloaded(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
    assert torch.allclose(o1["cat_logits"], o_reload["cat_logits"], atol=1e-6)
    assert float(reloaded.temperature_cat.item()) == pytest.approx(1.37, abs=1e-5)

    # 3. Sequence length truncation respects exact bounds
    long_text = "word " * 400
    b_trunc, bm_trunc = encode_utf8_bytes_batch([long_text], max_bytes=64)
    c_trunc, cm_trunc = encode_unicode_chars_batch([long_text], max_chars=48)
    assert b_trunc.shape == (1, 64) and bm_trunc.sum().item() == 64.0
    assert c_trunc.shape == (1, 48) and cm_trunc.sum().item() == 48.0
    assert extract_script_linguistic_features([long_text]).shape == (1, len(SCRIPT_FEATURE_NAMES))

    # 4. Mixed-precision bfloat16/float16 forward finite check with autocast + temperature fitting
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_bf16 = model(input_ids, attn_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
    assert torch.isfinite(o_bf16["cat_logits"]).all()

    temp = fit_temperature_scaler(o1["cat_logits"].detach().numpy(), [0, 1])
    assert 0.1 <= temp <= 10.0
    assert json.dumps({"temp": temp}) is not None
