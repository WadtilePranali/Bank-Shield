"""Unit & convergence tests for Phase 7 Transformer-from-scratch implementation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TF_DIR = Path(__file__).resolve().parents[1]
if str(TF_DIR) not in sys.path:
    sys.path.insert(0, str(TF_DIR))

from model import (
    MultiHeadAttention,
    SinusoidalPositionalEncoding,
    TinyTransformerSeq2Seq,
    make_causal_mask,
    scaled_dot_product_attention,
)
from train_toy import generate_reversal_dataset, train_toy_transformer


def test_scaled_dot_product_attention_respects_causal_mask():
    q = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 4, 6, 8)
    v = torch.randn(2, 4, 6, 8)
    mask = make_causal_mask(6, q.device)

    out, weights = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert out.shape == (2, 4, 6, 8)
    # Row probabilities must sum to 1.0, and upper triangle must be strictly 0.0.
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-5)
    upper = torch.triu(weights, diagonal=1)
    assert torch.all(upper == 0.0)


def test_positional_encoding_and_multihead_shapes():
    pe = SinusoidalPositionalEncoding(d_model=32, max_len=50, dropout=0.0)
    x = torch.zeros(3, 10, 32)
    out = pe(x)
    assert out.shape == (3, 10, 32)
    # Distinct positions must yield distinct vectors.
    assert not torch.allclose(out[0, 0], out[0, 1])

    mha = MultiHeadAttention(d_model=32, num_heads=4, dropout=0.0)
    y = mha(out, out, out)
    assert y.shape == (3, 10, 32)


def test_no_builtin_transformer_modules_used():
    model = TinyTransformerSeq2Seq(vocab_size=23)
    for mod in model.modules():
        assert not isinstance(mod, (torch.nn.Transformer, torch.nn.MultiheadAttention))


def test_toy_reversal_convergence_smoke(tmp_path):
    # Fast check with 50 steps/epoch verifies loss drop and non-trivial reversal learning in CI.
    report = train_toy_transformer(
        epochs=18,
        train_samples=1600,
        test_samples=150,
        batch_size=32,
        results_path=tmp_path / "toy.json",
    )
    assert report["history"][-1]["train_loss"] < report["history"][0]["train_loss"] * 0.35
    assert report["final_test_metrics"]["exact_sequence_accuracy"] >= 0.65
    assert report["final_test_metrics"]["token_accuracy"] >= 0.80


def test_committed_toy_results_valid_if_present():
    results_path = TF_DIR / "toy_results.json"
    if results_path.exists():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        assert data["final_test_metrics"]["exact_sequence_accuracy"] >= 0.90
