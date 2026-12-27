"""Train and evaluate TinyTransformerSeq2Seq on variable-length sequence reversal.

Usage:
    python transformer-from-scratch/train_toy.py
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from model import TinyTransformerSeq2Seq

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_START = 3
VOCAB_SIZE = 23  # 0=PAD, 1=BOS, 2=EOS, 3..22=20 content tokens
MAX_SEQ_LEN = 12


def generate_reversal_dataset(
    num_samples: int,
    min_len: int = 4,
    max_len: int = 10,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (src, tgt_in, tgt_out) tensors for variable-length sequence reversal."""
    rng = random.Random(seed)
    src_batch = torch.full((num_samples, max_len), PAD_ID, dtype=torch.long)
    tgt_in_batch = torch.full((num_samples, max_len + 1), PAD_ID, dtype=torch.long)
    tgt_out_batch = torch.full((num_samples, max_len + 1), PAD_ID, dtype=torch.long)

    for i in range(num_samples):
        length = rng.randint(min_len, max_len)
        tokens = [rng.randint(VOCAB_START, VOCAB_SIZE - 1) for _ in range(length)]
        rev = list(reversed(tokens))

        src_batch[i, :length] = torch.tensor(tokens, dtype=torch.long)
        tgt_in_batch[i, : length + 1] = torch.tensor([BOS_ID] + rev, dtype=torch.long)
        tgt_out_batch[i, : length + 1] = torch.tensor(rev + [EOS_ID], dtype=torch.long)

    return src_batch, tgt_in_batch, tgt_out_batch


def evaluate_autoregressive(
    model: TinyTransformerSeq2Seq,
    src: torch.Tensor,
    tgt_out: torch.Tensor,
) -> dict[str, float]:
    """Compute exact sequence-level match and token-level accuracy via greedy decoding."""
    preds = model.greedy_decode(src, max_steps=tgt_out.size(1))
    total_seqs = src.size(0)
    exact_matches = 0
    correct_tokens = 0
    total_tokens = 0

    for i in range(total_seqs):
        ref = [t for t in tgt_out[i].tolist() if t != PAD_ID]
        pred_raw = preds[i].tolist()
        if EOS_ID in pred_raw:
            pred = pred_raw[: pred_raw.index(EOS_ID) + 1]
        else:
            pred = pred_raw[: len(ref)]

        if pred == ref:
            exact_matches += 1
        for r, p in zip(ref, pred):
            correct_tokens += int(r == p)
        total_tokens += len(ref)

    return {
        "exact_sequence_accuracy": round(exact_matches / max(total_seqs, 1), 4),
        "token_accuracy": round(correct_tokens / max(total_tokens, 1), 4),
    }


def train_toy_transformer(
    epochs: int = 24,
    train_samples: int = 3200,
    test_samples: int = 400,
    batch_size: int = 64,
    results_path: Path | None = MODULE_DIR / "toy_results.json",
) -> dict[str, Any]:
    torch.manual_seed(42)
    src_tr, tin_tr, tout_tr = generate_reversal_dataset(train_samples, seed=101)
    src_te, _, tout_te = generate_reversal_dataset(test_samples, seed=202)

    train_loader = DataLoader(TensorDataset(src_tr, tin_tr, tout_tr), batch_size=batch_size, shuffle=True)

    model = TinyTransformerSeq2Seq(
        vocab_size=VOCAB_SIZE,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        dropout=0.1,
        max_len=32,
    )
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, betas=(0.9, 0.98), weight_decay=1e-4)
    total_steps = len(train_loader) * epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for s_b, ti_b, to_b in train_loader:
            optimizer.zero_grad()
            logits = model(s_b, ti_b)
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), to_b.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())

        avg_loss = round(epoch_loss / len(train_loader), 4)
        if epoch in (1, epochs // 2, epochs):
            eval_m = evaluate_autoregressive(model, src_te, tout_te)
            history.append({"epoch": epoch, "train_loss": avg_loss, **eval_m})
            print(f"[transformer] epoch={epoch:02d}/{epochs} loss={avg_loss:.4f} test_seq_acc={eval_m['exact_sequence_accuracy']:.4f}")

    train_s = round(time.perf_counter() - t0, 2)
    final_metrics = evaluate_autoregressive(model, src_te, tout_te)

    # Sample decoding trace for README / portfolio inspection
    sample_src = src_te[:3]
    sample_pred = model.greedy_decode(sample_src, max_steps=12)
    examples = []
    for i in range(3):
        in_toks = [t for t in sample_src[i].tolist() if t != PAD_ID]
        out_raw = sample_pred[i].tolist()
        out_toks = out_raw[: out_raw.index(EOS_ID)] if EOS_ID in out_raw else out_raw
        examples.append({
            "input_tokens": in_toks,
            "expected_reversed": list(reversed(in_toks)),
            "predicted_tokens": out_toks,
        })

    report = {
        "task": "Variable-length token sequence reversal (lengths 4..10, vocab 20 + PAD/BOS/EOS)",
        "architecture": {
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 2,
            "d_ff": 128,
            "trainable_parameters": param_count,
        },
        "train_samples": train_samples,
        "test_samples": test_samples,
        "epochs": epochs,
        "train_seconds": train_s,
        "final_test_metrics": final_metrics,
        "history": history,
        "decoded_examples": examples,
    }
    if results_path is not None:
        results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(train_toy_transformer(), indent=2))
