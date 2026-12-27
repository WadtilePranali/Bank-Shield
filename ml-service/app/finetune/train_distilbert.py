"""PyTorch fine-tuning of DistilBERT on banking77 fraud/dispute complaints."""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from app.finetune.data import FRAUD_CLASS_NAMES, ComplaintExample, load_banking77_fraud_splits

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "data" / "models" / "distilbert_banking_fraud"
BASE_MODEL_NAME = "distilbert-base-uncased"


class ComplaintDataset(Dataset):
    def __init__(self, examples: list[ComplaintExample], tokenizer, max_length: int = 64) -> None:
        self.examples = examples
        self.encodings = tokenizer(
            [e.text for e in examples],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor([e.label_id for e in examples], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def evaluate_classifier(
    model: torch.nn.Module,
    tokenizer,
    examples: list[ComplaintExample],
    device: torch.device,
    max_length: int = 64,
) -> dict[str, Any]:
    """Measure test accuracy, macro F1, per-class F1, and single-example latency."""
    model.eval()
    preds: list[int] = []
    refs: list[int] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for ex in examples:
            t0 = time.perf_counter()
            enc = tokenizer(
                ex.text,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            pred = int(torch.argmax(logits, dim=-1).item())
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            preds.append(pred)
            refs.append(ex.label_id)

    per_class = f1_score(refs, preds, average=None, labels=list(range(len(FRAUD_CLASS_NAMES))), zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(refs, preds)), 4),
        "macro_f1": round(float(f1_score(refs, preds, average="macro", zero_division=0)), 4),
        "per_class_f1": {
            name: round(float(score), 4)
            for name, score in zip(FRAUD_CLASS_NAMES, per_class.tolist())
        },
        "latency_median_ms": round(statistics.median(latencies_ms), 2),
        "latency_p95_ms": _percentile(latencies_ms, 95),
        "num_test_examples": len(examples),
    }


def train_and_evaluate_distilbert(
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_length: int = 64,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    max_train_samples: int | None = None,
) -> dict[str, Any]:
    """Fine-tune distilbert-base-uncased in pure PyTorch and evaluate on untouched test split."""
    torch.manual_seed(42)
    splits = load_banking77_fraud_splits()
    train_examples = splits["train"][:max_train_samples] if max_train_samples else splits["train"]
    val_examples = splits["val"]
    test_examples = splits["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(FRAUD_CLASS_NAMES),
        id2label={i: n for i, n in enumerate(FRAUD_CLASS_NAMES)},
        label2id={n: i for i, n in enumerate(FRAUD_CLASS_NAMES)},
    ).to(device)

    train_loader = DataLoader(ComplaintDataset(train_examples, tokenizer, max_length), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_metrics = evaluate_classifier(model, tokenizer, val_examples, device, max_length=max_length)
        avg_loss = round(running_loss / max(len(train_loader), 1), 4)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"]})
        print(f"[distilbert] epoch={epoch}/{epochs} loss={avg_loss:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f}")

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_wall_seconds = round(time.perf_counter() - t_train_start, 2)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    test_metrics = evaluate_classifier(model, tokenizer, test_examples, device, max_length=max_length)
    return {
        "model": f"distilbert-base-uncased (fine-tuned PyTorch, {device.type})",
        "status": "evaluated",
        "device": device.type,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "epochs": epochs,
        "train_wall_seconds": train_wall_seconds,
        "train_cost_usd": 0.0,  # Local workstation CPU ($0); see colab notebook for GPU pricing comparison
        "inference_cost_per_1k_usd": 0.0,
        "best_val_macro_f1": best_val_f1,
        "history": history,
        **test_metrics,
    }


if __name__ == "__main__":
    import json

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(json.dumps(train_and_evaluate_distilbert(), indent=2))
