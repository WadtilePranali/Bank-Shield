"""Phase 5 benchmark comparing fine-tuned DistilBERT against zero-shot LLM prompting.

Usage:
    python -m app.finetune.compare_prompting
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.finetune.data import FRAUD_CLASS_NAMES, ComplaintExample, load_banking77_fraud_splits
from app.finetune.train_distilbert import _percentile, train_and_evaluate_distilbert

FINETUNE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = FINETUNE_DIR / "comparison_results.json"
TRADEOFFS_PATH = FINETUNE_DIR / "FINETUNE_TRADE_OFFS.md"

LABEL_DESCRIPTIONS = {
    "card_payment_not_recognised": "Customer sees an unfamiliar or unrecognized card charge/payment.",
    "cash_withdrawal_not_recognised": "Customer sees an unfamiliar ATM or cash withdrawal on statement.",
    "compromised_card": "Customer suspects card details were hacked, leaked, or cloned.",
    "direct_debit_payment_not_recognised": "Customer does not recognize an automated direct debit payment.",
    "lost_or_stolen_card": "Customer physically lost their card or had it stolen.",
    "transfer_not_received_by_recipient": "Money transfer was sent but recipient never received it.",
}


def build_classification_prompt(text: str) -> str:
    options = "\n".join(f"- {name}: {desc}" for name, desc in LABEL_DESCRIPTIONS.items())
    return (
        "Classify the banking customer complaint into EXACTLY ONE of these 6 labels:\n"
        f"{options}\n\n"
        f"Complaint: {text}\n"
        "Respond with ONLY the exact snake_case label name:"
    )


def parse_predicted_label(raw_output: str) -> int | None:
    """Map model output back to one of the 6 canonical label indices, or None if unparseable."""
    cleaned = raw_output.strip().lower().replace("-", "_").replace(" ", "_")
    for idx, label in enumerate(FRAUD_CLASS_NAMES):
        if label in cleaned:
            return idx
    raw_lower = raw_output.lower()
    if "stolen" in raw_lower or "lost" in raw_lower:
        return FRAUD_CLASS_NAMES.index("lost_or_stolen_card")
    if "compromised" in raw_lower or "hacked" in raw_lower or "cloned" in raw_lower:
        return FRAUD_CLASS_NAMES.index("compromised_card")
    if "direct debit" in raw_lower:
        return FRAUD_CLASS_NAMES.index("direct_debit_payment_not_recognised")
    if "cash" in raw_lower or "atm" in raw_lower or "withdrawal" in raw_lower:
        return FRAUD_CLASS_NAMES.index("cash_withdrawal_not_recognised")
    if "transfer" in raw_lower or "recipient" in raw_lower:
        return FRAUD_CLASS_NAMES.index("transfer_not_received_by_recipient")
    if "card payment" in raw_lower or "recognised" in raw_lower or "recognized" in raw_lower:
        return FRAUD_CLASS_NAMES.index("card_payment_not_recognised")
    return None


def evaluate_flan_t5_prompting(
    test_examples: list[ComplaintExample],
    model_name: str = "google/flan-t5-small",
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cpu")
    model.eval()

    preds: list[int] = []
    refs: list[int] = []
    unparseable = 0
    latencies_ms: list[float] = []

    with torch.no_grad():
        for ex in test_examples:
            prompt = build_classification_prompt(ex.text)
            t0 = time.perf_counter()
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320)
            out_ids = model.generate(**inputs, max_new_tokens=20)
            raw = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000)

            parsed = parse_predicted_label(raw)
            if parsed is None:
                unparseable += 1
                # Assign sentinel -1 so unparseable completions are scored strictly wrong.
                preds.append(-1)
            else:
                preds.append(parsed)
            refs.append(ex.label_id)

    per_class = f1_score(refs, preds, average=None, labels=list(range(len(FRAUD_CLASS_NAMES))), zero_division=0)
    # Macro F1 strictly over the 6 true classes (predictions outside 0..5 lower recall/precision naturally).
    macro_f1 = round(float(sum(per_class.tolist()) / len(FRAUD_CLASS_NAMES)), 4)

    return {
        "model": f"{model_name} (zero-shot prompting, CPU)",
        "status": "evaluated",
        "device": "cpu",
        "train_examples": 0,
        "train_wall_seconds": 0.0,
        "train_cost_usd": 0.0,
        "inference_cost_per_1k_usd": 0.0,
        "accuracy": round(float(accuracy_score(refs, preds)), 4),
        "macro_f1": macro_f1,
        "unparseable_rate": round(unparseable / len(test_examples), 4),
        "per_class_f1": {
            name: round(float(score), 4)
            for name, score in zip(FRAUD_CLASS_NAMES, per_class.tolist())
        },
        "latency_median_ms": round(statistics.median(latencies_ms), 2),
        "latency_p95_ms": _percentile(latencies_ms, 95),
        "num_test_examples": len(test_examples),
    }


def run_comparison(
    epochs: int = 3,
    results_path: Path = RESULTS_PATH,
    tradeoffs_path: Path = TRADEOFFS_PATH,
) -> dict[str, Any]:
    splits = load_banking77_fraud_splits()
    test_examples = splits["test"]

    ft_metrics = train_and_evaluate_distilbert(epochs=epochs)
    prompt_metrics = evaluate_flan_t5_prompting(test_examples)

    has_hosted_key = any(os.getenv(k) for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"))
    hosted_entry: dict[str, Any] = {
        "model": "hosted-llm (zero-shot prompting)",
        "status": "not_run" if not has_hosted_key else "configured_skipped_default",
        "reason": "No hosted API key set (GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY).",
    }

    report = {
        "dataset": "PolyAI/banking77 (6 fraud & card-security classes)",
        "classes": list(FRAUD_CLASS_NAMES),
        "splits": {
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test_untouched": len(test_examples),
        },
        "models": [ft_metrics, prompt_metrics, hosted_entry],
    }
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_tradeoffs(report, tradeoffs_path=tradeoffs_path)
    return report


def _write_tradeoffs(report: dict[str, Any], tradeoffs_path: Path = TRADEOFFS_PATH) -> None:
    lines = [
        "# Phase 5: Fine-Tuning DistilBERT vs. Prompting Trade-offs",
        "",
        f"- **Dataset:** `{report['dataset']}`",
        f"- **Splits:** train=`{report['splits']['train']}`, val=`{report['splits']['val']}`, untouched test=`{report['splits']['test_untouched']}`",
        "",
        "| Approach | Status | Accuracy | Macro F1 | Median Latency (ms) | p95 Latency (ms) | Train Time (s) | Train + Inference Cost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        if m.get("status") != "evaluated":
            lines.append(f"| {m['model']} | not run ({m.get('reason', '')}) | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {m['model']} | evaluated | {m['accuracy']*100:.2f}% | {m['macro_f1']*100:.2f}% | "
            f"{m['latency_median_ms']:.1f} | {m['latency_p95_ms']:.1f} | {m['train_wall_seconds']:.1f} | "
            f"${m['train_cost_usd']:.4f} train / ${m['inference_cost_per_1k_usd']:.4f} per 1k |"
        )
    tradeoffs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(json.dumps(run_comparison(), indent=2))
