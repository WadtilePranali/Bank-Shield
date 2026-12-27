"""Phase 5 tests for DistilBERT fine-tuning vs. zero-shot prompting."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from app.finetune.compare_prompting import build_classification_prompt, parse_predicted_label
from app.finetune.data import FRAUD_CLASS_NAMES, load_banking77_fraud_splits


def test_banking77_splits_are_disjoint_and_balanced():
    splits = load_banking77_fraud_splits()
    train_texts = {e.text for e in splits["train"]}
    val_texts = {e.text for e in splits["val"]}
    test_texts = {e.text for e in splits["test"]}

    assert len(splits["test"]) == 240
    assert len(splits["train"]) > 500
    assert len(splits["val"]) > 80
    # Ensure zero leakage between train/val and untouched test set.
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
    assert set(e.label_id for e in splits["test"]) == set(range(len(FRAUD_CLASS_NAMES)))


def test_prompt_builder_and_label_parser():
    prompt = build_classification_prompt("I do not recognise a transaction on my statement.")
    for name in FRAUD_CLASS_NAMES:
        assert name in prompt

    assert parse_predicted_label("card_payment_not_recognised") == 0
    assert parse_predicted_label("My card was stolen yesterday") == FRAUD_CLASS_NAMES.index("lost_or_stolen_card")
    assert parse_predicted_label("gibberish unrelated text") is None


def test_pytorch_distilbert_training_step_updates_weights():
    cfg = DistilBertConfig(vocab_size=128, dim=32, n_layers=1, n_heads=2, hidden_dim=64, num_labels=6)
    model = DistilBertForSequenceClassification(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = model.classifier.weight.detach().clone()

    input_ids = torch.randint(0, 128, (4, 16))
    mask = torch.ones((4, 16), dtype=torch.long)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
    out.loss.backward()
    optimizer.step()

    assert not torch.allclose(before, model.classifier.weight.detach())


def test_colab_notebook_and_comparison_results_valid():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "phase5_distilbert_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 3

    results_path = Path(__file__).resolve().parents[1] / "app" / "finetune" / "comparison_results.json"
    if results_path.exists():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        assert data["splits"]["test_untouched"] == 240
        evaluated = [m for m in data["models"] if m.get("status") == "evaluated"]
        assert len(evaluated) >= 2
