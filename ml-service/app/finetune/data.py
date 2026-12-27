"""Dataset loader for the 6 fraud/security complaint classes of PolyAI/banking77."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from datasets import load_dataset

FRAUD_CLASS_NAMES: tuple[str, ...] = (
    "card_payment_not_recognised",
    "cash_withdrawal_not_recognised",
    "compromised_card",
    "direct_debit_payment_not_recognised",
    "lost_or_stolen_card",
    "transfer_not_received_by_recipient",
)


@dataclass(frozen=True)
class ComplaintExample:
    text: str
    label_id: int
    label_name: str


def _stratified_split(
    examples: Sequence[ComplaintExample],
    val_fraction: float,
    seed: int,
) -> tuple[list[ComplaintExample], list[ComplaintExample]]:
    by_class: dict[int, list[ComplaintExample]] = {}
    for item in examples:
        by_class.setdefault(item.label_id, []).append(item)

    rng = random.Random(seed)
    train_out: list[ComplaintExample] = []
    val_out: list[ComplaintExample] = []
    for label_id in sorted(by_class):
        bucket = list(by_class[label_id])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_fraction)))
        val_out.extend(bucket[:n_val])
        train_out.extend(bucket[n_val:])

    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def load_banking77_fraud_splits(
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[ComplaintExample]]:
    """Load official PolyAI/banking77 train and untouched test splits filtered to 6 fraud classes."""
    ds_train = load_dataset("PolyAI/banking77", split="train")
    ds_test = load_dataset("PolyAI/banking77", split="test")

    all_names: list[str] = ds_train.features["label"].names
    name_to_local = {name: idx for idx, name in enumerate(FRAUD_CLASS_NAMES)}
    orig_to_local = {
        all_names.index(name): name_to_local[name]
        for name in FRAUD_CLASS_NAMES
    }

    def _extract(split_ds) -> list[ComplaintExample]:
        out: list[ComplaintExample] = []
        for row in split_ds:
            orig_id = int(row["label"])
            if orig_id in orig_to_local:
                local_id = orig_to_local[orig_id]
                out.append(
                    ComplaintExample(
                        text=str(row["text"]).strip(),
                        label_id=local_id,
                        label_name=FRAUD_CLASS_NAMES[local_id],
                    )
                )
        return out

    raw_train = _extract(ds_train)
    test_examples = _extract(ds_test)
    # Remove any exact/case-insensitive duplicates of untouched test queries from train/val.
    test_norm_texts = {ex.text.lower() for ex in test_examples}
    seen_train: set[str] = set()
    clean_raw_train: list[ComplaintExample] = []
    for ex in raw_train:
        key = ex.text.lower()
        if key in test_norm_texts or key in seen_train:
            continue
        seen_train.add(key)
        clean_raw_train.append(ex)

    train_examples, val_examples = _stratified_split(clean_raw_train, val_fraction=val_fraction, seed=seed)

    return {
        "train": train_examples,
        "val": val_examples,
        "test": test_examples,
    }
