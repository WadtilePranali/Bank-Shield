"""
audit_paysim.py — Phase 1 Dataset Audit, Leakage Detection, and Leak-Free Baseline.

Analyzes PaySim (real-world-inspired mobile money fraud simulation, ~6.36M rows)
for:
  1. Class imbalance across transaction types
  2. Data leakage in post-transaction balance columns (newbalanceOrig, newbalanceDest)
  3. Chronological (step-based) split evaluation comparing:
       - Leaky model (uses newbalanceOrig & newbalanceDest)
       - Leak-free pre-transaction model (pre-authorization signals only)
  4. Imbalance-aware evaluation metrics: PR-AUC, Precision, Recall, F1, ROC-AUC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

DEFAULT_PAYSIM_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "paysim" / "paysim.csv"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parents[2] / "trained_models" / "phase1_audit_metrics.json"

TYPE_MAP = {"CASH_IN": 0, "CASH_OUT": 1, "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4}

LEAKY_COLUMNS = ["newbalanceOrig", "newbalanceDest"]
PRE_TXN_FEATURES = [
    "step",
    "hour_of_day",
    "type_enc",
    "amount",
    "amount_log",
    "oldbalanceOrg",
    "oldbalanceDest",
    "orig_bal_zero",
    "dest_bal_zero",
    "amount_to_orig_ratio",
    "exact_drain_attempt",
]


def evaluate_imbalanced_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float | None = None
) -> dict[str, Any]:
    """Compute imbalance-aware metrics (PR-AUC, precision, recall, F1, ROC-AUC)."""
    if threshold is None:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        if len(thresholds) == 0:
            threshold = 0.5
        else:
            p, r = precisions[:-1], recalls[:-1]
            denom = p + r
            f1s = np.where(denom > 0, 2 * p * r / denom, 0.0)
            threshold = float(thresholds[int(np.argmax(f1s))])

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def analyze_paysim_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """
    Quantify how PaySim's post-transaction balance columns leak the fraud label.

    In PaySim, fraudulent transactions are simulated with distinct balance-update
    side effects:
      - In fraud cases, `oldbalanceOrg - amount == newbalanceOrig` almost always
        holds cleanly or drains `newbalanceOrig` to 0, whereas legitimate
        transactions often show `errorBalanceOrig != 0` or simulator quirks.
      - Conversely, for fraudulent TRANSFERs, the simulator frequently cancels the
        credit to the destination account (`newbalanceDest == oldbalanceDest == 0`
        despite `amount > 0`), making `errorBalanceDest = oldbalanceDest + amount - newbalanceDest`
        a post-hoc simulator artifact that is NOT available before authorization.
    """
    fraud = df[df["isFraud"] == 1]
    legit = df[df["isFraud"] == 0]

    # Pre- vs post-transaction discrepancies (require newbalance* columns)
    err_orig = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    err_dest = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    # When destination ends with 0 balance even though amount > 0 (classic PaySim leak on TRANSFER/CASH_OUT)
    tc = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    dest_unchanged_zero = (
        (tc["newbalanceDest"] == 0)
        & (tc["oldbalanceDest"] == 0)
        & (tc["amount"] > 0)
    )
    tc_fraud_rate_overall = float(tc["isFraud"].mean()) if len(tc) else 0.0
    tc_fraud_rate_dest_zero = (
        float(tc.loc[dest_unchanged_zero, "isFraud"].mean())
        if dest_unchanged_zero.any()
        else 0.0
    )

    # Origin exact drain (observable pre-txn, but PaySim simulator almost exclusively
    # sets amount == oldbalanceOrg for fraud, making it a simulator artifact)
    exact_drain = (df["oldbalanceOrg"] > 0) & np.isclose(
        df["amount"].values, df["oldbalanceOrg"].values, rtol=1e-4, atol=1e-2
    )
    exact_drain_fraud_rate = float(df.loc[exact_drain, "isFraud"].mean()) if exact_drain.any() else 0.0
    non_exact_drain_fraud_count = int(df.loc[~exact_drain, "isFraud"].sum())

    post_orig_zero_fraud = float((fraud["newbalanceOrig"] == 0).mean()) if len(fraud) else 0.0
    post_orig_zero_legit = float((legit["newbalanceOrig"] == 0).mean()) if len(legit) else 0.0

    type_breakdown = {}
    for t_name, grp in df.groupby("type"):
        type_breakdown[str(t_name)] = {
            "count": int(len(grp)),
            "fraud_count": int(grp["isFraud"].sum()),
            "fraud_rate": round(float(grp["isFraud"].mean()), 6),
        }

    return {
        "total_rows": int(len(df)),
        "total_fraud": int(df["isFraud"].sum()),
        "fraud_rate": round(float(df["isFraud"].mean()), 6),
        "type_breakdown": type_breakdown,
        "post_orig_zero_rate_in_fraud": round(post_orig_zero_fraud, 4),
        "post_orig_zero_rate_in_legit": round(post_orig_zero_legit, 4),
        "exact_drain_count": int(exact_drain.sum()),
        "exact_drain_fraud_rate": round(exact_drain_fraud_rate, 5),
        "non_exact_drain_fraud_count": non_exact_drain_fraud_count,
        "transfer_cashout_fraud_rate": round(tc_fraud_rate_overall, 5),
        "transfer_cashout_dest_zero_after_txn_fraud_rate": round(tc_fraud_rate_dest_zero, 5),
        "error_balance_orig_zero_rate_in_fraud": round(
            float((np.isclose(err_orig[df["isFraud"] == 1], 0.0, atol=1e-2)).mean()), 4
        ) if len(fraud) else 0.0,
        "error_balance_dest_nonzero_rate_in_fraud": round(
            float((np.abs(err_dest[df["isFraud"] == 1]) > 1e-2).mean()), 4
        ) if len(fraud) else 0.0,
    }


def build_features(
    df: pd.DataFrame, include_leaky: bool = False, include_balances: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """
    Construct feature matrix from PaySim rows.
    - include_leaky=False excludes newbalanceOrig, newbalanceDest, and errorBalance*.
    - include_balances=False also excludes oldbalance* and drain ratios to evaluate
      transaction-only signals free of PaySim's balance-drain simulator artifact.
    """
    out = pd.DataFrame(index=df.index)
    out["step"] = df["step"].astype(np.float32)
    out["hour_of_day"] = (df["step"] % 24).astype(np.float32)
    out["type_enc"] = df["type"].map(TYPE_MAP).fillna(-1).astype(np.float32)
    out["amount"] = df["amount"].astype(np.float32)
    out["amount_log"] = np.log1p(np.maximum(df["amount"].values, 0.0)).astype(np.float32)
    cols = ["step", "hour_of_day", "type_enc", "amount", "amount_log"]

    if include_balances:
        out["oldbalanceOrg"] = df["oldbalanceOrg"].astype(np.float32)
        out["oldbalanceDest"] = df["oldbalanceDest"].astype(np.float32)
        out["orig_bal_zero"] = (df["oldbalanceOrg"] == 0).astype(np.float32)
        out["dest_bal_zero"] = (df["oldbalanceDest"] == 0).astype(np.float32)
        out["amount_to_orig_ratio"] = np.clip(
            df["amount"].values / (df["oldbalanceOrg"].values + 1.0), 0.0, 100.0
        ).astype(np.float32)
        out["exact_drain_attempt"] = (
            (df["oldbalanceOrg"] > 0)
            & np.isclose(df["amount"].values, df["oldbalanceOrg"].values, rtol=1e-4, atol=1e-2)
        ).astype(np.float32)
        cols = list(PRE_TXN_FEATURES)

    if include_leaky:
        out["newbalanceOrig"] = df["newbalanceOrig"].astype(np.float32)
        out["newbalanceDest"] = df["newbalanceDest"].astype(np.float32)
        out["errorBalanceOrig"] = (
            df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        ).astype(np.float32)
        out["errorBalanceDest"] = (
            df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
        ).astype(np.float32)
        cols.extend(["newbalanceOrig", "newbalanceDest", "errorBalanceOrig", "errorBalanceDest"])

    return out[cols], cols


def run_paysim_audit(
    csv_path: Path = DEFAULT_PAYSIM_PATH,
    max_rows: int | None = None,
    save_path: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run full PaySim leakage analysis and chronological XGBoost benchmark."""
    usecols = [
        "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud",
    ]
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
    }
    print(f"[audit] Loading PaySim from {csv_path} (max_rows={max_rows})...")
    df = pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, nrows=max_rows)
    leakage = analyze_paysim_leakage(df)
    print(f"[audit] Loaded {leakage['total_rows']:,} rows ({leakage['total_fraud']:,} fraud, {leakage['fraud_rate']*100:.4f}%)")

    # Chronological split by simulation hour `step` (no future leakage)
    max_step = int(df["step"].max())
    val_start = int(max_step * 0.65)
    test_start = int(max_step * 0.80)

    train_mask = df["step"] <= val_start
    val_mask = (df["step"] > val_start) & (df["step"] <= test_start)
    test_mask = df["step"] > test_start

    y_train = df.loc[train_mask, "isFraud"].values
    y_val = df.loc[val_mask, "isFraud"].values
    y_test = df.loc[test_mask, "isFraud"].values

    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    results: dict[str, Any] = {
        "dataset": "PaySim",
        "split": {
            "strategy": "chronological_by_step",
            "max_step": max_step,
            "val_start_step": val_start,
            "test_start_step": test_start,
            "train_rows": int(train_mask.sum()),
            "val_rows": int(val_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "train_fraud": int(y_train.sum()),
            "val_fraud": int(y_val.sum()),
            "test_fraud": int(y_test.sum()),
            "scale_pos_weight": round(spw, 2),
        },
        "leakage_analysis": leakage,
    }

    for label, include_leaky, include_balances in [
        ("leaky_with_post_balances", True, True),
        ("leak_free_pre_txn", False, True),
        ("no_balance_columns_txn_only", False, False),
    ]:
        X_all, feat_cols = build_features(
            df, include_leaky=include_leaky, include_balances=include_balances
        )
        X_tr, X_va, X_te = X_all[train_mask], X_all[val_mask], X_all[test_mask]

        model = XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            early_stopping_rounds=20,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)

        val_prob = model.predict_proba(X_va)[:, 1]
        val_metrics = evaluate_imbalanced_predictions(y_val, val_prob, threshold=None)
        test_prob = model.predict_proba(X_te)[:, 1]
        test_metrics = evaluate_imbalanced_predictions(y_test, test_prob, threshold=val_metrics["threshold"])

        imp = {
            col: round(float(score), 4)
            for col, score in sorted(
                zip(feat_cols, model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        }
        results[label] = {
            "features": feat_cols,
            "val": val_metrics,
            "test": test_metrics,
            "top_feature_importances": imp,
        }
        print(
            f"[{label}] Test PR-AUC={test_metrics['pr_auc']} | "
            f"Precision={test_metrics['precision']} | Recall={test_metrics['recall']} | "
            f"F1={test_metrics['f1']} | ROC-AUC={test_metrics['roc_auc']}"
        )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[audit] Saved Phase 1 metrics report to {save_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="BankShield Phase 1 PaySim Leakage & Baseline Audit")
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_PAYSIM_PATH)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick smoke runs")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    run_paysim_audit(csv_path=args.csv_path, max_rows=args.max_rows, save_path=args.output)


if __name__ == "__main__":
    main()
