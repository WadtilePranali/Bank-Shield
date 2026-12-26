"""
Tests for Phase 1 PaySim leakage audit and imbalance-aware evaluation helpers.
"""

import numpy as np
import pandas as pd

from app.training.audit_paysim import (
    LEAKY_COLUMNS,
    PRE_TXN_FEATURES,
    analyze_paysim_leakage,
    build_features,
    evaluate_imbalanced_predictions,
)


def _sample_paysim_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 2, 3, 4, 5, 6],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "TRANSFER", "CASH_IN", "CASH_OUT"],
            "amount": [120.0, 50000.0, 50000.0, 200.0, 1000.0, 80000.0],
            "oldbalanceOrg": [500.0, 50000.0, 50000.0, 2000.0, 300.0, 80000.0],
            "newbalanceOrig": [380.0, 0.0, 0.0, 1800.0, 1300.0, 0.0],
            "oldbalanceDest": [0.0, 0.0, 1000.0, 500.0, 2000.0, 0.0],
            "newbalanceDest": [0.0, 0.0, 51000.0, 700.0, 1000.0, 80000.0],
            "isFraud": [0, 1, 1, 0, 0, 1],
        }
    )


def test_leak_free_feature_builder_excludes_post_transaction_balances():
    df = _sample_paysim_df()
    X_clean, cols_clean = build_features(df, include_leaky=False)
    for col in LEAKY_COLUMNS + ["errorBalanceOrig", "errorBalanceDest"]:
        assert col not in cols_clean
        assert col not in X_clean.columns
    assert cols_clean == PRE_TXN_FEATURES
    assert not X_clean.isna().any().any()


def test_leaky_feature_builder_includes_post_transaction_balances():
    df = _sample_paysim_df()
    X_leaky, cols_leaky = build_features(df, include_leaky=True)
    for col in LEAKY_COLUMNS + ["errorBalanceOrig", "errorBalanceDest"]:
        assert col in cols_leaky
        assert col in X_leaky.columns


def test_analyze_paysim_leakage_detects_fraud_rate_and_post_balance_artifacts():
    df = _sample_paysim_df()
    report = analyze_paysim_leakage(df)
    assert report["total_rows"] == 6
    assert report["total_fraud"] == 3
    assert report["post_orig_zero_rate_in_fraud"] == 1.0
    assert report["error_balance_orig_zero_rate_in_fraud"] == 1.0
    assert report["transfer_cashout_dest_zero_after_txn_fraud_rate"] == 1.0


def test_evaluate_imbalanced_predictions_returns_pr_auc_and_confusion_counts():
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.12, 0.2, 0.25, 0.3, 0.4, 0.7, 0.85, 0.95])
    metrics = evaluate_imbalanced_predictions(y_true, y_prob, threshold=0.5)
    assert metrics["pr_auc"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["tp"] == 3 and metrics["fp"] == 0 and metrics["fn"] == 0
