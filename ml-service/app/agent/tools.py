"""
tools.py — Read-only, parameterized SQL + XGBoost + SHAP tools for the
BankShield Fraud Investigation Agent.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from app.agent.db import open_readonly_connection
from app.models.fraud_detector import FraudDetector, fraud_detector as default_detector
from app.models.signals import build_rule_triggers, feature_label
from app.schemas.prediction import score_to_risk_level

ALLOWED_TXN_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{2,64}$")


class ToolError(Exception):
    """Raised when an investigation tool encounters an execution or validation error."""


class TransactionNotFoundError(ToolError):
    """Raised when a requested transaction_id does not exist in SQLite."""


def _validate_identifier(value: str, field_name: str) -> str:
    cleaned = (value or "").strip()
    if not SAFE_ID_RE.match(cleaned):
        raise ToolError(
            f"Invalid {field_name}: expected 2-64 alphanumeric, dash, or underscore characters."
        )
    return cleaned


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def _row_to_ml_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "amount": float(row["amount"]),
        "hour_of_day": int(row["hour_of_day"]),
        "day_of_week": int(row["day_of_week"]),
        "account_balance": float(row["old_balance_orig"]),
        "account_mean_txn": float(row["account_mean_txn"]),
        "account_std_txn": float(row["account_std_txn"]),
        "velocity_1h": int(row["velocity_1h"]),
        "velocity_24h": int(row["velocity_24h"]),
        "amount_sum_1h": float(row["amount_sum_1h"]),
        "distinct_merchants_24h": int(row["distinct_merchants_24h"]),
        "merchant_category": str(row["merchant_category"]),
        "country_mismatch": bool(row["country_mismatch"]),
        "is_new_device": bool(row["is_new_device"]),
        "is_new_beneficiary": bool(row["is_new_beneficiary"]),
        "card_type": str(row["card_type"]),
        "channel": str(row["channel"]),
    }


def query_transactions(
    db_path: Path | str,
    *,
    transaction_id: str | None = None,
    account_id: str | None = None,
    txn_type: str | None = None,
    min_amount: float | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """
    Read-only parameterized SQL query over transactions.
    Never interpolates strings into SQL; uses fixed predicates + ? bindings.
    """
    if limit < 1 or limit > 50:
        raise ToolError("limit must be between 1 and 50.")

    clauses = ["1 = 1"]
    params: list[Any] = []

    if transaction_id is not None:
        clauses.append("transaction_id = ?")
        params.append(_validate_identifier(transaction_id, "transaction_id"))
    if account_id is not None:
        clauses.append("account_id = ?")
        params.append(_validate_identifier(account_id, "account_id"))
    if txn_type is not None:
        t_upper = txn_type.strip().upper()
        if t_upper not in ALLOWED_TXN_TYPES:
            raise ToolError(f"Unsupported txn_type '{txn_type}'. Allowed: {sorted(ALLOWED_TXN_TYPES)}")
        clauses.append("txn_type = ?")
        params.append(t_upper)
    if min_amount is not None:
        if min_amount < 0:
            raise ToolError("min_amount must be non-negative.")
        clauses.append("amount >= ?")
        params.append(float(min_amount))

    sql = (
        "SELECT transaction_id, step, hour_of_day, day_of_week, txn_type, channel, "
        "amount, account_id, destination_id, old_balance_orig, old_balance_dest, "
        "account_mean_txn, account_std_txn, velocity_1h, velocity_24h, amount_sum_1h, "
        "distinct_merchants_24h, merchant_category, country_mismatch, is_new_device, "
        "is_new_beneficiary, card_type, memo "
        f"FROM transactions WHERE {' AND '.join(clauses)} "
        "ORDER BY step DESC, transaction_id ASC LIMIT ?"
    )
    params.append(int(limit))

    try:
        conn = open_readonly_connection(db_path)
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from exc

    try:
        cur = conn.execute(sql, params)
        rows = [_row_to_dict(r) for r in cur.fetchall()]
    except sqlite3.Error as exc:
        raise ToolError(f"SQLite read error: {exc}") from exc
    finally:
        conn.close()

    if transaction_id is not None and not rows:
        raise TransactionNotFoundError(f"Transaction '{transaction_id}' was not found.")

    return {
        "row_count": len(rows),
        "transactions": rows,
    }


def get_fraud_score(
    db_path: Path | str,
    transaction_id: str,
    detector: FraudDetector | None = None,
) -> dict[str, Any]:
    """Fetch transaction from SQLite and score it with the XGBoost FraudDetector."""
    det = detector or default_detector
    res = query_transactions(db_path, transaction_id=transaction_id, limit=1)
    txn = res["transactions"][0]
    payload = _row_to_ml_payload(txn)

    try:
        pred = det.predict_risk(payload)
    except Exception as exc:
        raise ToolError(f"XGBoost scoring error: {exc}") from exc

    prob = float(pred["risk_score"])
    score_100 = round(prob * 100, 1)
    risk_level = score_to_risk_level(score_100)
    rules = build_rule_triggers(payload, prob)

    return {
        "transaction_id": txn["transaction_id"],
        "fraud_probability": round(prob, 4),
        "risk_score_100": score_100,
        "risk_level": risk_level,
        "decision": str(pred["decision"]),
        "is_fraud": bool(pred["is_fraud"]),
        "model_version": str(pred["model_version"]),
        "rules_triggered": rules,
    }


def explain_score(
    db_path: Path | str,
    transaction_id: str,
    detector: FraudDetector | None = None,
) -> dict[str, Any]:
    """Compute top-5 SHAP TreeExplainer feature attributions for a stored transaction."""
    det = detector or default_detector
    res = query_transactions(db_path, transaction_id=transaction_id, limit=1)
    txn = res["transactions"][0]
    payload = _row_to_ml_payload(txn)

    try:
        pred = det.predict_risk(payload)
    except Exception as exc:
        raise ToolError(f"SHAP explanation error: {exc}") from exc

    raw_shap = pred.get("shap_values") or []
    enriched = [
        {
            "feature": item["feature"],
            "label": feature_label(item["feature"]),
            "value": float(item["value"]),
            "shap": float(item["shap"]),
            "direction": "increases_risk" if float(item["shap"]) >= 0 else "decreases_risk",
        }
        for item in raw_shap[:5]
    ]

    baseline = None
    if getattr(det, "_explainer", None) is not None:
        try:
            ev = det._explainer.expected_value
            baseline = round(float(ev[1]) if hasattr(ev, "__len__") else float(ev), 4)
        except Exception:
            baseline = None

    return {
        "transaction_id": txn["transaction_id"],
        "model_loaded": det.model is not None,
        "baseline": baseline,
        "top_shap_reasons": enriched,
    }
