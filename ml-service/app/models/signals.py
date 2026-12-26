"""
signals.py — Shared human-readable feature labels and deterministic rule triggers
used by /predict, /explain, and the Phase 2 investigation agent tools.
"""

from __future__ import annotations

FEATURE_LABELS: dict[str, str] = {
    "amount_log": "Amount (log)",
    "amount": "Amount",
    "hour_of_day": "Hour of Day",
    "day_of_week": "Day of Week",
    "is_weekend": "Weekend",
    "is_night": "Night-time",
    "balance_ratio": "Balance Ratio",
    "amount_zscore": "Amount Z-score",
    "velocity_1h": "Velocity (1 h)",
    "velocity_24h": "Velocity (24 h)",
    "amount_sum_1h": "Spend Sum (1 h)",
    "distinct_merchants_24h": "Distinct Merchants",
    "merchant_category_risk": "Merchant Risk",
    "country_mismatch": "Country Mismatch",
    "is_new_device": "New Device",
    "is_new_beneficiary": "New Beneficiary",
    "card_type_encoded": "Card Type",
    "channel_encoded": "Channel",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


def _g_float(payload: dict, key: str, default: float) -> float:
    v = payload.get(key)
    return float(v) if v is not None else default


def _g_int(payload: dict, key: str, default: int) -> int:
    v = payload.get(key)
    return int(v) if v is not None else default


def _g_bool(payload: dict, key: str, default: bool = False) -> bool:
    v = payload.get(key)
    return bool(v) if v is not None else default


def build_rule_triggers(payload: dict, fraud_prob: float) -> list[str]:
    triggers = []
    amount = _g_float(payload, "amount", 0.0)
    hour = _g_int(payload, "hour_of_day", 12)
    vel_1h = _g_int(payload, "velocity_1h", 1)
    vel_24h = _g_int(payload, "velocity_24h", 3)
    acct_bal = _g_float(payload, "account_balance", 10_000.0)
    acct_mean = _g_float(payload, "account_mean_txn", amount)
    acct_std = _g_float(payload, "account_std_txn", max(amount * 0.5, 1.0))
    bal_ratio = amount / (acct_bal + 1)
    z_score = (amount - acct_mean) / (acct_std + 1)
    merchants = _g_int(payload, "distinct_merchants_24h", 1)
    merch_cat = str(payload.get("merchant_category") or "").lower()

    if hour >= 23 or hour <= 4:
        triggers.append("night_transaction")
    if _g_bool(payload, "country_mismatch"):
        triggers.append("country_mismatch")
    if _g_bool(payload, "is_new_device"):
        triggers.append("new_device")
    if _g_bool(payload, "is_new_beneficiary"):
        triggers.append("new_beneficiary")
    if vel_1h >= 3:
        triggers.append(f"high_velocity_1h:{vel_1h}")
    if vel_24h >= 12:
        triggers.append(f"high_velocity_24h:{vel_24h}")
    if merchants >= 6:
        triggers.append(f"many_merchants_24h:{merchants}")
    if bal_ratio >= 0.5:
        triggers.append(f"high_balance_ratio:{bal_ratio:.2f}")
    if z_score >= 3.0:
        triggers.append(f"amount_outlier_zscore:{z_score:.1f}")
    if any(k in merch_cat for k in ("crypto", "gambling", "wire", "forex", "gaming")):
        triggers.append(f"high_risk_merchant:{merch_cat}")
    ct = str(payload.get("card_type") or "").lower()
    if ct in ("prepaid", "virtual"):
        triggers.append(f"card_type:{ct}")
    if fraud_prob >= 0.90:
        triggers.append("model_high_confidence_fraud")
    return triggers
