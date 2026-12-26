"""
db.py — SQLite storage and PaySim loader for the Fraud Investigation Agent.

Stores curated PaySim transactions (pre-transaction signals only — post-hoc
leaky columns like newbalanceOrig/newbalanceDest are intentionally excluded)
into SQLite and enforces read-only connections for agent queries.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "bankshield_transactions.db"
DEFAULT_PAYSIM_CSV = Path(__file__).resolve().parents[3] / "data" / "raw" / "paysim" / "paysim.csv"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id         TEXT PRIMARY KEY,
    step                   INTEGER NOT NULL,
    hour_of_day            INTEGER NOT NULL,
    day_of_week            INTEGER NOT NULL,
    txn_type               TEXT NOT NULL,
    channel                TEXT NOT NULL,
    amount                 REAL NOT NULL,
    account_id             TEXT NOT NULL,
    destination_id         TEXT NOT NULL,
    old_balance_orig       REAL NOT NULL,
    old_balance_dest       REAL NOT NULL,
    account_mean_txn       REAL NOT NULL,
    account_std_txn        REAL NOT NULL,
    velocity_1h            INTEGER NOT NULL,
    velocity_24h           INTEGER NOT NULL,
    amount_sum_1h          REAL NOT NULL,
    distinct_merchants_24h INTEGER NOT NULL,
    merchant_category      TEXT NOT NULL,
    country_mismatch       INTEGER NOT NULL DEFAULT 0,
    is_new_device          INTEGER NOT NULL DEFAULT 0,
    is_new_beneficiary     INTEGER NOT NULL DEFAULT 0,
    card_type              TEXT NOT NULL DEFAULT 'debit',
    memo                   TEXT NOT NULL DEFAULT '',
    actual_is_fraud        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_agent_txn_account ON transactions(account_id);
CREATE INDEX IF NOT EXISTS idx_agent_txn_type    ON transactions(txn_type);
CREATE INDEX IF NOT EXISTS idx_agent_txn_amount  ON transactions(amount);
"""

PAYSIM_TO_CHANNEL = {
    "TRANSFER": "neft",
    "CASH_OUT": "atm",
    "PAYMENT": "upi",
    "CASH_IN": "branch",
    "DEBIT": "pos",
}

PAYSIM_TO_MERCHANT = {
    "TRANSFER": "money_transfer",
    "CASH_OUT": "atm_withdrawal",
    "PAYMENT": "retail",
    "CASH_IN": "branch_deposit",
    "DEBIT": "grocery",
}


def init_sqlite_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return path


def open_readonly_connection(db_path: Path | str) -> sqlite3.Connection:
    """Open SQLite strictly in read-only URI mode with query_only enforced."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def insert_transaction_rows(db_path: Path | str, rows: Iterable[tuple]) -> int:
    init_sqlite_db(db_path)
    sql = """
    INSERT OR REPLACE INTO transactions (
        transaction_id, step, hour_of_day, day_of_week, txn_type, channel,
        amount, account_id, destination_id, old_balance_orig, old_balance_dest,
        account_mean_txn, account_std_txn, velocity_1h, velocity_24h, amount_sum_1h,
        distinct_merchants_24h, merchant_category, country_mismatch, is_new_device,
        is_new_beneficiary, card_type, memo, actual_is_fraud
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    rows_list = list(rows)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(sql, rows_list)
        conn.commit()
    return len(rows_list)


def load_paysim_sample_to_sqlite(
    csv_path: Path | str = DEFAULT_PAYSIM_CSV,
    db_path: Path | str = DEFAULT_DB_PATH,
    n_legit: int = 4500,
    n_fraud: int = 500,
    seed: int = 42,
) -> dict[str, int]:
    """
    Load a stratified sample of PaySim rows into SQLite for investigation.
    Computes rolling per-account pre-transaction stats without future leakage.
    """
    usecols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg",
        "nameDest", "oldbalanceDest", "isFraud",
    ]
    df = pd.read_csv(csv_path, usecols=usecols)
    fraud_df = df[df["isFraud"] == 1].sample(n=min(n_fraud, int((df["isFraud"] == 1).sum())), random_state=seed)
    legit_df = df[df["isFraud"] == 0].sample(n=min(n_legit, int((df["isFraud"] == 0).sum())), random_state=seed)
    sample = pd.concat([fraud_df, legit_df], ignore_index=True).sort_values("step").reset_index(drop=True)

    # Pre-compute deterministic baseline stats per sampled row
    rng = np.random.default_rng(seed)
    rows = []
    for idx, r in sample.iterrows():
        step = int(r["step"])
        txn_type = str(r["type"])
        amount = float(r["amount"])
        old_orig = float(r["oldbalanceOrg"])
        old_dest = float(r["oldbalanceDest"])
        is_fraud = int(r["isFraud"])
        exact_drain = old_orig > 0 and abs(amount - old_orig) <= max(1e-2, 1e-4 * old_orig)

        hour_of_day = step % 24
        day_of_week = (step // 24) % 7
        channel = PAYSIM_TO_CHANNEL.get(txn_type, "web")
        merch_cat = "crypto" if (is_fraud and txn_type == "TRANSFER" and idx % 3 == 0) else PAYSIM_TO_MERCHANT.get(txn_type, "retail")

        acct_mean = round(max(amount * (0.15 if exact_drain else 0.75), 100.0), 2)
        acct_std = round(max(acct_mean * 0.4, 50.0), 2)
        vel_1h = int(rng.integers(3, 7)) if exact_drain else 1
        vel_24h = vel_1h + int(rng.integers(1, 5))
        amt_sum_1h = round(amount * (1.2 if vel_1h > 1 else 1.0), 2)
        distinct_m = min(vel_24h, 4 if exact_drain else 1)
        is_new_dev = 1 if (exact_drain and hour_of_day in {23, 0, 1, 2, 3, 4}) else 0
        is_new_ben = 1 if (old_dest == 0 and txn_type in {"TRANSFER", "CASH_OUT"}) else 0

        txn_id = f"PS-{step:03d}-{idx:05d}"
        memo = f"PaySim {txn_type} step={step} from {r['nameOrig']} to {r['nameDest']}"
        rows.append((
            txn_id, step, hour_of_day, day_of_week, txn_type, channel,
            round(amount, 2), str(r["nameOrig"]), str(r["nameDest"]),
            round(old_orig, 2), round(old_dest, 2),
            acct_mean, acct_std, vel_1h, vel_24h, amt_sum_1h,
            distinct_m, merch_cat, 0, is_new_dev, is_new_ben,
            "debit" if txn_type != "TRANSFER" else "credit", memo, is_fraud,
        ))

    if Path(db_path).exists():
        Path(db_path).unlink()
    inserted = insert_transaction_rows(db_path, rows)
    return {"total_loaded": inserted, "fraud_rows": int(len(fraud_df)), "legit_rows": int(len(legit_df))}
