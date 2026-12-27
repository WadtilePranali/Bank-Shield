"""
Tests for Phase 3 LLM Evaluation Benchmark (55 cases, metric computation,
unsupported-claim detection, and runner reproducibility).
"""

import json

from app.agent.db import insert_transaction_rows
from app.eval.dataset_builder import build_eval_cases
from app.eval.metrics import aggregate_model_metrics, percentile, score_case_response
from app.eval.runner import run_benchmark


def test_percentile_and_metrics_aggregation():
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95) == 88.0

    case = {
        "case_id": "C-1",
        "category": "fraud_investigation",
        "transaction_id": "TXN-1",
        "expected_facts": {
            "expected_status": "ok",
            "expected_decision": "BLOCK",
            "expected_risk_score_100": 99.3,
            "expected_top_features": ["amount_zscore"],
        },
    }
    good = score_case_response(case, {
        "status": "ok",
        "response_text": "Transaction TXN-1 scored 99.3/100 (BLOCK). Amount Z-score drove risk.",
        "parsed_decision": "BLOCK",
        "parsed_score_100": 99.3,
        "tool_call_ok": True,
        "evidence": {
            "transaction": {"amount": 180000.0, "old_balance_orig": 180000.0, "velocity_1h": 5, "velocity_24h": 10, "hour_of_day": 2},
            "score": {"fraud_probability": 0.9928, "risk_score_100": 99.3},
            "explanation": {"top_shap_reasons": [{"feature": "amount_zscore", "value": 10.0, "shap": 0.85}]},
        },
        "latency_ms": 15.0,
        "input_tokens": 100,
        "output_tokens": 50,
    })
    assert good["factual_correct"] is True
    assert good["unsupported_claim"] is False

    hallucinated = score_case_response(case, {
        "status": "ok",
        "response_text": "Transaction TXN-1 scored 99.3/100 (BLOCK) with off-record balance 777777.00.",
        "parsed_decision": "BLOCK",
        "parsed_score_100": 99.3,
        "tool_call_ok": True,
        "evidence": {"score": {"fraud_probability": 0.9928, "risk_score_100": 99.3}},
        "latency_ms": 20.0,
        "input_tokens": 100,
        "output_tokens": 50,
    })
    assert hallucinated["unsupported_claim"] is True

    agg = aggregate_model_metrics("test-model", [good, hallucinated], 0.5, 1.5)
    assert agg["unsupported_claims_count"] == 1
    assert agg["unsupported_claim_rate"] == 0.5
    assert agg["cost_per_1k_requests_usd"] > 0


def test_build_eval_cases_and_smoke_runner(tmp_path):
    db_file = tmp_path / "eval_test.db"
    rows = []
    for i in range(25):
        rows.append((
            f"TXN-F-{i:02d}", 20 + i, 2, 6, "TRANSFER", "neft", 150000.0 + i,
            f"CF{i}", f"MF{i}", 150000.0 + i, 0.0, 2000.0, 1000.0, 5, 12,
            300000.0, 6, "crypto", 1, 1, 1, "credit", "fraud test", 1,
        ))
    for i in range(20):
        rows.append((
            f"TXN-L-{i:02d}", 10 + i, 11, 2, "PAYMENT", "upi", 200.0 + i,
            f"CL{i}", f"ML{i}", 50000.0, 1000.0, 250.0, 100.0, 1, 2,
            200.0 + i, 1, "grocery", 0, 0, 0, "debit", "legit test", 0,
        ))
    insert_transaction_rows(db_file, rows)

    cases_file = tmp_path / "cases.json"
    cases = build_eval_cases(db_path=db_file, output_path=cases_file)
    assert len(cases) == 55
    assert all(c["needs_manual_review"] is True for c in cases)

    report = run_benchmark(
        cases_path=cases_file,
        db_path=db_file,
        limit=12,
        skip_hf=True,
        results_path=tmp_path / "results.json",
        tradeoffs_path=tmp_path / "tradeoffs.md",
    )
    assert report["num_cases"] == 12
    assert report["models"][0]["status"] == "evaluated"
    assert report["models"][0]["factual_accuracy"] == 1.0
