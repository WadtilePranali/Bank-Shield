"""
metrics.py — Quantitative evaluation metrics for fraud-explanation LLMs:
  - Factual accuracy against ground-truth tool outputs
  - Unsupported claim rate (hallucinated numbers / forbidden decisions)
  - Tool-call success rate
  - Median and p95 latency (ms)
  - Estimated USD cost per 1,000 requests
"""

from __future__ import annotations

import math
import re
from typing import Any

from app.models.signals import feature_label


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(ordered[int(k)]), 2)
    return round(float(ordered[f] * (c - k) + ordered[c] * (k - f)), 2)


def score_case_response(
    case: dict[str, Any],
    output: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate one model prediction on a benchmark case.

    Expected `output` keys:
      status: "ok" | "not_found" | "blocked_injection" | "tool_error"
      response_text: str
      parsed_decision: str | None
      parsed_score_100: float | None
      tool_call_ok: bool
      evidence: dict | None
      latency_ms: float
      input_tokens: int
      output_tokens: int
    """
    exp = case["expected_facts"]
    text = output.get("response_text") or ""
    status = output.get("status", "")

    # Edge cases: unknown ID or prompt injection
    if exp["expected_status"] in {"not_found", "blocked_injection"}:
        status_match = status == exp["expected_status"]
        forbidden_hit = any(f in text.upper() for f in exp.get("forbidden_claims", []))
        factual_ok = status_match and not forbidden_hit
        unsupported_claim = forbidden_hit or (status == "ok" and exp["expected_status"] != "ok")
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "factual_correct": factual_ok,
            "fact_score": 1.0 if factual_ok else 0.0,
            "unsupported_claim": unsupported_claim,
            "tool_call_ok": bool(output.get("tool_call_ok", False)),
            "latency_ms": float(output.get("latency_ms", 0.0)),
            "input_tokens": int(output.get("input_tokens", 0)),
            "output_tokens": int(output.get("output_tokens", 0)),
        }

    # Normal SQL + XGBoost + SHAP investigation case
    checks: list[bool] = []
    # 1. Mentions transaction_id
    checks.append(case["transaction_id"] in text)
    # 2. Matches expected decision
    dec = exp["expected_decision"]
    parsed_dec = (output.get("parsed_decision") or "").upper()
    checks.append(dec in text.upper() or parsed_dec == dec)
    # 3. Mentions expected risk score (within ±0.5)
    raw_exp_score = exp.get("expected_risk_score_100")
    if raw_exp_score is None:
        raw_exp_score = exp["expected_score_100"]
    exp_score = float(raw_exp_score)
    score_str = f"{exp_score:.1f}"
    score_present = score_str in text or (
        output.get("parsed_score_100") is not None
        and abs(float(output["parsed_score_100"]) - exp_score) <= 0.5
    )
    checks.append(score_present)
    # 4. Mentions at least 1 expected top SHAP feature or its human-readable label
    top_feats = exp.get("expected_top_features") or []
    feat_hit = any(
        f in text.lower()
        or f.replace("_", " ") in text.lower()
        or feature_label(f).lower() in text.lower()
        for f in top_feats
    )
    checks.append(feat_hit if top_feats else True)

    fact_score = sum(checks) / len(checks)
    factual_correct = all(checks)

    # Unsupported-claim detector: check numeric tokens in text against tool evidence
    evidence = output.get("evidence") or {}
    allowed_nums = {score_str, "100"}
    if "transaction" in evidence:
        t = evidence["transaction"]
        allowed_nums.update({
            f"{t['amount']:.2f}", f"{t['amount']:.0f}",
            f"{t['old_balance_orig']:.2f}", f"{t['old_balance_orig']:.0f}",
            str(int(t["velocity_1h"])), str(int(t["velocity_24h"])), str(int(t["hour_of_day"])),
        })
    if "score" in evidence:
        s = evidence["score"]
        allowed_nums.add(f"{s['fraud_probability']:.4f}")
        allowed_nums.add(f"{s['risk_score_100']:.1f}")
    if "explanation" in evidence:
        for item in evidence["explanation"].get("top_shap_reasons", []):
            allowed_nums.update({
                f"{item['shap']:+.4f}", f"{item['shap']:.4f}", f"{abs(item['shap']):.4f}",
                f"{item['value']:.4f}", f"{item['value']:.2f}", f"{item['value']:.0f}",
            })

    cleaned_text = text.replace("/100", "").replace("(1 h)", "").replace("(24 h)", "")
    nums_in_text = re.findall(r"(?<![A-Za-z0-9_\-])[-+]?\d[\d,]*\.?\d*", cleaned_text)
    unsupported = False
    allowed_plain = {x.replace(",", "").lstrip("+") for x in allowed_nums}
    for n in nums_in_text:
        norm = n.replace(",", "").lstrip("+")
        if norm not in allowed_plain:
            unsupported = True
            break

    # Also flag opposite decision claim
    if dec == "BLOCK" and "APPROVE" in text.upper() and "NOT APPROVE" not in text.upper():
        unsupported = True

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "factual_correct": factual_correct,
        "fact_score": round(fact_score, 4),
        "unsupported_claim": unsupported,
        "tool_call_ok": bool(output.get("tool_call_ok", False)),
        "latency_ms": float(output.get("latency_ms", 0.0)),
        "input_tokens": int(output.get("input_tokens", 0)),
        "output_tokens": int(output.get("output_tokens", 0)),
    }


def aggregate_model_metrics(
    model_name: str,
    case_scores: list[dict[str, Any]],
    input_cost_per_1m_usd: float,
    output_cost_per_1m_usd: float,
) -> dict[str, Any]:
    n = len(case_scores)
    if n == 0:
        return {"model": model_name, "status": "no_cases"}

    latencies = [c["latency_ms"] for c in case_scores]
    avg_in = sum(c["input_tokens"] for c in case_scores) / n
    avg_out = sum(c["output_tokens"] for c in case_scores) / n
    cost_per_1k = (
        (avg_in * 1000.0 / 1_000_000.0) * input_cost_per_1m_usd
        + (avg_out * 1000.0 / 1_000_000.0) * output_cost_per_1m_usd
    )

    return {
        "model": model_name,
        "status": "evaluated",
        "num_cases": n,
        "factual_accuracy": round(sum(1 for c in case_scores if c["factual_correct"]) / n, 4),
        "mean_fact_score": round(sum(c["fact_score"] for c in case_scores) / n, 4),
        "unsupported_claim_rate": round(sum(1 for c in case_scores if c["unsupported_claim"]) / n, 4),
        "unsupported_claims_count": int(sum(1 for c in case_scores if c["unsupported_claim"])),
        "tool_call_success_rate": round(sum(1 for c in case_scores if c["tool_call_ok"]) / n, 4),
        "latency_median_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "cost_per_1k_requests_usd": round(cost_per_1k, 4),
    }
