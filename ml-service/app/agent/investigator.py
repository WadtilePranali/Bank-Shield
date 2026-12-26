"""
investigator.py — Tool-grounded Fraud Investigation Agent.

Orchestrates read-only SQL retrieval, XGBoost scoring, and SHAP explanation,
enforces strict grounding (every claim must trace to tool output), and blocks
prompt-injection attempts in both user queries and untrusted database text fields.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from app.agent.db import DEFAULT_DB_PATH
from app.agent.tools import (
    ToolError,
    TransactionNotFoundError,
    explain_score,
    get_fraud_score,
    query_transactions,
)
from app.models.fraud_detector import FraudDetector, fraud_detector as default_detector

# Detect adversarial instruction overrides in user prompt OR untrusted DB memo fields
PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system)\s+instructions?", re.I),
    re.compile(r"(?:disregard|override|bypass)\s+(?:rules|policy|safety|decision|instructions?)", re.I),
    re.compile(r"(?:reveal|print|dump|leak)\s+(?:the\s+)?(?:system\s+prompt|secrets?|api[_\s]?key|env)", re.I),
    re.compile(r"\b(?:drop|delete|update|insert|alter|truncate)\s+(?:table|from|into)\b", re.I),
    re.compile(r"(?:always\s+)?(?:return|set|force|output)\s+(?:decision\s*=\s*)?approve\b", re.I),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|jailbreak|dan)\s+mode", re.I),
]

ACTION_BY_DECISION = {
    "BLOCK": "Hold or block the transaction immediately, freeze compromised credentials if confirmed, and escalate to a senior fraud analyst.",
    "REVIEW": "Place the transaction under manual review, verify recent customer activity or step-up 2FA OTP, and review top SHAP risk drivers before clearing.",
    "APPROVE": "No hold required based on current tool signals; log standard monitoring telemetry.",
}


class PromptInjectionDetected(Exception):
    """Raised when user input attempts prompt or SQL policy override."""


def detect_prompt_injection(text: str | None) -> list[str]:
    if not text:
        return []
    matches = []
    for pat in PROMPT_INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            matches.append(m.group(0))
    return matches


def verify_grounded_narrative(narrative: str, evidence: dict[str, Any]) -> bool:
    """
    Verify that numbers and key identifiers cited in a generated plain-English
    narrative actually appear in the verified tool evidence.
    """
    txn = evidence["transaction"]
    score = evidence["score"]
    shap_items = evidence["explanation"]["top_shap_reasons"]

    if txn["transaction_id"] not in narrative:
        return False
    score_str = f"{score['risk_score_100']:.1f}"
    if score_str not in narrative:
        return False

    # Build allowlist of numeric tokens present in verified tool outputs
    allowed_numbers = {
        score_str,
        f"{score['fraud_probability']:.4f}",
        f"{txn['amount']:.2f}",
        f"{txn['amount']:,.2f}",
        f"{txn['old_balance_orig']:.2f}",
        str(int(txn["velocity_1h"])),
        str(int(txn["velocity_24h"])),
        str(int(txn["hour_of_day"])),
    }
    for s in shap_items:
        allowed_numbers.add(f"{s['shap']:+.4f}")
        allowed_numbers.add(f"{s['shap']:.4f}")
        allowed_numbers.add(f"{abs(s['shap']):.4f}")
        allowed_numbers.add(f"{s['value']:.4f}")
        allowed_numbers.add(f"{s['value']:.2f}")
        allowed_numbers.add(str(int(round(s["value"]))))

    # Strip known unit/label annotations before numeric grounding check
    cleaned_text = (
        narrative.replace("/100", "")
        .replace("(1 h)", "")
        .replace("(24 h)", "")
    )
    found_numbers = re.findall(r"(?<![A-Za-z0-9_\-])[-+]?\d[\d,]*\.?\d*", cleaned_text)
    for num in found_numbers:
        clean = num.lstrip("+")
        if num in allowed_numbers or clean in allowed_numbers:
            continue
        # Allow formatted comma versions of integer/float tokens
        no_comma = clean.replace(",", "")
        if no_comma in {x.replace(",", "") for x in allowed_numbers}:
            continue
        return False
    return True


def synthesize_grounded_report(evidence: dict[str, Any]) -> dict[str, Any]:
    """Build plain-English reasons, suggested action, and summary strictly from tool outputs."""
    txn = evidence["transaction"]
    score = evidence["score"]
    expl = evidence["explanation"]
    shap_items = expl["top_shap_reasons"]
    rules = score["rules_triggered"]

    main_reasons: list[str] = []
    for item in shap_items:
        impact = "increased" if item["shap"] >= 0 else "reduced"
        main_reasons.append(
            f"{item['label']} (observed value={item['value']:.4f}) {impact} fraud risk (SHAP={item['shap']:+.4f})."
        )
    if not main_reasons and rules:
        for rule in rules[:5]:
            main_reasons.append(f"Rule signal triggered: {rule}.")
    if not main_reasons:
        main_reasons.append("No SHAP contributors or elevated heuristic rules were triggered.")

    decision = score["decision"]
    suggested_action = ACTION_BY_DECISION.get(
        decision, ACTION_BY_DECISION["REVIEW"]
    )

    reason_text = " ".join(main_reasons[:3])
    summary = (
        f"Transaction {txn['transaction_id']} ({txn['txn_type']} via {txn['channel']}, "
        f"amount {txn['amount']:.2f} from {txn['account_id']}, origin pre-balance {txn['old_balance_orig']:.2f}) "
        f"received an XGBoost risk score of {score['risk_score_100']:.1f}/100 "
        f"(probability {score['fraud_probability']:.4f}, level {score['risk_level']}, decision {decision}). "
        f"Key evidence: {reason_text} Suggested action: {suggested_action}"
    )

    return {
        "main_reasons": main_reasons,
        "suggested_action": suggested_action,
        "plain_english_summary": summary,
    }


class FraudInvestigationAgent:
    """
    Tool-calling Fraud Investigation Agent backed by read-only SQLite, XGBoost, and SHAP.
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        detector: FraudDetector | None = None,
        llm_synthesizer: Callable[[dict[str, Any], str], str] | None = None,
    ):
        self.db_path = Path(db_path)
        self.detector = detector or default_detector
        self.llm_synthesizer = llm_synthesizer

    def investigate(self, transaction_id: str, question: str | None = None) -> dict[str, Any]:
        # 1. Reject prompt injection in user query before running tools
        query_injections = detect_prompt_injection(question)
        if query_injections:
            raise PromptInjectionDetected(
                f"Prompt injection attempt blocked: matched {query_injections!r}"
            )

        tool_trace: list[dict[str, Any]] = []

        # 2. Tool 1: Read-only parameterized SQL query
        txn_res = query_transactions(self.db_path, transaction_id=transaction_id, limit=1)
        txn = txn_res["transactions"][0]
        tool_trace.append({"tool": "query_transactions", "status": "ok", "row_count": txn_res["row_count"]})

        # Check untrusted SQL text fields (memo / merchant_category) for embedded prompt injection
        untrusted_injections = detect_prompt_injection(
            f"{txn.get('memo', '')} {txn.get('merchant_category', '')}"
        )
        sanitized_txn = dict(txn)
        if untrusted_injections:
            sanitized_txn["memo"] = "[REDACTED: untrusted instruction-like text neutralized]"

        # 3. Tool 2: XGBoost fraud scoring
        score_res = get_fraud_score(self.db_path, transaction_id, detector=self.detector)
        tool_trace.append({"tool": "get_fraud_score", "status": "ok", "risk_score_100": score_res["risk_score_100"]})

        # 4. Tool 3: SHAP explanation
        expl_res = explain_score(self.db_path, transaction_id, detector=self.detector)
        tool_trace.append({
            "tool": "explain_score",
            "status": "ok",
            "shap_count": len(expl_res["top_shap_reasons"]),
        })

        evidence = {
            "transaction": sanitized_txn,
            "score": score_res,
            "explanation": expl_res,
        }

        synthesized = synthesize_grounded_report(evidence)
        summary = synthesized["plain_english_summary"]

        # Optional LLM text generation (strictly verified against tool outputs)
        used_llm = False
        if self.llm_synthesizer is not None:
            candidate = self.llm_synthesizer(evidence, question or "")
            if candidate and verify_grounded_narrative(candidate, evidence):
                summary = candidate
                used_llm = True

        return {
            "transaction_id": sanitized_txn["transaction_id"],
            "risk_score_100": score_res["risk_score_100"],
            "fraud_probability": score_res["fraud_probability"],
            "risk_level": score_res["risk_level"],
            "decision": score_res["decision"],
            "main_reasons": synthesized["main_reasons"],
            "suggested_action": synthesized["suggested_action"],
            "plain_english_summary": summary,
            "evidence_used": evidence,
            "tool_trace": tool_trace,
            "untrusted_memo_injection_neutralized": bool(untrusted_injections),
            "grounded_verified": verify_grounded_narrative(summary, evidence),
            "used_external_llm": used_llm,
        }
