"""
investigate.py — FastAPI routes exposing the Phase 2 Fraud Investigation Agent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.agent.db import DEFAULT_DB_PATH
from app.agent.investigator import FraudInvestigationAgent, PromptInjectionDetected
from app.agent.tools import ToolError, TransactionNotFoundError, query_transactions

router = APIRouter()


class InvestigateRequest(BaseModel):
    transaction_id: str = Field(..., min_length=2, max_length=64, description="Transaction ID in SQLite store")
    question: str | None = Field(None, max_length=500, description="Optional investigator prompt")


def get_agent_db_path() -> Path:
    return Path(os.getenv("AGENT_DB_PATH", str(DEFAULT_DB_PATH)))


@router.post(
    "/investigate",
    summary="Investigate a transaction with grounded SQL + XGBoost + SHAP agent",
    tags=["Agent"],
)
async def investigate_transaction(payload: InvestigateRequest) -> dict[str, Any]:
    agent = FraudInvestigationAgent(db_path=get_agent_db_path())
    try:
        report = agent.investigate(
            transaction_id=payload.transaction_id,
            question=payload.question,
        )
        return {"success": True, **report}
    except PromptInjectionDetected as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "PROMPT_INJECTION_BLOCKED", "message": str(exc)},
        ) from exc
    except TransactionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "TRANSACTION_NOT_FOUND", "message": str(exc)},
        ) from exc
    except ToolError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "AGENT_TOOL_ERROR", "message": str(exc)},
        ) from exc


@router.get(
    "/investigate/transactions",
    summary="Query stored transactions via read-only parameterized SQL",
    tags=["Agent"],
)
async def list_agent_transactions(
    account_id: str | None = None,
    txn_type: str | None = None,
    min_amount: float | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    try:
        res = query_transactions(
            get_agent_db_path(),
            account_id=account_id,
            txn_type=txn_type,
            min_amount=min_amount,
            limit=limit,
        )
        return {"success": True, **res}
    except ToolError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "QUERY_ERROR", "message": str(exc)},
        ) from exc
