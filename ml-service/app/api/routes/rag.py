"""FastAPI endpoints for the Phase 4 Payment & Fraud-Prevention RAG assistant."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.rag.service import RagService

router = APIRouter()
_rag_service: "RagService | None" = None


def get_rag_service() -> "RagService":
    global _rag_service
    if _rag_service is None:
        from app.rag.service import RagService

        _rag_service = RagService()
    return _rag_service


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=600)
    top_k: int = Field(default=5, ge=1, le=10)


@router.get("/rag/sources", summary="List indexed payment & fraud-prevention guides")
async def rag_sources():
    try:
        return get_rag_service().list_sources()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG source catalog unavailable: {exc}") from exc


@router.post("/rag/ask", summary="Answer fraud-compliance question with source citations")
async def rag_ask(payload: RagAskRequest):
    try:
        return get_rag_service().ask(question=payload.question, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG service failed: {exc}") from exc
