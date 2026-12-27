"""Grounded RAG question-answering service with inline source citations."""

from __future__ import annotations

import time
from typing import Any

from app.rag.loader import load_documents
from app.rag.store import DEFAULT_EMBEDDING_MODEL, RagIndex

MIN_RELEVANCE_SCORE = 0.25


class RagService:
    """Retrieves authoritative payment & fraud-prevention passages and synthesizes cited answers."""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chunk_strategy: str = "heading_aware",
        rag_index: RagIndex | None = None,
    ) -> None:
        self.rag_index = rag_index or RagIndex(
            embedding_model=embedding_model,
            chunk_strategy=chunk_strategy,  # type: ignore[arg-type]
        )
        self._built = self.rag_index.index is not None

    def ensure_ready(self) -> None:
        if not self._built or self.rag_index.index is None:
            self.rag_index.build()
            try:
                self.rag_index.save()
            except OSError:
                pass
            self._built = True

    def list_sources(self) -> dict[str, Any]:
        self.ensure_ready()
        docs = load_documents()
        chunk_counts: dict[str, int] = {}
        for ch in self.rag_index.chunks:
            chunk_counts[ch.doc_id] = chunk_counts.get(ch.doc_id, 0) + 1

        return {
            "embedding_model": self.rag_index.embedding_model_name,
            "chunk_strategy": self.rag_index.chunk_strategy,
            "total_documents": len(docs),
            "total_chunks": len(self.rag_index.chunks),
            "sources": [
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "publisher": d.publisher,
                    "url": d.url,
                    "topic": d.topic,
                    "chunks": chunk_counts.get(d.doc_id, 0),
                }
                for d in docs
            ],
        }

    def ask(self, question: str, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        self.ensure_ready()
        hits = self.rag_index.search(cleaned, top_k=top_k)

        citations = [
            {
                "index": i + 1,
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "title": h["title"],
                "section": h["section"],
                "publisher": h["publisher"],
                "source_url": h["source_url"],
                "score": h["score"],
                "excerpt": h["text"][:280],
            }
            for i, h in enumerate(hits)
        ]

        top_score = hits[0]["score"] if hits else 0.0
        if not hits or top_score < MIN_RELEVANCE_SCORE:
            answer = (
                "No indexed payment-security or fraud-prevention guide matched your query above the "
                f"minimum cosine similarity threshold ({MIN_RELEVANCE_SCORE:.2f}; top match was "
                f"{top_score:.2f}). Please rephrase around MFA, PCI DSS, PSD2 SCA, RBI controls, "
                "FFIEC ATO, FATF red flags, Nacha ACH rules, or EMV 3DS."
            )
            grounded = False
        else:
            # Grounded extractive synthesis strictly citing retrieved chunks [1]..[N].
            lead = hits[: min(3, len(hits))]
            clauses = []
            for idx, h in enumerate(lead, start=1):
                body = h["text"].split(": ", 1)[-1] if ": " in h["text"] else h["text"]
                first_two = ". ".join(s.strip() for s in body.split(". ")[:2] if s.strip())
                if not first_two.endswith("."):
                    first_two += "."
                clauses.append(f"[{idx}] ({h['publisher']} - {h['section']}): {first_two}")
            answer = "Based on the indexed public guidance:\n" + "\n".join(clauses)
            grounded = True

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "question": cleaned,
            "answer": answer,
            "grounded": grounded,
            "top_similarity": round(top_score, 4),
            "embedding_model": self.rag_index.embedding_model_name,
            "chunk_strategy": self.rag_index.chunk_strategy,
            "citations": citations,
            "latency_ms": latency_ms,
        }
