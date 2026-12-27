"""Evaluate Phase 4 RAG retrieval across chunking and embedding setups.

Usage:
    python -m app.rag.eval_rag
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.rag.loader import ChunkStrategy, chunk_documents
from app.rag.store import RagIndex

RAG_DIR = Path(__file__).resolve().parent
DEFAULT_EVAL_PAIRS_PATH = RAG_DIR / "eval_pairs.json"
DEFAULT_EVAL_RESULTS_PATH = RAG_DIR / "rag_eval_results.json"


def _is_relevant_hit(hit: dict[str, Any], pair: dict[str, Any]) -> bool:
    if hit["doc_id"] != pair["expected_doc_id"]:
        return False
    text_lower = hit["text"].lower()
    keywords = [kw.lower() for kw in pair.get("expected_keywords", [])]
    # A passage matches if it comes from the ground-truth guide and contains at least one
    # specific target concept/number from that target sub-section.
    return any(kw in text_lower for kw in keywords)


def evaluate_setup(
    embedding_model: str,
    chunk_strategy: ChunkStrategy,
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    chunks = chunk_documents(strategy=chunk_strategy)
    rag_index = RagIndex(embedding_model=embedding_model, chunk_strategy=chunk_strategy)
    t_build = time.perf_counter()
    rag_index.build(chunks)
    build_ms = round((time.perf_counter() - t_build) * 1000, 2)

    recall_1 = 0
    recall_5 = 0
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    for pair in pairs:
        t0 = time.perf_counter()
        hits = rag_index.search(pair["query"], top_k=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        first_relevant_rank: int | None = None
        for rank, hit in enumerate(hits, start=1):
            if _is_relevant_hit(hit, pair):
                first_relevant_rank = rank
                break

        if first_relevant_rank == 1:
            recall_1 += 1
        if first_relevant_rank is not None and first_relevant_rank <= 5:
            recall_5 += 1
        reciprocal_ranks.append(1.0 / first_relevant_rank if first_relevant_rank else 0.0)

    n = len(pairs)
    return {
        "setup_name": f"{embedding_model} | {chunk_strategy}",
        "embedding_model": embedding_model,
        "chunk_strategy": chunk_strategy,
        "num_pairs": n,
        "num_chunks": len(chunks),
        "index_build_ms": build_ms,
        "recall_at_1": round(recall_1 / n, 4),
        "recall_at_5": round(recall_5 / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "query_latency_median_ms": round(statistics.median(latencies_ms), 2),
    }


def run_rag_evaluation(
    pairs_path: Path = DEFAULT_EVAL_PAIRS_PATH,
    output_path: Path = DEFAULT_EVAL_RESULTS_PATH,
    include_bge: bool = True,
) -> dict[str, Any]:
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    setups: list[tuple[str, ChunkStrategy]] = [
        ("sentence-transformers/all-MiniLM-L6-v2", "fixed_80_overlap_20"),
        ("sentence-transformers/all-MiniLM-L6-v2", "heading_aware"),
    ]
    if include_bge:
        setups.append(("BAAI/bge-small-en-v1.5", "heading_aware"))

    results = [evaluate_setup(model, strategy, pairs) for model, strategy in setups]
    payload = {
        "num_eval_pairs": len(pairs),
        "setups": results,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    report = run_rag_evaluation(include_bge=True)
    print(json.dumps(report, indent=2))
