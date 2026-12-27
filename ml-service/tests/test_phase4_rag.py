"""Phase 4 tests for the public payment & fraud-prevention RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.rag.eval_rag import DEFAULT_EVAL_PAIRS_PATH
from app.rag.loader import chunk_documents, load_source_manifest


def test_source_manifest_and_chunking_strategies_preserve_provenance():
    manifest = load_source_manifest()
    assert len(manifest) == 8
    assert all(entry["url"].startswith("https://") for entry in manifest)

    heading_chunks = chunk_documents("heading_aware")
    fixed_chunks = chunk_documents("fixed_80_overlap_20")
    assert len(heading_chunks) == 24
    assert len(fixed_chunks) > len(heading_chunks)
    assert all(ch.doc_id and ch.source_url and ch.publisher for ch in heading_chunks)


def test_eval_pairs_meet_minimum_count_and_schema():
    pairs = json.loads(DEFAULT_EVAL_PAIRS_PATH.read_text(encoding="utf-8"))
    assert len(pairs) >= 30
    doc_ids = {m["doc_id"] for m in load_source_manifest()}
    for pair in pairs:
        assert pair["expected_doc_id"] in doc_ids
        assert len(pair["expected_keywords"]) >= 1
        assert len(pair["query"]) > 15


def test_rag_sources_and_ask_endpoints_return_citations():
    with TestClient(app) as client:
        src_resp = client.get("/rag/sources")
        assert src_resp.status_code == 200
        src_data = src_resp.json()
        assert src_data["total_documents"] == 8
        assert src_data["total_chunks"] == 24

        ask_resp = client.post(
            "/rag/ask",
            json={
                "question": "What does PSD2 Dynamic Linking require for electronic payments?",
                "top_k": 3,
            },
        )
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["grounded"] is True
        assert "[1]" in body["answer"]
        assert len(body["citations"]) == 3
        assert body["citations"][0]["doc_id"] == "psd2_sca_rts"
        assert body["citations"][0]["source_url"].startswith("https://")

        off_topic = client.post(
            "/rag/ask",
            json={
                "question": "Best recipe for chocolate chip cookies and sourdough bread",
                "top_k": 3,
            },
        )
        assert off_topic.status_code == 200
        assert off_topic.json()["grounded"] is False


def test_rag_evaluation_artifact_exists_if_generated():
    results_path = Path(__file__).resolve().parents[1] / "app" / "rag" / "rag_eval_results.json"
    if results_path.exists():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        assert data["num_eval_pairs"] >= 30
        assert len(data["setups"]) >= 2
        for setup in data["setups"]:
            assert 0.0 <= setup["recall_at_1"] <= setup["recall_at_5"] <= 1.0
            assert 0.0 <= setup["mrr"] <= 1.0
