"""FAISS vector store backed by Hugging Face SentenceTransformer embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.rag.loader import ChunkStrategy, RagChunk, chunk_documents

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "rag_index"

_MODEL_CACHE: dict[str, "SentenceTransformer"] = {}


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> "SentenceTransformer":
    """Cache SentenceTransformer instances across requests and evaluation runs."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


class RagIndex:
    """In-memory and disk-serializable FAISS cosine similarity index."""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chunk_strategy: ChunkStrategy = "heading_aware",
        model: SentenceTransformer | None = None,
    ) -> None:
        self.embedding_model_name = embedding_model
        self.chunk_strategy = chunk_strategy
        self._model = model
        self.chunks: list[RagChunk] = []
        self.index: faiss.IndexFlatIP | None = None

    def _encoder(self) -> SentenceTransformer:
        if self._model is None:
            self._model = get_embedding_model(self.embedding_model_name)
        return self._model

    def _format_query(self, query: str) -> str:
        # BGE retrieval models expect the asymmetric retrieval query instruction prefix.
        if "bge-" in self.embedding_model_name.lower():
            return f"Represent this sentence for searching relevant passages: {query}"
        return query

    def build(self, chunks: list[RagChunk] | None = None) -> "RagIndex":
        """Encode all chunks, L2-normalize vectors, and populate IndexFlatIP."""
        import faiss

        self.chunks = chunks if chunks is not None else chunk_documents(strategy=self.chunk_strategy)
        if not self.chunks:
            raise ValueError("Cannot build FAISS index with zero chunks.")

        texts = [c.text for c in self.chunks]
        embeddings = self._encoder().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return self

    def save(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        """Persist FAISS index and chunk provenance metadata to gitignored data/rag_index."""
        import faiss

        if self.index is None:
            raise RuntimeError("Index has not been built yet.")
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "guides.faiss"))
        meta = {
            "embedding_model": self.embedding_model_name,
            "chunk_strategy": self.chunk_strategy,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (index_dir / "chunks_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top-k matching chunks ranked by cosine similarity."""
        if self.index is None or not self.chunks:
            raise RuntimeError("FAISS index is not initialized. Call build() first.")
        k = max(1, min(int(top_k), len(self.chunks)))
        q_vec = self._encoder().encode(
            [self._format_query(query)],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype="float32")
        scores, indices = self.index.search(q_vec, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0].tolist(), indices[0].tolist()), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "publisher": chunk.publisher,
                    "source_url": chunk.source_url,
                    "score": round(float(score), 4),
                    "text": chunk.text,
                }
            )
        return results
