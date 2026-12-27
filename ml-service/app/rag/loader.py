"""Document loader and chunking strategies for public payment/fraud guides."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

DOCS_DIR = Path(__file__).resolve().parent / "docs"
SOURCES_PATH = DOCS_DIR / "sources.json"

ChunkStrategy = Literal["heading_aware", "fixed_80_overlap_20"]


@dataclass
class SourceDocument:
    doc_id: str
    filename: str
    title: str
    publisher: str
    url: str
    topic: str
    content: str


@dataclass
class RagChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    publisher: str
    source_url: str
    text: str
    strategy: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def load_source_manifest(manifest_path: Path = SOURCES_PATH) -> list[dict[str, str]]:
    """Load the recorded provenance manifest for all indexed public guides."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Invalid or empty sources manifest at {manifest_path}")
    required = {"doc_id", "filename", "title", "publisher", "url", "topic"}
    for entry in data:
        missing = required - set(entry.keys())
        if missing:
            raise ValueError(f"Source entry missing required provenance keys {missing}: {entry}")
    return data


def load_documents(docs_dir: Path = DOCS_DIR) -> list[SourceDocument]:
    """Read all registered guides from disk alongside source metadata."""
    manifest = load_source_manifest(docs_dir / "sources.json")
    documents: list[SourceDocument] = []
    for item in manifest:
        file_path = docs_dir / item["filename"]
        if not file_path.exists():
            raise FileNotFoundError(f"Referenced RAG guide missing: {file_path}")
        documents.append(
            SourceDocument(
                doc_id=item["doc_id"],
                filename=item["filename"],
                title=item["title"],
                publisher=item["publisher"],
                url=item["url"],
                topic=item["topic"],
                content=file_path.read_text(encoding="utf-8"),
            )
        )
    return documents


def _chunk_heading_aware(doc: SourceDocument) -> list[RagChunk]:
    """Split markdown by level-2 headings (## ) and preserve doc title + section header."""
    sections: list[tuple[str, str]] = []
    current_section = "Overview"
    buffer: list[str] = []

    for line in doc.content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            continue
        if stripped.startswith("## "):
            body = " ".join(buffer).strip()
            if body:
                sections.append((current_section, body))
            current_section = stripped.lstrip("# ").strip()
            buffer = []
        elif stripped:
            buffer.append(stripped)

    tail = " ".join(buffer).strip()
    if tail:
        sections.append((current_section, tail))

    chunks: list[RagChunk] = []
    for idx, (section_name, body) in enumerate(sections):
        # Prefix doc title & section so dense embeddings keep document scope during retrieval.
        text = f"{doc.title} | {section_name}: {body}"
        chunks.append(
            RagChunk(
                chunk_id=f"{doc.doc_id}::heading::{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                section=section_name,
                publisher=doc.publisher,
                source_url=doc.url,
                text=text,
                strategy="heading_aware",
            )
        )
    return chunks


def _chunk_fixed_overlap(doc: SourceDocument, window_words: int = 80, overlap_words: int = 20) -> list[RagChunk]:
    """Split raw document words into fixed-size overlapping windows without section awareness."""
    cleaned = re.sub(r"^#+\s*", "", doc.content, flags=re.MULTILINE)
    words = cleaned.split()
    step = max(window_words - overlap_words, 1)

    chunks: list[RagChunk] = []
    chunk_idx = 0
    for start in range(0, len(words), step):
        slice_words = words[start : start + window_words]
        if not slice_words:
            break
        chunks.append(
            RagChunk(
                chunk_id=f"{doc.doc_id}::fixed::{chunk_idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                section=f"Window {chunk_idx + 1}",
                publisher=doc.publisher,
                source_url=doc.url,
                text=" ".join(slice_words),
                strategy="fixed_80_overlap_20",
            )
        )
        chunk_idx += 1
        if start + window_words >= len(words):
            break
    return chunks


def chunk_documents(
    strategy: ChunkStrategy = "heading_aware",
    docs_dir: Path = DOCS_DIR,
) -> list[RagChunk]:
    """Build chunks from all indexed documents under the chosen chunking strategy."""
    docs = load_documents(docs_dir=docs_dir)
    all_chunks: list[RagChunk] = []
    for doc in docs:
        if strategy == "heading_aware":
            all_chunks.extend(_chunk_heading_aware(doc))
        elif strategy == "fixed_80_overlap_20":
            all_chunks.extend(_chunk_fixed_overlap(doc))
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")
    return all_chunks
