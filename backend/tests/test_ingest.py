"""Unit tests for chunking, section-ref extraction, access tagging, and checksum idempotency."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from app.ingest import (
    ChunkRecord,
    DocumentRecord,
    PageText,
    build_chunks_from_pages,
    compute_file_sha256,
    extract_section_ref,
    infer_document_metadata,
    ingest_file,
    recursive_chunk_text,
)


class _InMemoryDocumentStore:
    """In-memory test double for DocumentStore."""

    def __init__(self, *, fail_on_insert_chunks: bool = False) -> None:
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: dict[str, list[dict[str, Any]]] = {}
        self._counter = 0
        self.fail_on_insert_chunks = fail_on_insert_chunks

    def get_document_by_checksum(self, checksum: str) -> dict[str, Any] | None:
        for doc in self.documents.values():
            if doc["checksum"] == checksum:
                return doc
        return None

    def count_chunks_for_document(self, document_id: str) -> int:
        return len(self.chunks.get(document_id, []))

    def delete_document(self, document_id: str) -> None:
        self.documents.pop(document_id, None)
        self.chunks.pop(document_id, None)

    def insert_document(self, doc: DocumentRecord) -> str:
        self._counter += 1
        doc_id = f"doc-{self._counter}"
        self.documents[doc_id] = {
            "id": doc_id,
            "title": doc.title,
            "source_file": doc.source_file,
            "access_level": doc.access_level,
            "checksum": doc.checksum,
        }
        self.chunks[doc_id] = []
        return doc_id

    def insert_chunks(
        self,
        document_id: str,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if self.fail_on_insert_chunks:
            raise RuntimeError("Simulated database failure")
        rows = [
            {
                "document_id": document_id,
                "chunk_index": chunk.chunk_index,
                "section_ref": chunk.section_ref,
                "content": chunk.content,
                "access_level": chunk.access_level,
                "embedding": list(emb),
                "metadata": chunk.metadata,
            }
            for chunk, emb in zip(chunks, embeddings, strict=True)
        ]
        self.chunks[document_id].extend(rows)
        return len(rows)


class _FakeEmbedder:
    """Deterministic unit-norm embedder that counts invocations."""

    def __init__(self, dims: int = 768) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        request_delay_seconds: float | None = None,
    ) -> list[list[float]]:
        self.calls.append(list(texts))
        unit = [1.0] + [0.0] * (self.dims - 1)
        return [list(unit) for _ in texts]


def test_recursive_chunk_text_respects_size_and_overlap() -> None:
    paragraphs = [
        f"Paragraph {i}: The responsible party must process personal information lawfully "
        f"and in a reasonable manner that does not infringe the privacy of the data subject."
        for i in range(1, 25)
    ]
    text = "\n\n".join(paragraphs)

    chunks = recursive_chunk_text(text, chunk_size=400, chunk_overlap=80)
    assert len(chunks) > 4
    assert all(0 < len(chunk) <= 400 for chunk in chunks)

    # Confirm overlap carries trailing words from chunk N into chunk N+1
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        tail_words = prev_chunk.split()[-4:]
        assert any(word in next_chunk for word in tail_words)


def test_recursive_chunk_text_validates_arguments() -> None:
    assert recursive_chunk_text("   \n\n  ") == []
    with pytest.raises(ValueError, match="chunk_size"):
        recursive_chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_chunk_text("abc", chunk_size=100, chunk_overlap=100)


@pytest.mark.parametrize(
    ("text", "previous", "expected"),
    [
        ("Under Section 72, transborder flows require adequate protection.", None, "Section 72"),
        ("CHAPTER 3\nConditions for lawful processing", None, "Chapter 3"),
        ("72. (1) A responsible party in the Republic may not transfer...", None, "Section 72"),
        ("## Section 4: Security Incident Escalation SLAs", None, "Section 4"),
        ("## API Key Rotation Policy\nRotate every 90 days.", None, "API Key Rotation Policy"),
        ("Continuation text without any heading or section number.", "Section 22", "Section 22"),
    ],
)
def test_extract_section_ref(text: str, previous: str | None, expected: str | None) -> None:
    assert extract_section_ref(text, previous_ref=previous) == expected


def test_infer_document_metadata_access_levels() -> None:
    popia_title, popia_level = infer_document_metadata(Path("popia_act_4_of_2013.pdf"))
    bcea_title, bcea_level = infer_document_metadata(Path("bcea_act_75_of_1997.pdf"))
    internal_title, internal_level = infer_document_metadata(Path("internal_security_policy.md"))
    _, custom_internal = infer_document_metadata(Path("hr_confidential_handbook.md"))
    _, custom_public = infer_document_metadata(Path("public_faq.md"))

    assert "POPIA" in popia_title and popia_level == "public"
    assert "BCEA" in bcea_title and bcea_level == "public"
    assert "Security" in internal_title and internal_level == "internal"
    assert custom_internal == "internal"
    assert custom_public == "public"


def test_build_chunks_from_pages_tracks_page_numbers_and_sections() -> None:
    pages = [
        PageText(page_number=1, text="CHAPTER 3\n" + ("Lawful processing rules. " * 25)),
        PageText(
            page_number=2,
            text="72. (1) A responsible party may not transfer personal information. " * 15,
        ),
    ]
    chunks = build_chunks_from_pages(
        pages,
        source_file="popia_act_4_of_2013.pdf",
        access_level="public",
        chunk_size=500,
        chunk_overlap=80,
    )
    assert len(chunks) >= 2
    assert chunks[0].section_ref == "Chapter 3"
    assert chunks[0].metadata["page_start"] == 1
    assert any(chunk.section_ref == "Section 72" for chunk in chunks)
    assert all(chunk.access_level == "public" for chunk in chunks)
    assert chunks[-1].metadata["page_end"] == 2


def test_ingest_file_checksum_idempotency_and_change_detection(tmp_path: Path) -> None:
    policy = tmp_path / "internal_security_policy.md"
    policy.write_text(
        "# Internal Security Policy\n\n## Section 1: Guardrails\n"
        "Never leak internal data to public users.\n\n"
        "## Section 2: Key Rotation\nRotate LLM_API_KEY every 90 days.\n",
        encoding="utf-8",
    )

    store = _InMemoryDocumentStore()
    embedder = _FakeEmbedder()

    first = ingest_file(policy, store=store, embedder=embedder, chunk_size=150, chunk_overlap=30)
    assert first.status == "ingested"
    assert first.access_level == "internal"
    assert first.chunk_count >= 1
    assert len(embedder.calls) == 1
    assert first.checksum == compute_file_sha256(policy)

    # Re-running on unchanged file must skip embedding and DB writes completely
    second = ingest_file(policy, store=store, embedder=embedder, chunk_size=150, chunk_overlap=30)
    assert second.status == "skipped"
    assert second.document_id == first.document_id
    assert second.chunk_count == first.chunk_count
    assert len(embedder.calls) == 1

    # Modifying content changes SHA-256 checksum and triggers a fresh ingest
    policy.write_text(policy.read_text(encoding="utf-8") + "\nExtra clause.\n", encoding="utf-8")
    third = ingest_file(policy, store=store, embedder=embedder, chunk_size=150, chunk_overlap=30)
    assert third.status == "ingested"
    assert third.checksum != first.checksum
    assert len(embedder.calls) == 2


def test_ingest_file_rolls_back_document_on_chunk_insert_failure(tmp_path: Path) -> None:
    doc_path = tmp_path / "public_guide.md"
    doc_path.write_text("## Section 1\nSample public guidance text.", encoding="utf-8")

    store = _InMemoryDocumentStore(fail_on_insert_chunks=True)
    embedder = _FakeEmbedder()

    with pytest.raises(RuntimeError, match="Simulated database failure"):
        ingest_file(doc_path, store=store, embedder=embedder)

    assert store.documents == {}
    assert store.chunks == {}
