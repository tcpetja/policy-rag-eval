"""Idempotent PDF/Markdown ingestion pipeline for policy-rag-eval.

Extracts text from PDFs (PyMuPDF preferred with pypdf fallback) and Markdown files,
detects statutory section/chapter references, performs recursive chunking with overlap,
generates L2-normalized embeddings via OpenAICompatibleClient, and persists documents
and chunks idempotently into Supabase Postgres using SHA-256 checksum deduplication.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.config import REPO_ROOT, Settings, get_settings
from app.llm_client import OpenAICompatibleClient

logger = logging.getLogger(__name__)

AccessLevel = Literal["public", "internal"]

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 180
DEFAULT_DB_INSERT_BATCH_SIZE = 100
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "raw"

KNOWN_DOCUMENTS: dict[str, tuple[str, AccessLevel]] = {
    "popia_act_4_of_2013.pdf": (
        "Protection of Personal Information Act (POPIA, Act No. 4 of 2013)",
        "public",
    ),
    "bcea_act_75_of_1997.pdf": (
        "Basic Conditions of Employment Act (BCEA, Act No. 75 of 1997)",
        "public",
    ),
    "internal_security_policy.md": (
        "Internal AI Security, POPIA Compliance & Operational Policy",
        "internal",
    ),
}

# Section / chapter reference patterns ordered from most explicit to statutory shorthand
_EXPLICIT_SECTION_RE = re.compile(
    r"\bSection\s+(\d+(?:\.\d+)?[A-Z]?)\b",
    re.IGNORECASE,
)
_EXPLICIT_CHAPTER_RE = re.compile(
    r"\bChapter\s+(\d+|[IVXLCDM]+)\b",
    re.IGNORECASE,
)
_STATUTORY_SECTION_LINE_RE = re.compile(
    r"(?m)^\s*(\d{1,3}[A-Z]?)\.\s+(?:\(\d+\)|[A-Z][A-Za-z]{2,})",
)
_MARKDOWN_HEADING_RE = re.compile(r"(?m)^#{1,3}\s+(.+?)\s*$")


class DocumentRecord(BaseModel):
    """Metadata for a single corpus file prior to chunking."""

    title: str
    source_file: str
    access_level: AccessLevel
    checksum: str


class ChunkRecord(BaseModel):
    """Prepared chunk ready for embedding and database insertion."""

    chunk_index: int = Field(ge=0)
    section_ref: str | None = None
    content: str = Field(min_length=1)
    access_level: AccessLevel
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResult(BaseModel):
    """Structured summary of ingesting one document."""

    source_file: str
    title: str
    access_level: AccessLevel
    checksum: str
    status: Literal["ingested", "skipped", "dry_run"]
    chunk_count: int = Field(ge=0)
    document_id: str | None = None


@dataclass(frozen=True)
class PageText:
    """Extracted text for a single PDF page or logical Markdown section."""

    page_number: int | None
    text: str


class DocumentStore(Protocol):
    """Storage abstraction for Supabase documents and chunks (mockable in unit tests)."""

    def get_document_by_checksum(self, checksum: str) -> dict[str, Any] | None: ...

    def count_chunks_for_document(self, document_id: str) -> int: ...

    def delete_document(self, document_id: str) -> None: ...

    def insert_document(self, doc: DocumentRecord) -> str: ...

    def insert_chunks(
        self,
        document_id: str,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> int: ...


class Embedder(Protocol):
    """Embedding client protocol (mockable in unit tests)."""

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        request_delay_seconds: float | None = None,
    ) -> list[list[float]]: ...


class SupabaseDocumentStore:
    """Supabase PostgREST-backed implementation of DocumentStore."""

    def __init__(self, url: str, service_role_key: str, *, batch_size: int = 100) -> None:
        from supabase import create_client

        self._client = create_client(url, service_role_key)
        self._batch_size = batch_size

    def get_document_by_checksum(self, checksum: str) -> dict[str, Any] | None:
        response = (
            self._client.table("documents")
            .select("id,title,source_file,access_level,checksum")
            .eq("checksum", checksum)
            .limit(1)
            .execute()
        )
        rows = response.data or []
        return rows[0] if rows else None

    def count_chunks_for_document(self, document_id: str) -> int:
        response = (
            self._client.table("document_chunks")
            .select("id", count="exact")
            .eq("document_id", document_id)
            .limit(1)
            .execute()
        )
        return int(response.count or 0)

    def delete_document(self, document_id: str) -> None:
        self._client.table("documents").delete().eq("id", document_id).execute()

    def insert_document(self, doc: DocumentRecord) -> str:
        response = (
            self._client.table("documents")
            .insert(
                {
                    "title": doc.title,
                    "source_file": doc.source_file,
                    "access_level": doc.access_level,
                    "checksum": doc.checksum,
                }
            )
            .execute()
        )
        rows = response.data or []
        if not rows or "id" not in rows[0]:
            raise RuntimeError(f"Supabase failed to return id for inserted doc {doc.source_file}")
        return str(rows[0]["id"])

    def insert_chunks(
        self,
        document_id: str,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        rows = [
            {
                "document_id": document_id,
                "chunk_index": chunk.chunk_index,
                "section_ref": chunk.section_ref,
                "content": chunk.content,
                "access_level": chunk.access_level,
                "embedding": list(embedding),
                "metadata": chunk.metadata,
            }
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        inserted = 0
        for start in range(0, len(rows), self._batch_size):
            batch = rows[start : start + self._batch_size]
            self._client.table("document_chunks").insert(batch).execute()
            inserted += len(batch)
        return inserted


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def infer_document_metadata(path: Path) -> tuple[str, AccessLevel]:
    """Determine canonical title and RBAC access_level for a corpus file."""
    filename = path.name
    if filename in KNOWN_DOCUMENTS:
        return KNOWN_DOCUMENTS[filename]

    lowered = filename.lower()
    access_level: AccessLevel = (
        "internal"
        if any(token in lowered for token in ("internal", "confidential", "private", "restricted"))
        else "public"
    )
    title = path.stem.replace("_", " ").replace("-", " ").title()
    return title, access_level


def _normalize_whitespace(text: str) -> str:
    """Normalize line endings and excessive blank lines while preserving paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def extract_pdf_pages(path: Path, *, prefer_pymupdf: bool = True) -> list[PageText]:
    """Extract per-page text from a PDF using PyMuPDF (fitz) with pypdf fallback."""
    if prefer_pymupdf:
        try:
            import pymupdf  # type: ignore[import-untyped]

            pages: list[PageText] = []
            with pymupdf.open(path) as doc:
                for page_idx, page in enumerate(doc, start=1):
                    cleaned = _normalize_whitespace(page.get_text("text"))
                    if cleaned:
                        pages.append(PageText(page_number=page_idx, text=cleaned))
            return pages
        except ImportError:
            logger.info("PyMuPDF not installed; falling back to pypdf for %s.", path.name)

    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page_idx, page in enumerate(reader.pages, start=1):
        cleaned = _normalize_whitespace(page.extract_text() or "")
        if cleaned:
            pages.append(PageText(page_number=page_idx, text=cleaned))
    return pages


def extract_markdown_pages(path: Path) -> list[PageText]:
    """Load a Markdown file as a single normalized logical page."""
    raw = path.read_text(encoding="utf-8")
    cleaned = _normalize_whitespace(raw)
    return [PageText(page_number=None, text=cleaned)] if cleaned else []


def extract_document_pages(path: Path) -> list[PageText]:
    """Dispatch document extraction by file extension (`.pdf` or `.md`)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_pages(path)
    if suffix in {".md", ".markdown"}:
        return extract_markdown_pages(path)
    raise ValueError(f"Unsupported file type for ingestion: {path.name}")


def extract_section_ref(text: str, previous_ref: str | None = None) -> str | None:
    """Detect the primary statutory section or chapter reference within a text chunk.

    Recognizes explicit references (`Section 72`, `Chapter 3`), numbered SA statutory
    clauses (`72. (1) ...`), and Markdown section headers. Falls back to `previous_ref`
    so mid-section continuation chunks retain provenance.
    """
    section_match = _EXPLICIT_SECTION_RE.search(text)
    if section_match:
        return f"Section {section_match.group(1)}"

    chapter_match = _EXPLICIT_CHAPTER_RE.search(text)
    if chapter_match:
        return f"Chapter {chapter_match.group(1).upper()}"

    statutory_match = _STATUTORY_SECTION_LINE_RE.search(text)
    if statutory_match:
        return f"Section {statutory_match.group(1)}"

    heading_match = _MARKDOWN_HEADING_RE.search(text)
    if heading_match:
        heading = heading_match.group(1).strip()
        if heading:
            return heading[:120]

    return previous_ref


def _split_long_segment(
    text: str,
    chunk_size: int,
    separators: Sequence[str],
) -> list[str]:
    """Recursively split a text block until every piece fits within `chunk_size`."""
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    remaining_seps = separators[1:]

    if not sep:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    if sep not in text:
        return _split_long_segment(text, chunk_size, remaining_seps)

    parts = text.split(sep)
    merged: list[str] = []
    current = ""

    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else part + sep
        if not piece:
            continue

        if len(piece) > chunk_size:
            if current:
                merged.append(current)
                current = ""
            merged.extend(_split_long_segment(piece, chunk_size, remaining_seps))
            continue

        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                merged.append(current)
            current = piece

    if current:
        merged.append(current)

    return merged


def recursive_chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Sequence[str] = ("\n\n", "\n", ". ", "; ", " ", ""),
) -> list[str]:
    """Split text recursively into overlapping chunks bounded by `chunk_size`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    raw_pieces = _split_long_segment(cleaned, chunk_size, separators)

    chunks: list[str] = []
    for piece in raw_pieces:
        stripped = piece.strip()
        if not stripped:
            continue

        if not chunks or chunk_overlap == 0:
            chunks.append(stripped)
            continue

        prev = chunks[-1]
        overlap_text = prev[-chunk_overlap:].lstrip()
        # Trim overlap to the nearest word boundary when possible to avoid split words
        if len(overlap_text) == chunk_overlap and " " in overlap_text:
            overlap_text = overlap_text.split(" ", 1)[1].lstrip()

        combined = f"{overlap_text}\n{stripped}".strip() if overlap_text else stripped
        if len(combined) > chunk_size:
            # Cap overlap so combined chunk strictly respects chunk_size
            available = chunk_size - len(stripped) - 1
            if available > 20:
                trimmed_overlap = prev[-available:].lstrip()
                if " " in trimmed_overlap:
                    trimmed_overlap = trimmed_overlap.split(" ", 1)[1].lstrip()
                combined = f"{trimmed_overlap}\n{stripped}".strip() if trimmed_overlap else stripped
            else:
                combined = stripped

        chunks.append(combined)

    return chunks


def build_chunks_from_pages(
    pages: Sequence[PageText],
    *,
    source_file: str,
    access_level: AccessLevel,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Convert extracted pages into ordered ChunkRecords with page and section metadata."""
    if not pages:
        return []

    # Concatenate pages while tracking exact character spans for page provenance
    joined_parts: list[str] = []
    page_spans: list[tuple[int, int, int | None]] = []
    cursor = 0

    for idx, page in enumerate(pages):
        if idx > 0:
            joined_parts.append("\n\n")
            cursor += 2
        start = cursor
        joined_parts.append(page.text)
        cursor += len(page.text)
        page_spans.append((start, cursor, page.page_number))

    full_text = "".join(joined_parts)
    raw_chunks = recursive_chunk_text(
        full_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    records: list[ChunkRecord] = []
    search_cursor = 0
    current_section_ref: str | None = None

    for chunk_idx, chunk_text in enumerate(raw_chunks):
        # Locate chunk core anchor in full_text to resolve spanning page numbers
        anchor = chunk_text[-min(len(chunk_text), 120) :]
        found_pos = full_text.find(anchor, max(0, search_cursor - chunk_overlap - 120))
        if found_pos != -1:
            end_pos = found_pos + len(anchor)
            start_pos = max(0, end_pos - len(chunk_text))
            search_cursor = end_pos
        else:
            start_pos = search_cursor
            end_pos = min(len(full_text), start_pos + len(chunk_text))

        matched_pages = [
            page_num
            for span_start, span_end, page_num in page_spans
            if page_num is not None and span_start < end_pos and span_end > start_pos
        ]

        current_section_ref = extract_section_ref(chunk_text, previous_ref=current_section_ref)

        metadata: dict[str, Any] = {
            "source_file": source_file,
            "char_count": len(chunk_text),
        }
        if matched_pages:
            metadata["page_start"] = min(matched_pages)
            metadata["page_end"] = max(matched_pages)

        records.append(
            ChunkRecord(
                chunk_index=chunk_idx,
                section_ref=current_section_ref,
                content=chunk_text,
                access_level=access_level,
                metadata=metadata,
            )
        )

    return records


def ingest_file(
    path: Path,
    *,
    store: DocumentStore,
    embedder: Embedder,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    title: str | None = None,
    access_level: AccessLevel | None = None,
    dry_run: bool = False,
) -> IngestResult:
    """Idempotently ingest a single PDF or Markdown file into the vector store."""
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    inferred_title, inferred_access = infer_document_metadata(path)
    doc_title = title or inferred_title
    doc_access: AccessLevel = access_level or inferred_access
    checksum = compute_file_sha256(path)

    existing = store.get_document_by_checksum(checksum)
    if existing is not None:
        existing_id = str(existing["id"])
        existing_chunks = store.count_chunks_for_document(existing_id)
        if existing_chunks > 0:
            logger.info(
                "Skipping %s (checksum=%s... already ingested with %d chunks).",
                path.name,
                checksum[:12],
                existing_chunks,
            )
            return IngestResult(
                source_file=path.name,
                title=doc_title,
                access_level=doc_access,
                checksum=checksum,
                status="skipped",
                chunk_count=existing_chunks,
                document_id=existing_id,
            )

        logger.warning(
            "Found incomplete document record %s (%s) with 0 chunks; deleting and re-ingesting.",
            existing_id,
            path.name,
        )
        if not dry_run:
            store.delete_document(existing_id)

    pages = extract_document_pages(path)
    chunks = build_chunks_from_pages(
        pages,
        source_file=path.name,
        access_level=doc_access,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"No extractable text found in {path.name}")

    if dry_run:
        logger.info(
            "[DRY RUN] Would ingest %s (%s): %d chunks.",
            path.name,
            doc_access,
            len(chunks),
        )
        return IngestResult(
            source_file=path.name,
            title=doc_title,
            access_level=doc_access,
            checksum=checksum,
            status="dry_run",
            chunk_count=len(chunks),
            document_id=None,
        )

    logger.info(
        "Embedding %d chunks for %s (access_level=%s)...",
        len(chunks),
        path.name,
        doc_access,
    )
    embeddings = embedder.embed_texts([chunk.content for chunk in chunks])

    doc_record = DocumentRecord(
        title=doc_title,
        source_file=path.name,
        access_level=doc_access,
        checksum=checksum,
    )
    document_id = store.insert_document(doc_record)
    try:
        inserted = store.insert_chunks(document_id, chunks, embeddings)
    except Exception:
        logger.exception("Failed inserting chunks for %s; rolling back document row.", path.name)
        store.delete_document(document_id)
        raise

    logger.info(
        "Ingested %s -> document_id=%s (%d chunks, access_level=%s).",
        path.name,
        document_id,
        inserted,
        doc_access,
    )
    return IngestResult(
        source_file=path.name,
        title=doc_title,
        access_level=doc_access,
        checksum=checksum,
        status="ingested",
        chunk_count=inserted,
        document_id=document_id,
    )


def discover_corpus_files(data_dir: Path) -> list[Path]:
    """Return sorted PDF and Markdown files in `data_dir`."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {data_dir}")

    files = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".markdown"}
    )
    return files


def ingest_directory(
    data_dir: Path,
    *,
    store: DocumentStore,
    embedder: Embedder,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    dry_run: bool = False,
) -> list[IngestResult]:
    """Ingest all supported corpus files in `data_dir`."""
    files = discover_corpus_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No .pdf or .md corpus files found in {data_dir}")

    results: list[IngestResult] = []
    for file_path in files:
        results.append(
            ingest_file(
                file_path,
                store=store,
                embedder=embedder,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                dry_run=dry_run,
            )
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently ingest POPIA/BCEA PDFs and Markdown policies into Supabase."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing raw .pdf and .md corpus files (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Target chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Overlap between consecutive chunks in characters (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and chunk files without calling the embedding API or writing to Supabase.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    cfg = settings or get_settings()

    if args.dry_run:

        class _NoopStore:
            def get_document_by_checksum(self, checksum: str) -> dict[str, Any] | None:
                return None

            def count_chunks_for_document(self, document_id: str) -> int:
                return 0

            def delete_document(self, document_id: str) -> None:
                return None

            def insert_document(self, doc: DocumentRecord) -> str:
                return "dry-run-id"

            def insert_chunks(
                self,
                document_id: str,
                chunks: Sequence[ChunkRecord],
                embeddings: Sequence[Sequence[float]],
            ) -> int:
                return len(chunks)

        class _NoopEmbedder:
            def embed_texts(
                self,
                texts: Sequence[str],
                *,
                batch_size: int | None = None,
                request_delay_seconds: float | None = None,
            ) -> list[list[float]]:
                return []

        results = ingest_directory(
            args.data_dir,
            store=_NoopStore(),
            embedder=_NoopEmbedder(),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            dry_run=True,
        )
    else:
        supabase_url, service_role_key = cfg.require_supabase_credentials()
        store = SupabaseDocumentStore(
            supabase_url,
            service_role_key,
            batch_size=DEFAULT_DB_INSERT_BATCH_SIZE,
        )
        embedder = OpenAICompatibleClient(cfg)
        results = ingest_directory(
            args.data_dir,
            store=store,
            embedder=embedder,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            dry_run=False,
        )

    for res in results:
        logger.info(
            "SUMMARY | %-32s | %-8s | %-8s | chunks=%d",
            res.source_file,
            res.access_level,
            res.status,
            res.chunk_count,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
