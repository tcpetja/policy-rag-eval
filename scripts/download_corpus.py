#!/usr/bin/env python3
"""Reproducible, idempotent downloader for South African legislation PDFs.

Downloads official POPIA (Act No. 4 of 2013) and BCEA (Act No. 75 of 1997) PDFs
into `data/raw/` with browser headers, fallback URLs, timeout handling, and `%PDF`
magic-byte validation.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "raw"
PDF_MAGIC = b"%PDF"
MIN_PDF_BYTES = 1024

BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-ZA,en;q=0.9",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("download_corpus")


@dataclass(frozen=True)
class CorpusDocument:
    """Definition of a downloadable statutory PDF document."""

    name: str
    filename: str
    urls: tuple[str, ...]


CORPUS_DOCUMENTS: tuple[CorpusDocument, ...] = (
    CorpusDocument(
        name="POPIA (Act No. 4 of 2013)",
        filename="popia_act_4_of_2013.pdf",
        urls=(
            "https://www.gov.za/sites/default/files/gcis_document/201409/3706726-11act4of2013protectionofpersonalinforcorrect.pdf",
            "https://legalservices.ukzn.ac.za/wp-content/uploads/2021/05/POPI-ACT.pdf",
        ),
    ),
    CorpusDocument(
        name="BCEA (Act No. 75 of 1997)",
        filename="bcea_act_75_of_1997.pdf",
        urls=(
            "https://www.gov.za/sites/default/files/gcis_document/201409/a75-97.pdf",
            "https://www.labour.gov.za/DocumentCenter/Regulations%20and%20Notices/Regulations/Basic%20Conditions%20of%20Employment/Amended%20regulations%202014%20English%20version.pdf",
        ),
    ),
)


def is_valid_pdf_file(path: Path) -> bool:
    """Return True if path exists, exceeds minimum size, and begins with `%PDF` magic bytes."""
    if not path.is_file() or path.stat().st_size < MIN_PDF_BYTES:
        return False
    with path.open("rb") as fh:
        header = fh.read(len(PDF_MAGIC))
    return header == PDF_MAGIC


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pdf_text(path: Path) -> tuple[int, int]:
    """Verify PDF parses cleanly and extract (page_count, char_count)."""
    try:
        import pymupdf  # type: ignore[import-untyped]

        with pymupdf.open(path) as doc:
            pages = len(doc)
            chars = sum(len(page.get_text("text").strip()) for page in doc)
        return pages, chars
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = len(reader.pages)
        chars = sum(len((page.extract_text() or "").strip()) for page in reader.pages)
        return pages, chars


def download_single_url(
    client: httpx.Client,
    url: str,
    dest: Path,
) -> bool:
    """Attempt to download a PDF from a single URL with `%PDF` validation."""
    temp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            first_chunk_checked = False
            total_bytes = 0
            with temp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=65536):
                    if not chunk:
                        continue
                    if not first_chunk_checked:
                        if not chunk.startswith(PDF_MAGIC):
                            logger.warning(
                                "URL did not return PDF magic bytes (%r): %s",
                                chunk[:16],
                                url,
                            )
                            return False
                        first_chunk_checked = True
                    fh.write(chunk)
                    total_bytes += len(chunk)

        if not first_chunk_checked or total_bytes < MIN_PDF_BYTES:
            logger.warning("Downloaded file too small (%d bytes) from %s", total_bytes, url)
            return False

        temp_path.replace(dest)
        return True
    except (httpx.HTTPError, OSError) as exc:
        logger.warning("Failed downloading %s: %s", url, exc)
        return False
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def download_document(
    client: httpx.Client,
    doc: CorpusDocument,
    output_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """Idempotently download a corpus PDF trying primary then fallback URLs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / doc.filename

    if not force and is_valid_pdf_file(dest):
        size_kb = dest.stat().st_size / 1024
        logger.info(
            "Skipping %s — valid PDF already exists at %s (%.1f KB, sha256=%s...)",
            doc.name,
            dest,
            size_kb,
            sha256_file(dest)[:12],
        )
        return dest

    for idx, url in enumerate(doc.urls, start=1):
        label = "primary" if idx == 1 else f"fallback #{idx - 1}"
        logger.info("Downloading %s (%s): %s", doc.name, label, url)
        if download_single_url(client, url, dest):
            size_kb = dest.stat().st_size / 1024
            logger.info(
                "Saved %s -> %s (%.1f KB, sha256=%s...)",
                doc.name,
                dest,
                size_kb,
                sha256_file(dest)[:12],
            )
            return dest

    raise RuntimeError(
        f"Unable to download valid PDF for {doc.name} from any configured URL: {doc.urls}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download South African legislation PDFs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for raw PDFs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if valid PDFs already exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Read timeout in seconds for each HTTP request (default: 60).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    timeout = httpx.Timeout(connect=15.0, read=args.timeout, write=15.0, pool=15.0)

    failures: list[str] = []
    with httpx.Client(
        headers=BROWSER_HEADERS,
        timeout=timeout,
        follow_redirects=True,
    ) as client:
        for doc in CORPUS_DOCUMENTS:
            try:
                path = download_document(client, doc, args.output_dir, force=args.force)
                pages, chars = verify_pdf_text(path)
                logger.info(
                    "Verified %s: %d pages, %d extracted text chars.",
                    doc.filename,
                    pages,
                    chars,
                )
                if chars < 500:
                    logger.warning(
                        "%s has unusually low extracted text (%d chars).",
                        doc.filename,
                        chars,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error("Error fetching %s: %s", doc.name, exc)
                failures.append(f"{doc.name}: {exc}")

    if failures:
        logger.error("Corpus download finished with %d failure(s).", len(failures))
        return 1

    logger.info("All %d legislation PDFs downloaded and verified.", len(CORPUS_DOCUMENTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
