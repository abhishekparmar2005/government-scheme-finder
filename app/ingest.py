"""Ingestion: read PDFs/text files -> clean -> chunk -> embed -> store in ChromaDB.

Usage:
    python -m app.ingest                      # index everything in data/pdfs
    python -m app.ingest --data-dir data/sample
    python -m app.ingest --reset              # wipe the index first
    python -m app.ingest --if-empty           # only index if the store is empty (used by Docker)
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import split_text
from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .vectorstore import VectorStore

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
BATCH_SIZE = 64


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # file path relative to the data dir
    scheme: str
    page: int


def scheme_name(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip()


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Text/markdown files count as a single page."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def iter_files(data_dir: Path) -> list[Path]:
    suffixes = {".pdf"} if data_dir.name.lower() == "pdfs" else SUPPORTED_SUFFIXES
    return sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes and p.stem.lower() != "readme"
    )


def build_chunks(data_dir: Path, chunk_size: int, overlap: int) -> tuple[list[Chunk], int, list[str]]:
    """Returns (chunks, number_of_files, warnings)."""
    chunks: list[Chunk] = []
    warnings: list[str] = []
    files = iter_files(data_dir)
    for path in files:
        rel = path.relative_to(data_dir).as_posix()
        try:
            pages = extract_pages(path)
        except Exception as exc:
            warnings.append(f"{rel}: could not be read ({exc})")
            continue
        empty_pages = 0
        for page_no, text in pages:
            pieces = split_text(text, chunk_size, overlap)
            if not pieces:
                empty_pages += 1
            for i, piece in enumerate(pieces):
                chunks.append(
                    Chunk(id=f"{rel}|p{page_no}|c{i}", text=piece, source=rel, scheme=scheme_name(path), page=page_no)
                )
        if empty_pages == len(pages):
            warnings.append(f"{rel}: no extractable text (scanned PDF? OCR is not supported)")
        elif empty_pages:
            warnings.append(f"{rel}: {empty_pages} page(s) had no extractable text")
    return chunks, len(files), warnings


def ingest(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    data_dir: Path | str | None = None,
    reset: bool = False,
) -> dict:
    settings = settings or get_settings()
    data_dir = Path(data_dir or settings.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    embedder = embedder or get_embedder(settings)
    store = store or VectorStore(settings.chroma_dir, settings.collection)
    if reset:
        store.reset()

    chunks, n_files, warnings = build_chunks(data_dir, settings.chunk_size, settings.chunk_overlap)
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = embedder.embed([c.text for c in batch])
        store.add(
            ids=[c.id for c in batch],
            texts=[c.text for c in batch],
            embeddings=vectors,
            metadatas=[{"source": c.source, "scheme": c.scheme, "page": c.page} for c in batch],
        )
    return {"files": n_files, "chunks": len(chunks), "warnings": warnings, "total_indexed": store.count()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Index scheme documents into ChromaDB.")
    parser.add_argument("--data-dir", help="Folder with PDFs / .txt files (default: DATA_DIR or data/pdfs)")
    parser.add_argument("--reset", action="store_true", help="Delete the existing index first")
    parser.add_argument("--if-empty", action="store_true", help="Skip if the index already has data")
    args = parser.parse_args()

    settings = get_settings()
    store = VectorStore(settings.chroma_dir, settings.collection)
    if args.if_empty and store.count() > 0:
        print(f"Index already has {store.count()} chunks - skipping ingestion.")
        return

    data_dir = Path(args.data_dir or settings.data_dir)
    if not iter_files(data_dir):
        print(f"No PDF/TXT files found in {data_dir}. Add scheme documents and re-run `python -m app.ingest`.")
        return

    result = ingest(settings=settings, store=store, data_dir=data_dir, reset=args.reset)
    print(f"Indexed {result['chunks']} chunks from {result['files']} file(s). Total in index: {result['total_indexed']}.")
    for warning in result["warnings"]:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
