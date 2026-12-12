"""
Document ingestion entry point for Vertronics Cognify.

Loads PDFs from data/input, splits them into chunks, generates Gemini
embeddings, and stores the chunks in the persistent ChromaDB collection.

Safe to rerun: deterministic chunk IDs prevent duplicate insertion for
documents processed by this script. Existing records are also checked by
content and metadata to avoid re-inserting legacy auto-ID records.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from config import DATA_INPUT_DIR
from src.document_loader import load_pdfs_from_directory
from src.text_splitter import split_documents
from src.vector_database import VectorDatabase


def _chunk_fingerprint(page_content: str, metadata: dict[str, Any]) -> str:
    """Create a stable fingerprint from chunk content and source metadata."""
    identity = {
        "content": page_content.strip(),
        "source": str(metadata.get("source", "")),
        "page": str(metadata.get("page", "")),
        "start_index": str(metadata.get("start_index", "")),
    }
    serialized = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_existing_fingerprints(database: VectorDatabase) -> set[str]:
    """Fingerprint existing records, including legacy auto-ID records."""
    existing = database.vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = existing.get("documents") or []
    metadatas = existing.get("metadatas") or []
    fingerprints: set[str] = set()

    for content, metadata in zip(documents, metadatas):
        if content is not None:
            fingerprints.add(
                _chunk_fingerprint(content, metadata or {})
            )

    return fingerprints


def ingest_documents() -> dict[str, int | float]:
    """Run the complete PDF-to-Chroma ingestion workflow."""
    start_time = time.perf_counter()
    input_directory = Path(DATA_INPUT_DIR)
    pdf_files = sorted(input_directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {input_directory.resolve()}"
        )

    print("=" * 60)
    print("VERTRONICS COGNIFY — DOCUMENT INGESTION")
    print("=" * 60)
    print(f"Input directory : {input_directory.resolve()}")
    print(f"PDF files found: {len(pdf_files)}")

    print("\n[1/4] Extracting PDF text...")
    documents = load_pdfs_from_directory(DATA_INPUT_DIR)
    extracted_pages = len(documents)
    print(f"      Extracted pages: {extracted_pages}")

    print("\n[2/4] Splitting documents into chunks...")
    chunks = split_documents(documents)
    print(f"      Generated chunks: {len(chunks)}")

    if not chunks:
        raise RuntimeError("Document splitting produced no chunks.")

    print("\n[3/4] Connecting to ChromaDB and checking existing records...")
    database = VectorDatabase()
    existing_fingerprints = _load_existing_fingerprints(database)

    new_documents = []
    new_ids = []
    skipped_chunks = 0

    for chunk in chunks:
        fingerprint = _chunk_fingerprint(
            chunk.page_content,
            chunk.metadata,
        )

        if fingerprint in existing_fingerprints:
            skipped_chunks += 1
            continue

        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, fingerprint))
        new_documents.append(chunk)
        new_ids.append(chunk_id)
        existing_fingerprints.add(fingerprint)

    print(f"      Existing matching chunks skipped: {skipped_chunks}")
    print(f"      New chunks to index: {len(new_documents)}")

    print("\n[4/4] Generating embeddings and indexing new chunks...")
    if new_documents:
        inserted_ids = database.vector_store.add_documents(
            documents=new_documents,
            ids=new_ids,
        )
        if len(inserted_ids) != len(new_documents):
            raise RuntimeError(
                "The number of indexed chunks did not match "
                "the number submitted to ChromaDB."
            )
        indexed_chunks = len(inserted_ids)
    else:
        indexed_chunks = 0
        print("      Nothing new to index.")

    total_chunks = database.get_collection_count()
    elapsed = round(time.perf_counter() - start_time, 2)

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"PDF files processed       : {len(pdf_files)}")
    print(f"Pages extracted           : {extracted_pages}")
    print(f"Chunks generated          : {len(chunks)}")
    print(f"New chunks indexed        : {indexed_chunks}")
    print(f"Duplicate chunks skipped  : {skipped_chunks}")
    print(f"Total chunks in ChromaDB  : {total_chunks}")
    print(f"Elapsed time              : {elapsed} seconds")
    print("=" * 60)

    return {
        "pdf_files": len(pdf_files),
        "pages_extracted": extracted_pages,
        "chunks_generated": len(chunks),
        "chunks_indexed": indexed_chunks,
        "chunks_skipped": skipped_chunks,
        "total_chunks": total_chunks,
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    """CLI entry point."""
    try:
        ingest_documents()
        return 0
    except Exception as exc:
        print(f"\nINGESTION FAILED: {exc}", file=sys.stderr)
        print(
            "No existing ChromaDB records were intentionally deleted.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
