import pytest

from langchain_core.documents import Document

from config import CHUNK_SIZE
from src.text_splitter import split_documents


def test_split_documents_rejects_empty_input():
    with pytest.raises(ValueError, match="No documents provided"):
        split_documents([])


def test_split_documents_creates_chunks():
    document = Document(
        page_content=("This is a test sentence. " * 200),
        metadata={"source": "sample.pdf", "page": 1},
    )

    chunks = split_documents([document])

    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)


def test_split_documents_respects_chunk_size():
    document = Document(
        page_content=("Technical content for testing. " * 200),
        metadata={"source": "sample.pdf", "page": 3},
    )

    chunks = split_documents([document])

    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)


def test_split_documents_preserves_metadata():
    document = Document(
        page_content=("Signal processing and filtering. " * 100),
        metadata={"source": "dsp.pdf", "page": 7},
    )

    chunks = split_documents([document])

    assert all(chunk.metadata["source"] == "dsp.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 7 for chunk in chunks)
    assert all("start_index" in chunk.metadata for chunk in chunks)