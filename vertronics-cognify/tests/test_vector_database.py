"""
Unit tests for the persistent ChromaDB integration.
"""

import pytest

from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from src.vector_database import VectorDatabase


@pytest.fixture
def database():
    """Create a VectorDatabase instance with mocked dependencies."""

    with patch("src.vector_database.GeminiEmbeddings") as mock_embeddings:
        with patch("src.vector_database.Chroma") as mock_chroma:

            instance = VectorDatabase()

            yield instance, mock_chroma, mock_embeddings


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="FFT-based filtering procedure.",
            metadata={"source": "test.pdf", "page": 17},
        ),
        Document(
            page_content="FIR and IIR filter applications.",
            metadata={"source": "test.pdf", "page": 18},
        ),
    ]


def test_database_initialization(database):
    instance, mock_chroma, mock_embeddings = database

    mock_embeddings.assert_called_once()

    mock_chroma.assert_called_once()

    assert instance.vector_store is mock_chroma.return_value


def test_add_documents(database, sample_documents):
    instance, _, _ = database

    instance.vector_store.add_documents.return_value = [
        "id_1",
        "id_2",
    ]

    result = instance.add_documents(sample_documents)

    assert result == ["id_1", "id_2"]

    instance.vector_store.add_documents.assert_called_once_with(
        documents=sample_documents
    )


def test_add_documents_rejects_empty_list(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.add_documents([])


def test_add_documents_rejects_empty_content(database):
    instance, _, _ = database

    documents = [
        Document(page_content="   ")
    ]

    with pytest.raises(ValueError):
        instance.add_documents(documents)

    instance.vector_store.add_documents.assert_not_called()


def test_similarity_search(database, sample_documents):
    instance, _, _ = database

    instance.vector_store.similarity_search.return_value = (
        sample_documents
    )

    result = instance.similarity_search(
        "FFT filtering",
        k=2,
    )

    assert result == sample_documents

    instance.vector_store.similarity_search.assert_called_once_with(
        query="FFT filtering",
        k=2,
    )


def test_similarity_search_rejects_empty_query(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.similarity_search("")


def test_similarity_search_rejects_invalid_k(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.similarity_search("FFT filtering", k=0)


def test_similarity_search_with_score(database, sample_documents):
    instance, _, _ = database

    instance.vector_store.similarity_search_with_score.return_value = [
        (sample_documents[0], 0.15),
        (sample_documents[1], 0.20),
    ]

    result = instance.similarity_search_with_score(
        "FFT filtering",
        k=2,
    )

    assert len(result) == 2
    assert result[0] == (sample_documents[0], 0.15)
    assert isinstance(result[0][1], float)

    instance.vector_store.similarity_search_with_score.assert_called_once_with(
        query="FFT filtering",
        k=2,
    )


def test_similarity_search_with_score_rejects_empty_query(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.similarity_search_with_score("")


def test_similarity_search_with_score_rejects_invalid_k(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.similarity_search_with_score(
            "FFT filtering",
            k=0,
        )


def test_mmr_search(database, sample_documents):
    instance, _, _ = database

    instance.vector_store.max_marginal_relevance_search.return_value = (
        sample_documents
    )

    result = instance.mmr_search(
        query="FFT filtering",
        k=2,
        fetch_k=12,
        lambda_mult=0.7,
    )

    assert result == sample_documents

    instance.vector_store.max_marginal_relevance_search.assert_called_once_with(
        query="FFT filtering",
        k=2,
        fetch_k=12,
        lambda_mult=0.7,
    )


def test_mmr_search_rejects_empty_query(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.mmr_search("")


def test_mmr_search_rejects_invalid_k(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.mmr_search(
            "FFT filtering",
            k=0,
        )


def test_mmr_search_rejects_fetch_k_less_than_k(database):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.mmr_search(
            "FFT filtering",
            k=5,
            fetch_k=3,
        )


@pytest.mark.parametrize("lambda_mult", [-0.1, 1.1])
def test_mmr_search_rejects_invalid_lambda(database, lambda_mult):
    instance, _, _ = database

    with pytest.raises(ValueError):
        instance.mmr_search(
            "FFT filtering",
            lambda_mult=lambda_mult,
        )


def test_get_collection_count(database):
    instance, _, _ = database

    instance.vector_store._collection.count.return_value = 230

    result = instance.get_collection_count()

    assert result == 230

    instance.vector_store._collection.count.assert_called_once()


def test_clear_collection(database):
    instance, mock_chroma, _ = database

    instance.clear_collection()

    instance.vector_store.delete_collection.assert_called_once()

    assert mock_chroma.call_count == 2

    assert instance.vector_store is mock_chroma.return_value