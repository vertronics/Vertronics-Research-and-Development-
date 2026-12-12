from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.embeddings import GeminiEmbeddings


@pytest.fixture
def embeddings():
    instance = GeminiEmbeddings.__new__(GeminiEmbeddings)
    instance.dimensions = 3
    instance.batch_size = 2
    return instance


def make_response(vectors):
    return SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=vector)
            for vector in vectors
        ]
    )


def test_embed_documents_returns_correct_vectors(embeddings):
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    with patch.object(
        embeddings,
        "_embed_with_retry",
        return_value=make_response(vectors),
    ) as mock_embed:
        result = embeddings.embed_documents(["Document one", "Document two"])

    assert result == vectors
    mock_embed.assert_called_once_with(
        texts=["Document one", "Document two"],
        task_type="RETRIEVAL_DOCUMENT",
    )


def test_embed_documents_returns_empty_list_for_empty_input(embeddings):
    assert embeddings.embed_documents([]) == []


def test_embed_documents_rejects_blank_text(embeddings):
    with pytest.raises(ValueError):
        embeddings.embed_documents(["Valid text", "   "])


def test_embed_documents_processes_batches(embeddings):
    first_batch = make_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    second_batch = make_response([[0.7, 0.8, 0.9]])

    with patch.object(
        embeddings,
        "_embed_with_retry",
        side_effect=[first_batch, second_batch],
    ) as mock_embed:
        result = embeddings.embed_documents(
            ["Document one", "Document two", "Document three"]
        )

    assert len(result) == 3
    assert mock_embed.call_count == 2


def test_embed_documents_rejects_wrong_embedding_count(embeddings):
    response = make_response([[0.1, 0.2, 0.3]])

    with patch.object(
        embeddings,
        "_embed_with_retry",
        return_value=response,
    ):
        with pytest.raises(
            RuntimeError,
            match="unexpected number of embeddings",
        ):
            embeddings.embed_documents(["First", "Second"])


def test_embed_documents_rejects_wrong_dimensions(embeddings):
    response = make_response([[0.1, 0.2]])

    with patch.object(
        embeddings,
        "_embed_with_retry",
        return_value=response,
    ):
        with pytest.raises(
            RuntimeError,
            match="unexpected embedding dimension",
        ):
            embeddings.embed_documents(["Document one"])


def test_embed_query_returns_vector(embeddings):
    vector = [0.1, 0.2, 0.3]

    with patch.object(
        embeddings,
        "_embed_with_retry",
        return_value=make_response([vector]),
    ) as mock_embed:
        result = embeddings.embed_query("What is signal filtering?")

    assert result == vector
    mock_embed.assert_called_once_with(
        texts="What is signal filtering?",
        task_type="RETRIEVAL_QUERY",
    )


def test_embed_query_rejects_empty_text(embeddings):
    with pytest.raises(ValueError):
        embeddings.embed_query("")


def test_embed_query_rejects_wrong_dimensions(embeddings):
    response = make_response([[0.1, 0.2]])

    with patch.object(
        embeddings,
        "_embed_with_retry",
        return_value=response,
    ):
        with pytest.raises(
            RuntimeError,
            match="unexpected query dimension",
        ):
            embeddings.embed_query("Test query")