"""
Tests for the document retrieval module.
"""

import pytest

from langchain_core.documents import Document

from src.retriever import DocumentRetriever


class MockVectorDatabase:

    def __init__(self, collection_count=230, distance=0.15):
        self.collection_count = collection_count
        self.distance = distance
        self.mmr_called = False
        self.similarity_called = False

        self.documents = [
            Document(
                page_content="FFT-based filtering procedure.",
                metadata={"source": "test.pdf", "page": 17},
            )
        ]

    def get_collection_count(self):
        return self.collection_count

    def similarity_search_with_score(self, query, k):
        return [(self.documents[0], self.distance)]

    def mmr_search(self, query, k, fetch_k, lambda_mult):
        self.mmr_called = True
        return self.documents[:k]

    def similarity_search(self, query, k):
        self.similarity_called = True
        return self.documents[:k]


@pytest.fixture
def retriever(monkeypatch):
    database = MockVectorDatabase()

    monkeypatch.setattr(
        "src.retriever.VectorDatabase",
        lambda: database,
    )

    instance = DocumentRetriever()

    return instance, database


def test_rejects_empty_query(retriever):
    instance, _ = retriever

    with pytest.raises(ValueError):
        instance.retrieve("")


def test_rejects_whitespace_query(retriever):
    instance, _ = retriever

    with pytest.raises(ValueError):
        instance.retrieve("   ")


def test_rejects_non_positive_k(retriever):
    instance, _ = retriever

    with pytest.raises(ValueError):
        instance.retrieve("FFT filtering", k=0)


def test_rejects_empty_database(retriever):
    instance, database = retriever
    database.collection_count = 0

    with pytest.raises(RuntimeError):
        instance.retrieve("FFT filtering")


def test_rejects_irrelevant_question(retriever):
    instance, database = retriever
    database.distance = 0.35

    results = instance.retrieve(
        "What is the capital city of Zambia?"
    )

    assert results == []
    assert database.mmr_called is False


def test_accepts_relevant_question(retriever):
    instance, database = retriever

    results = instance.retrieve(
        "Explain FFT-based filtering."
    )

    assert len(results) == 1
    assert database.mmr_called is True


def test_accepts_distance_at_threshold(retriever):
    instance, database = retriever
    database.distance = instance.relevance_threshold

    results = instance.retrieve("FFT filtering")

    assert len(results) == 1
    assert database.mmr_called is True


def test_rejects_distance_above_threshold(retriever):
    instance, database = retriever
    database.distance = instance.relevance_threshold + 0.001

    results = instance.retrieve("Unrelated question")

    assert results == []
    assert database.mmr_called is False


def test_uses_standard_similarity_search(retriever):
    instance, database = retriever
    instance.search_type = "similarity"

    results = instance.retrieve("FFT filtering")

    assert len(results) == 1
    assert database.similarity_called is True
    assert database.mmr_called is False


def test_rejects_unsupported_retrieval_strategy(retriever):
    instance, _ = retriever
    instance.search_type = "unsupported"

    with pytest.raises(ValueError):
        instance.retrieve("FFT filtering")


def test_format_results(retriever):
    instance, database = retriever

    result = instance.format_results(database.documents)

    assert "test.pdf" in result
    assert "Page: 17" in result
    assert "FFT-based filtering procedure." in result


def test_format_empty_results(retriever):
    instance, _ = retriever

    result = instance.format_results([])

    assert result == "No relevant document passages were found."