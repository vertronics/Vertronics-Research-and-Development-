"""
Unit tests for the Retrieval-Augmented Generation QA chain.

Tests cover retrieval handling, context construction, answer generation,
abstention handling, source attribution and performance measurements.
"""

from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from src.qa_chain import QAChain


@pytest.fixture
def qa_chain():
    """Create a QAChain instance with mocked dependencies."""
    with (
        patch("src.qa_chain.DocumentRetriever"),
        patch("src.qa_chain.LocalLLM"),
    ):
        return QAChain()


@pytest.fixture
def sample_documents():
    """Provide representative retrieved documents."""
    return [
        Document(
            page_content="FFT filtering transforms a signal into the frequency domain.",
            metadata={"source": "signal_processing.pdf", "page": 17},
        ),
        Document(
            page_content="Unwanted frequency components are attenuated.",
            metadata={"source": "signal_processing.pdf", "page": 18},
        ),
        Document(
            page_content="The filtered signal is reconstructed using the inverse FFT.",
            metadata={"source": "signal_processing.pdf", "page": 19},
        ),
    ]


SUPPORTED_ANSWER = (
    "FFT filtering transforms a signal into the frequency domain, "
    "attenuates unwanted components and reconstructs the filtered "
    "signal using the inverse FFT."
)

ABSTENTION_ANSWER = (
    "I could not establish an answer from the provided documents."
)


def test_qa_chain_initialization(qa_chain):
    assert qa_chain.retriever is not None
    assert qa_chain.llm is not None


def test_build_context_with_documents(qa_chain, sample_documents):
    context = qa_chain._build_context(sample_documents)
    assert "signal_processing.pdf" in context
    assert "Page: 17" in context
    assert "Page: 18" in context
    assert "Page: 19" in context
    assert "frequency domain" in context


def test_build_context_with_empty_documents(qa_chain):
    assert qa_chain._build_context([]) == ""


def test_build_context_preserves_document_content(qa_chain, sample_documents):
    context = qa_chain._build_context(sample_documents)
    for document in sample_documents:
        assert document.page_content in context


def test_extract_sources_returns_unique_references(qa_chain, sample_documents):
    sources = qa_chain._extract_sources(sample_documents)
    assert len(sources) == 3
    assert sources[0] == {"source": "signal_processing.pdf", "page": 17}


def test_extract_sources_removes_duplicates(qa_chain):
    documents = [
        Document(
            page_content="First passage.",
            metadata={"source": "document.pdf", "page": 1},
        ),
        Document(
            page_content="Second passage.",
            metadata={"source": "document.pdf", "page": 1},
        ),
    ]
    assert len(qa_chain._extract_sources(documents)) == 1


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot determine this from the documents.",
        "There is insufficient information to answer.",
        "This cannot be established from the context.",
        "The answer is not available in the provided context.",
        "I am unable to determine the requested information.",
        "The documents do not contain this information.",
    ],
)
def test_detects_abstention_responses(qa_chain, answer):
    assert qa_chain._is_abstention(answer) is True


def test_does_not_misclassify_normal_answer(qa_chain):
    assert qa_chain._is_abstention(
        "FFT filtering removes unwanted frequency components."
    ) is False


def test_ask_rejects_empty_question(qa_chain):
    with pytest.raises(ValueError, match="Question must not be empty"):
        qa_chain.ask("")


def test_ask_rejects_whitespace_question(qa_chain):
    with pytest.raises(ValueError, match="Question must not be empty"):
        qa_chain.ask("   ")


def test_ask_abstains_when_no_documents_are_retrieved(qa_chain):
    qa_chain.retriever.retrieve.return_value = []
    result = qa_chain.ask("What is the capital city of Zambia?")
    assert "could not find relevant information" in result["answer"].lower()
    assert result["sources"] == []
    assert result["retrieved_chunks"] == 0
    qa_chain.llm.generate.assert_not_called()


def test_ask_passes_cleaned_question_to_retriever(qa_chain):
    qa_chain.retriever.retrieve.return_value = []
    qa_chain.ask("  Explain FFT filtering.  ")
    qa_chain.retriever.retrieve.assert_called_once_with("Explain FFT filtering.")


def test_ask_returns_question_in_result(qa_chain):
    qa_chain.retriever.retrieve.return_value = []
    result = qa_chain.ask("Explain FFT filtering.")
    assert result["question"] == "Explain FFT filtering."


def test_ask_generates_answer_and_attributes_sources(qa_chain, sample_documents):
    qa_chain.retriever.retrieve.return_value = sample_documents
    qa_chain.llm.generate.return_value = SUPPORTED_ANSWER

    result = qa_chain.ask("Explain FFT filtering.")

    assert result["answer"] == SUPPORTED_ANSWER
    assert result["retrieved_chunks"] == 3
    assert len(result["sources"]) == 3
    qa_chain.llm.generate.assert_called_once()


def test_ask_uses_only_one_llm_generation_call(qa_chain, sample_documents):
    qa_chain.retriever.retrieve.return_value = sample_documents
    qa_chain.llm.generate.return_value = SUPPORTED_ANSWER

    qa_chain.ask("Explain FFT filtering.")

    # A single generation call replaces the unreliable second validation call.
    qa_chain.llm.generate.assert_called_once()


def test_ask_does_not_attribute_sources_for_abstention(qa_chain, sample_documents):
    qa_chain.retriever.retrieve.return_value = sample_documents
    qa_chain.llm.generate.return_value = ABSTENTION_ANSWER

    result = qa_chain.ask("Explain an unsupported detail.")

    assert result["answer"] == QAChain.ABSTENTION_MESSAGE
    assert result["sources"] == []


def test_ask_returns_performance_timings(qa_chain, sample_documents):
    qa_chain.retriever.retrieve.return_value = sample_documents
    qa_chain.llm.generate.return_value = SUPPORTED_ANSWER

    result = qa_chain.ask("Explain FFT filtering.")

    expected_metrics = {
        "retrieval_seconds",
        "context_seconds",
        "llm_seconds",
        "total_seconds",
    }
    assert expected_metrics.issubset(result["timings"].keys())
    for value in result["timings"].values():
        assert value >= 0


def test_generation_time_is_recorded_as_llm_time(qa_chain, sample_documents):
    qa_chain.retriever.retrieve.return_value = sample_documents
    qa_chain.llm.generate.return_value = SUPPORTED_ANSWER

    result = qa_chain.ask("Explain FFT filtering.")

    assert result["timings"]["llm_seconds"] >= 0
