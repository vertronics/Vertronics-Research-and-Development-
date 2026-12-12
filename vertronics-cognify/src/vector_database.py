"""
Persistent ChromaDB vector database integration.

Stores LangChain documents and their Gemini embeddings
in a local persistent ChromaDB collection.

Supports:
1. Standard similarity search.
2. Similarity search with distance scores.
3. Maximal Marginal Relevance (MMR) search.
"""

from typing import List, Tuple

from langchain_core.documents import Document
from langchain_chroma import Chroma

from config import (
    VECTOR_STORE_DIR,
    CHROMA_COLLECTION_NAME,
)

from src.embeddings import GeminiEmbeddings


class VectorDatabase:
    """Manage persistent document vectors using ChromaDB."""

    def __init__(self):
        self.embedding_function = GeminiEmbeddings()

        self.vector_store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self.embedding_function,
            persist_directory=str(VECTOR_STORE_DIR),
        )

    def add_documents(
        self,
        documents: List[Document],
    ) -> List[str]:
        """Generate embeddings and store documents in ChromaDB."""

        if not documents:
            raise ValueError("No documents provided for storage.")

        for document in documents:
            if not document.page_content.strip():
                raise ValueError(
                    "Cannot store documents with empty content."
                )

        document_ids = self.vector_store.add_documents(
            documents=documents
        )

        return document_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
    ) -> List[Document]:
        """Retrieve the most relevant document chunks."""

        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        return self.vector_store.similarity_search(
            query=query.strip(),
            k=k,
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve document chunks together with their ChromaDB
        distance scores.

        Lower distance values indicate closer vector similarity.

        Args:
            query: User's natural-language question.
            k: Maximum number of results.

        Returns:
            A list of (Document, distance) tuples.
        """

        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        results = self.vector_store.similarity_search_with_score(
            query=query.strip(),
            k=k,
        )

        return [
            (document, float(distance))
            for document, distance in results
        ]

    def mmr_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 12,
        lambda_mult: float = 0.7,
    ) -> List[Document]:
        """
        Retrieve relevant and diverse document chunks using MMR.

        Args:
            query: User's natural-language question.
            k: Number of final documents to retrieve.
            fetch_k: Number of candidate documents considered.
            lambda_mult: Relevance/diversity balance (0.0 to 1.0).

        Returns:
            A list of relevant and diverse LangChain documents.
        """

        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if fetch_k < k:
            raise ValueError(
                "fetch_k must be greater than or equal to k."
            )

        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError(
                "lambda_mult must be between 0.0 and 1.0."
            )

        return self.vector_store.max_marginal_relevance_search(
            query=query.strip(),
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
        )

    def get_collection_count(self) -> int:
        """Return the number of stored document chunks."""

        return self.vector_store._collection.count()

    def clear_collection(self) -> None:
        """Delete all vectors from the current collection."""

        self.vector_store.delete_collection()

        self.vector_store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self.embedding_function,
            persist_directory=str(VECTOR_STORE_DIR),
        )