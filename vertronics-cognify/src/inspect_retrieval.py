"""
Document retrieval module for the hybrid RAG application.

Supports MMR retrieval and standard similarity retrieval.
"""

from typing import List, Optional

from langchain_core.documents import Document

from config import (
    RETRIEVAL_SEARCH_TYPE,
    RETRIEVER_TOP_K,
    RETRIEVER_FETCH_K,
    RETRIEVER_MMR_LAMBDA,
)

from src.vector_database import VectorDatabase


class DocumentRetriever:
    """Retrieve relevant document chunks from ChromaDB."""

    def __init__(self):
        self.database = VectorDatabase()
        self.top_k = RETRIEVER_TOP_K
        self.search_type = RETRIEVAL_SEARCH_TYPE
        self.fetch_k = RETRIEVER_FETCH_K
        self.mmr_lambda = RETRIEVER_MMR_LAMBDA

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> List[Document]:

        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        number_of_results = k if k is not None else self.top_k

        if number_of_results <= 0:
            raise ValueError("Number of results must be positive.")

        collection_count = self.database.get_collection_count()

        if collection_count == 0:
            raise RuntimeError(
                "The vector database is empty. "
                "Ingest documents before performing retrieval."
            )

        if self.search_type == "mmr":
            return self.database.mmr_search(
                query=query.strip(),
                k=number_of_results,
                fetch_k=max(self.fetch_k, number_of_results),
                lambda_mult=self.mmr_lambda,
            )

        if self.search_type == "similarity":
            return self.database.similarity_search(
                query=query.strip(),
                k=number_of_results,
            )

        raise ValueError(
            f"Unsupported retrieval strategy: {self.search_type}"
        )

    def format_results(
        self,
        documents: List[Document],
    ) -> str:

        if not documents:
            return "No relevant document passages were found."

        formatted_passages = []

        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "Unknown")
            page = document.metadata.get("page", "Unknown")

            passage = (
                f"[Passage {index}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content:\n{document.page_content.strip()}"
            )

            formatted_passages.append(passage)

        return "\n\n".join(formatted_passages)