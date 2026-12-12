
"""
Gemini embedding integration for the hybrid RAG application.

Uses Google's official GenAI SDK and implements LangChain's
Embeddings interface.

Features:
- Separate document and query embedding task types.
- 768-dimensional embeddings.
- Document batching to control request size.
- Bounded retries for temporary API failures.
"""

import random
import time
from typing import List

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

from config import (
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
)


class GeminiEmbeddings:
    """Generate document and query embeddings using Gemini."""

    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing. Check your .env file."
            )

        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_EMBEDDING_MODEL
        self.dimensions = EMBEDDING_DIMENSIONS

        self.batch_size = 50
        self.max_attempts = 5
        self.initial_retry_delay = 5
        self.max_retry_delay = 60

    def _embed_with_retry(self, texts: List[str], task_type: str):
        """
        Submit an embedding request with bounded retries.

        Retries temporary rate-limit, server, and connection errors.
        Permanent client errors are raised immediately.
        """

        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )

            except ClientError as error:
                # HTTP 429 indicates rate limiting or quota exhaustion.
                if error.code != 429:
                    raise

                if attempt == self.max_attempts:
                    raise

                delay = min(
                    self.initial_retry_delay * (2 ** (attempt - 1)),
                    self.max_retry_delay,
                )

                delay += random.uniform(0, 1)

                print(
                    f"Gemini rate limit reached. "
                    f"Retrying in {delay:.1f} seconds "
                    f"(attempt {attempt}/{self.max_attempts})."
                )

                time.sleep(delay)

            except ServerError:
                if attempt == self.max_attempts:
                    raise

                delay = min(
                    self.initial_retry_delay * (2 ** (attempt - 1)),
                    self.max_retry_delay,
                )

                delay += random.uniform(0, 1)

                print(
                    f"Gemini server error. "
                    f"Retrying in {delay:.1f} seconds "
                    f"(attempt {attempt}/{self.max_attempts})."
                )

                time.sleep(delay)

        raise RuntimeError("Gemini embedding retries exhausted.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for document chunks in batches.
        """

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Document texts must not contain empty strings."
            )

        all_embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            response = self._embed_with_retry(
                texts=batch,
                task_type="RETRIEVAL_DOCUMENT",
            )

            if not response.embeddings:
                raise RuntimeError(
                    f"Gemini returned no embeddings for batch "
                    f"starting at index {start}."
                )

            batch_embeddings = [
                item.values for item in response.embeddings
            ]

            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    "Gemini returned an unexpected number "
                    "of embeddings."
                )

            if any(
                len(vector) != self.dimensions
                for vector in batch_embeddings
            ):
                raise RuntimeError(
                    "Gemini returned an unexpected "
                    "embedding dimension."
                )

            all_embeddings.extend(batch_embeddings)

            print(
                f"Embedded {len(all_embeddings)} "
                f"of {len(texts)} documents."
            )

        if len(all_embeddings) != len(texts):
            raise RuntimeError(
                "Total embedding count does not match "
                "the number of input documents."
            )

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        Generate an embedding for a user query.
        """

        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")

        response = self._embed_with_retry(
            texts=text,
            task_type="RETRIEVAL_QUERY",
        )

        if not response.embeddings:
            raise RuntimeError(
                "Gemini returned no query embedding."
            )

        embedding = response.embeddings[0].values

        if len(embedding) != self.dimensions:
            raise RuntimeError(
                "Gemini returned an unexpected query dimension."
            )

        return embedding
