"""
Central configuration for the hybrid RAG application.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_INPUT_DIR = PROJECT_ROOT / "data" / "input"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
LOGS_DIR = PROJECT_ROOT / "logs"


# Load environment variables from the project root.
load_dotenv(PROJECT_ROOT / ".env")


# ==================================================
# GOOGLE GEMINI CONFIGURATION
# ==================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)

EMBEDDING_DIMENSIONS = 768


# ==================================================
# OLLAMA CONFIGURATION
# ==================================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:1b",
)


# ==================================================
# DOCUMENT PROCESSING CONFIGURATION
# ==================================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# ==================================================
# RETRIEVAL CONFIGURATION
# ==================================================

# Retrieval strategy: "similarity" or "mmr".
RETRIEVAL_SEARCH_TYPE = "mmr"

# Number of final document chunks returned.
RETRIEVER_TOP_K = 6

# Number of candidate chunks considered by MMR.
RETRIEVER_FETCH_K = 18

# Relevance/diversity balance.
# 1.0 = maximum relevance emphasis.
# 0.0 = maximum diversity emphasis.
RETRIEVER_MMR_LAMBDA = 0.7

# Initial ChromaDB L2 distance threshold.
# Lower distances indicate greater vector similarity.
# This value requires further empirical calibration.
RELEVANCE_DISTANCE_THRESHOLD = 0.25


# ==================================================
# CHROMADB CONFIGURATION
# ==================================================

CHROMA_COLLECTION_NAME = "vertex_rag_documents"


# ==================================================
# CONFIGURATION VALIDATION
# ==================================================

def validate_config():
    """
    Validate essential application configuration.

    Raises:
        ValueError: If a required setting is invalid.

    Returns:
        bool: True when configuration is valid.
    """

    # Gemini configuration
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    if not GEMINI_EMBEDDING_MODEL:
        raise ValueError(
            "GEMINI_EMBEDDING_MODEL must not be empty."
        )

    if EMBEDDING_DIMENSIONS <= 0:
        raise ValueError(
            "EMBEDDING_DIMENSIONS must be positive."
        )

    # Ollama configuration
    if not OLLAMA_BASE_URL:
        raise ValueError(
            "OLLAMA_BASE_URL must not be empty."
        )

    if not OLLAMA_MODEL:
        raise ValueError(
            "OLLAMA_MODEL must not be empty."
        )

    # Document processing configuration
    if CHUNK_SIZE <= 0:
        raise ValueError(
            "CHUNK_SIZE must be positive."
        )

    if CHUNK_OVERLAP < 0:
        raise ValueError(
            "CHUNK_OVERLAP cannot be negative."
        )

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    # Retrieval configuration
    if RETRIEVER_TOP_K <= 0:
        raise ValueError(
            "RETRIEVER_TOP_K must be positive."
        )

    if RETRIEVER_FETCH_K < RETRIEVER_TOP_K:
        raise ValueError(
            "RETRIEVER_FETCH_K must be greater than or equal "
            "to RETRIEVER_TOP_K."
        )

    if not 0.0 <= RETRIEVER_MMR_LAMBDA <= 1.0:
        raise ValueError(
            "RETRIEVER_MMR_LAMBDA must be between 0.0 and 1.0."
        )

    if RETRIEVAL_SEARCH_TYPE not in {"similarity", "mmr"}:
        raise ValueError(
            "RETRIEVAL_SEARCH_TYPE must be 'similarity' or 'mmr'."
        )

    if RELEVANCE_DISTANCE_THRESHOLD < 0:
        raise ValueError(
            "RELEVANCE_DISTANCE_THRESHOLD cannot be negative."
        )

    # ChromaDB configuration
    if not CHROMA_COLLECTION_NAME:
        raise ValueError(
            "CHROMA_COLLECTION_NAME must not be empty."
        )

    return True