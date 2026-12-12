
"""
PDF document loading module for the hybrid RAG application.
"""

from pathlib import Path
from typing import List

from pypdf import PdfReader
from langchain_core.documents import Document

from config import DATA_INPUT_DIR


def load_pdf(file_path: str | Path) -> List[Document]:
    """
    Load a PDF and return its pages as LangChain Documents.

    Each document contains page text and metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(path))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    documents = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "page": page_number + 1,
                    "file_path": str(path.resolve()),
                },
            )
        )

    if not documents:
        raise ValueError(
            f"No extractable text found in PDF: {path.name}"
        )

    return documents


def load_pdfs_from_directory(
    directory: str | Path = DATA_INPUT_DIR,
) -> List[Document]:
    """
    Load all PDF files from a directory.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Input directory not found: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {directory}"
        )

    documents = []

    for pdf_file in pdf_files:
        documents.extend(load_pdf(pdf_file))

    return documents
