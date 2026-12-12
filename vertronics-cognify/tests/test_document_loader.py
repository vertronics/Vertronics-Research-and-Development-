from pathlib import Path
from unittest.mock import patch

import pytest

from langchain_core.documents import Document

from src import document_loader


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakePdfReader:
    def __init__(self, file_path):
        self.is_encrypted = False
        self.pages = [
            FakePage("First page content"),
            FakePage("Second page content"),
        ]


def test_load_pdf_returns_documents(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    with patch.object(document_loader, "PdfReader", FakePdfReader):
        documents = document_loader.load_pdf(pdf_path)

    assert len(documents) == 2
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "First page content"
    assert documents[1].page_content == "Second page content"


def test_load_pdf_preserves_page_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    with patch.object(document_loader, "PdfReader", FakePdfReader):
        documents = document_loader.load_pdf(pdf_path)

    assert documents[0].metadata["source"] == "sample.pdf"
    assert documents[0].metadata["page"] == 1
    assert documents[1].metadata["page"] == 2
    assert "file_path" in documents[0].metadata


def test_load_pdf_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        document_loader.load_pdf(missing_file)


def test_load_pdf_rejects_non_pdf_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.touch()

    with pytest.raises(ValueError, match="Only PDF files"):
        document_loader.load_pdf(file_path)


def test_load_pdf_rejects_encrypted_pdf(tmp_path):
    pdf_path = tmp_path / "encrypted.pdf"
    pdf_path.touch()

    class EncryptedPdfReader:
        is_encrypted = True
        pages = []

        def __init__(self, file_path):
            pass

    with patch.object(
        document_loader,
        "PdfReader",
        EncryptedPdfReader,
    ):
        with pytest.raises(ValueError, match="Encrypted PDFs"):
            document_loader.load_pdf(pdf_path)


def test_load_pdf_skips_empty_pages(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    class EmptyPagePdfReader:
        is_encrypted = False
        pages = [
            FakePage("Valid content"),
            FakePage("   "),
            FakePage(None),
        ]

        def __init__(self, file_path):
            pass

    with patch.object(
        document_loader,
        "PdfReader",
        EmptyPagePdfReader,
    ):
        documents = document_loader.load_pdf(pdf_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Valid content"
    assert documents[0].metadata["page"] == 1


def test_load_pdf_rejects_pdf_without_extractable_text(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.touch()

    class EmptyPdfReader:
        is_encrypted = False
        pages = [FakePage(""), FakePage("   ")]

        def __init__(self, file_path):
            pass

    with patch.object(
        document_loader,
        "PdfReader",
        EmptyPdfReader,
    ):
        with pytest.raises(ValueError, match="No extractable text"):
            document_loader.load_pdf(pdf_path)


def test_load_pdfs_from_directory_loads_all_pdfs(tmp_path):
    first_pdf = tmp_path / "first.pdf"
    second_pdf = tmp_path / "second.pdf"

    first_pdf.touch()
    second_pdf.touch()

    def fake_load_pdf(path):
        return [
            Document(
                page_content=f"Content from {Path(path).name}",
                metadata={"source": Path(path).name, "page": 1},
            )
        ]

    with patch.object(
        document_loader,
        "load_pdf",
        side_effect=fake_load_pdf,
    ):
        documents = document_loader.load_pdfs_from_directory(tmp_path)

    assert len(documents) == 2
    assert documents[0].metadata["source"] == "first.pdf"
    assert documents[1].metadata["source"] == "second.pdf"


def test_load_pdfs_from_directory_rejects_missing_directory(tmp_path):
    missing_directory = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        document_loader.load_pdfs_from_directory(missing_directory)


def test_load_pdfs_from_directory_rejects_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="No PDF files"):
        document_loader.load_pdfs_from_directory(tmp_path)