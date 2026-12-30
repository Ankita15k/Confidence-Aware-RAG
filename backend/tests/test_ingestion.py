import pytest

from backend.app.services.ingestion import extract_document


def test_extract_txt(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Hello RAG", encoding="utf-8")

    result = extract_document(file)

    assert result["file_type"] == "txt"
    assert result["full_text"] == "Hello RAG"
    assert result["page_count"] == 1
    assert result["is_empty"] is False


def test_extract_empty_txt(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    result = extract_document(file)

    assert result["is_empty"] is True
    assert result["full_text"] == ""


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_document("missing.txt")


def test_unsupported_file(tmp_path):
    file = tmp_path / "sample.docx"
    file.write_text("Unsupported format")

    with pytest.raises(ValueError):
        extract_document(file)


def test_extract_pdf(tmp_path):
    import pymupdf

    file = tmp_path / "sample.pdf"

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "PDF extraction test")
    doc.save(file)
    doc.close()

    result = extract_document(file)

    assert result["file_type"] == "pdf"
    assert "PDF extraction test" in result["full_text"]
    assert result["page_count"] == 1
    assert result["is_empty"] is False
