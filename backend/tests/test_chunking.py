import pytest

from backend.app.services.chunking import normalize_text, chunk_document


def test_normalize_text():
    text = "Hello   world\r\n\r\n\r\nRAG"
    result = normalize_text(text)

    assert result == "Hello world\n\nRAG"


def test_chunk_size_and_overlap():
    document = {
        "document_name": "sample.txt",
        "pages": [
            {
                "page_number": 1,
                "text": " ".join(f"word{i}" for i in range(1000)),
            }
        ],
    }

    chunks = chunk_document(
        document,
        chunk_size=500,
        chunk_overlap=80,
    )

    assert len(chunks) == 3
    assert chunks[0]["word_count"] == 500
    assert chunks[1]["word_count"] == 500
    assert chunks[2]["word_count"] == 160

    # Verify overlap.
    assert chunks[0]["text"].split()[-80:] == (
        chunks[1]["text"].split()[:80]
    )


def test_page_metadata_preserved():
    document = {
        "document_name": "sample.pdf",
        "pages": [
            {"page_number": 1, "text": "First page content"},
            {"page_number": 2, "text": "Second page content"},
        ],
    }

    chunks = chunk_document(document, 500, 80)

    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_document({"document_name": "test.txt", "pages": []}, 0, 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_document({"document_name": "test.txt", "pages": []}, 100, 100)
