import pytest

from backend.app.services import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    monkeypatch.setattr(
        database, "DATABASE_DIR", tmp_path
    )
    monkeypatch.setattr(
        database, "DATABASE_PATH", tmp_path / "test.db"
    )

    database.initialize_database()


def test_save_and_get_document(test_db):
    database.save_document(
        document_id="doc_001",
        original_filename="test.txt",
        stored_filename="stored.txt",
        file_type="txt",
        page_count=1,
        chunks=[
            {
                "chunk_id": "chunk_001",
                "page_number": 1,
                "text": "Test document content.",
                "word_count": 3,
                "start_word": 0,
                "end_word": 3,
            }
        ],
    )

    document = database.get_document("doc_001")

    assert document is not None
    assert document["original_filename"] == "test.txt"
    assert document["total_chunks"] == 1


def test_get_document_chunks(test_db):
    database.save_document(
        document_id="doc_002",
        original_filename="sample.txt",
        stored_filename="sample.txt",
        file_type="txt",
        page_count=1,
        chunks=[
            {
                "chunk_id": "chunk_002",
                "page_number": 1,
                "text": "Persistent chunk content.",
                "word_count": 3,
                "start_word": 0,
                "end_word": 3,
            }
        ],
    )

    chunks = database.get_document_chunks("doc_002")

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Persistent chunk content."


def test_missing_document(test_db):
    assert database.get_document("missing") is None
    assert database.get_document_chunks("missing") == []
