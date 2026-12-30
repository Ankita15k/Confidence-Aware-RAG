import pymupdf
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api import routes_documents


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_documents, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        routes_documents,
        "ensure_upload_directory",
        lambda: tmp_path.mkdir(parents=True, exist_ok=True),
    )

    return TestClient(app)


def test_upload_txt(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("test.txt", b"Confidence-Aware RAG test document.", "text/plain")},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["document"]["original_filename"] == "test.txt"
    assert data["processing_report"]["status"] == "success"
    assert data["processing_report"]["total_chunks"] > 0


def test_upload_pdf(client):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Confidence-Aware RAG PDF test.")
    pdf_content = document.tobytes()
    document.close()

    response = client.post(
        "/documents/upload",
        files={"file": ("test.pdf", pdf_content, "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["processing_report"]["status"] == "success"


def test_reject_unsupported_file(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("test.docx", b"sample", "application/octet-stream")},
    )

    assert response.status_code == 400


def test_reject_empty_file(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400


def test_reject_oversized_file(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("large.txt", b"x" * (10 * 1024 * 1024 + 1), "text/plain")},
    )

    assert response.status_code == 413
