"""
Phase 14 — End-to-End Integration, Security & Reproducibility Tests.

Uses isolated temporary storage and deterministic embedding/generation stubs so
the full pipeline runs fast and reproducibly without network downloads.
"""

import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.api import routes_documents, routes_query
from backend.app.main import app
from backend.app.services import adaptive, database, index_manager, retrieval


def _deterministic_embed(texts: list[str]) -> np.ndarray:
    """Simple bag-of-hash 384-dim normalized embedding for offline integration tests."""
    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for token in text.lower().split():
            cleaned = "".join(ch for ch in token if ch.isalnum())
            if not cleaned:
                continue
            slot = sum(ord(ch) for ch in cleaned) % 384
            vectors[row_idx, slot] += 1.0
        norm = np.linalg.norm(vectors[row_idx])
        if norm > 0:
            vectors[row_idx] /= norm
    return vectors


@pytest.fixture
def env_client(tmp_path, monkeypatch):
    db_dir = tmp_path / "db"
    upload_dir = tmp_path / "uploads"
    index_dir = tmp_path / "indexes"

    monkeypatch.setattr(database, "DATABASE_DIR", db_dir)
    monkeypatch.setattr(database, "DATABASE_PATH", db_dir / "rag.db")
    database.initialize_database()

    monkeypatch.setattr(routes_documents, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(
        routes_documents,
        "ensure_upload_directory",
        lambda: upload_dir.mkdir(parents=True, exist_ok=True),
    )
    monkeypatch.setattr(index_manager, "INDEX_DIR", index_dir)
    monkeypatch.setattr(
        "backend.app.services.vector_store.INDEX_DIR",
        index_dir,
    )
    index_manager.set_active_store(None)

    # Swap embedding generator with deterministic offline vectors
    monkeypatch.setattr(retrieval, "generate_embeddings", _deterministic_embed)

    return TestClient(app), index_dir


def test_e2e_upload_index_query_delete_removes_content(env_client, monkeypatch):
    client, index_dir = env_client

    # 1. Upload two distinct TXT documents
    doc1 = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "faiss_guide.txt",
                b"FAISS enables fast vector similarity search for embeddings.",
                "text/plain",
            )
        },
    )
    doc2 = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "quantum_notes.txt",
                b"Quantum entanglement links particles across distance.",
                "text/plain",
            )
        },
    )
    assert doc1.status_code == 200
    assert doc2.status_code == 200
    doc1_id = doc1.json()["document"]["document_id"]
    doc2_id = doc2.json()["document"]["document_id"]

    # 2. Rebuild FAISS index and verify manifest persistence
    idx_res = client.post("/api/documents/index", json={"index_name": "rag_index"})
    assert idx_res.status_code == 200
    assert idx_res.json()["indexed_chunks"] == 2
    assert len(idx_res.json()["corpus_checksum_sha256"]) == 64

    manifest_path = index_dir / "rag_index.manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["vector_count"] == 2
    assert set(manifest["document_ids"]) == {doc1_id, doc2_id}

    # 3. Query retrieves the matching document and returns validated citations
    monkeypatch.setattr(
        routes_query,
        "generate_answer",
        lambda query, results: {
            "answer": "FAISS provides vector similarity search. [Source 1]",
            "abstained": False,
            "sources": [],
            "cited_source_ids": [1],
            "invalid_citations": [],
            "citations_valid": True,
        },
    )

    q_res = client.post(
        "/api/query",
        json={
            "question": "FAISS vector similarity search",
            "strategy": "traditional",
            "top_k": 1,
        },
    )
    assert q_res.status_code == 200
    body = q_res.json()
    assert body["abstained"] is False
    assert body["sources"][0]["document_id"] == doc1_id
    assert body["citations"]["citations_valid"] is True

    # 4. Delete doc1 -> index rebuilds -> doc1 can no longer be retrieved (FR-20)
    del_res = client.delete(f"/api/documents/{doc1_id}")
    assert del_res.status_code == 200
    assert del_res.json()["index"]["indexed_chunks"] == 1

    q_after = client.post(
        "/api/query",
        json={
            "question": "FAISS vector similarity search",
            "strategy": "traditional",
            "top_k": 5,
        },
    )
    assert q_after.status_code == 200
    returned_doc_ids = {s["document_id"] for s in q_after.json()["sources"]}
    assert doc1_id not in returned_doc_ids
    assert doc2_id in returned_doc_ids


def test_e2e_adaptive_expansion_and_abstention_skips_llm(env_client, monkeypatch):
    client, _ = env_client
    client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"Sample evidence chunk about neural retrieval.", "text/plain")},
    )
    client.post("/api/documents/index", json={"index_name": "rag_index"})

    gen_called = {"count": 0}

    def fail_if_called(query, results):
        gen_called["count"] += 1
        raise AssertionError("LLM generation must not run when abstaining.")

    monkeypatch.setattr(routes_query, "generate_answer", fail_if_called)
    monkeypatch.setattr(
        adaptive,
        "calculate_confidence",
        lambda **kwargs: {
            "confidence_score": 0.22,
            "confidence_level": "low",
            "components": {
                "semantic_similarity": 0.25,
                "evidence_relevance": 0.20,
                "evidence_agreement": 0.20,
                "evidence_coverage": 0.20,
            },
            "weights": {},
            "stability_available": False,
        },
    )

    res = client.post(
        "/api/query",
        json={
            "question": "Completely unrelated unanswerable topic?",
            "strategy": "confidence_aware",
            "top_k": 1,
            "max_top_k": 4,
            "confidence_threshold": 0.65,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["abstained"] is True
    assert body["evidence_status"] == "insufficient"
    assert gen_called["count"] == 0
    assert body["timings_ms"]["generation"] == 0.0


def test_security_path_traversal_and_corrupt_pdf(env_client):
    client, _ = env_client

    # Filename with traversal sequence must be sanitized to basename
    traversal = client.post(
        "/api/documents/upload",
        files={"file": ("../../etc/safe_note.txt", b"Safe content only.", "text/plain")},
    )
    assert traversal.status_code == 200
    assert traversal.json()["document"]["original_filename"] == "safe_note.txt"

    # Corrupt PDF payload must fail cleanly (not return 200)
    corrupt_pdf = client.post(
        "/api/documents/upload",
        files={"file": ("broken.pdf", b"not-actually-a-pdf", "application/pdf")},
    )
    assert corrupt_pdf.status_code in {400, 500}
