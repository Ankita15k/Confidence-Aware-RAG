import pytest
from fastapi.testclient import TestClient

from backend.app.api import routes_documents, routes_experiments, routes_query
from backend.app.main import app
from backend.app.services import database, index_manager


@pytest.fixture
def api_client(tmp_path, monkeypatch):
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
    index_manager.set_active_store(None)

    return TestClient(app)


def test_api_health(api_client):
    res = api_client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_documents_crud_and_index_rebuild(api_client, monkeypatch):
    # Initially empty
    res = api_client.get("/api/documents")
    assert res.status_code == 200
    assert res.json()["count"] == 0

    # Upload a document
    upload_res = api_client.post(
        "/api/documents/upload",
        files={"file": ("sample.txt", b"Confidence-Aware RAG evaluates evidence.", "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["document"]["document_id"]

    # List contains uploaded doc
    list_res = api_client.get("/api/documents")
    assert list_res.status_code == 200
    assert list_res.json()["count"] == 1
    assert list_res.json()["documents"][0]["document_id"] == doc_id

    # Mock rebuild so unit test avoids downloading sentence-transformers model
    monkeypatch.setattr(
        routes_documents,
        "rebuild_index_from_db",
        lambda **kwargs: {
            "index_name": kwargs.get("index_name", "rag_index"),
            "indexed_chunks": 1,
            "document_ids": kwargs.get("document_ids"),
        },
    )

    idx_res = api_client.post("/api/documents/index", json={"index_name": "rag_index"})
    assert idx_res.status_code == 200
    assert idx_res.json()["status"] == "indexed"
    assert idx_res.json()["indexed_chunks"] == 1

    # Delete removes doc and triggers index rebuild
    del_res = api_client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    assert api_client.get(f"/api/documents/{doc_id}").status_code == 404
    assert api_client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_query_traditional_and_abstention(api_client, monkeypatch):
    monkeypatch.setattr(
        routes_query,
        "traditional_retrieve",
        lambda query, store, top_k: {
            "query": query,
            "strategy": "traditional",
            "results": [
                {
                    "score": 0.91,
                    "metadata": {
                        "document_id": "doc1",
                        "document_name": "guide.pdf",
                        "page_number": 2,
                        "chunk_id": "doc1_c1",
                        "text": "FAISS provides vector similarity search.",
                    },
                }
            ],
            "abstained": False,
            "evidence_status": "sufficient",
            "retrieval_info": {"top_k": top_k, "retrieved_count": 1},
        },
    )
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

    res = api_client.post(
        "/api/query",
        json={
            "question": "What does FAISS provide?",
            "strategy": "traditional",
            "top_k": 5,
            "include_debug": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["strategy"] == "traditional"
    assert body["abstained"] is False
    assert body["evidence_status"] == "sufficient"
    assert body["citations"]["citations_valid"] is True
    assert len(body["sources"]) == 1
    assert body["sources"][0]["chunk_id"] == "doc1_c1"
    assert "retrieval" in body["timings_ms"]
    assert body["debug"] is not None

    # Test confidence_aware abstention skips generation
    monkeypatch.setattr(
        routes_query,
        "confidence_aware_retrieve",
        lambda **kwargs: {
            "query": kwargs["query"],
            "strategy": "confidence_aware",
            "results": [],
            "abstained": True,
            "evidence_status": "insufficient",
            "decision_reason": "Confidence below threshold.",
            "confidence": {"confidence_score": 0.25, "confidence_level": "low"},
            "retrieval_rounds": 2,
            "retrieval_info": {"final_top_k": 10},
        },
    )

    abs_res = api_client.post(
        "/api/query",
        json={"question": "Unanswerable question?", "strategy": "confidence_aware"},
    )
    assert abs_res.status_code == 200
    abs_body = abs_res.json()
    assert abs_body["abstained"] is True
    assert abs_body["evidence_status"] == "insufficient"
    assert abs_body["retrieval_rounds"] == 2
    assert abs_body["timings_ms"]["generation"] == 0.0


def test_query_validation_errors(api_client):
    assert api_client.post("/api/query", json={"question": "   "}).status_code == 400
    assert (
        api_client.post(
            "/api/query",
            json={
                "question": "Test?",
                "strategy": "confidence_aware",
                "top_k": 10,
                "max_top_k": 5,
            },
        ).status_code
        == 400
    )
    assert (
        api_client.post(
            "/api/query",
            json={"question": "Test?", "strategy": "unknown"},
        ).status_code
        == 422
    )


def test_experiments_lifecycle(api_client, tmp_path, monkeypatch):
    dataset = tmp_path / "dummy.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    config = tmp_path / "cfg.yaml"
    config.write_text("initial_top_k: 5\n", encoding="utf-8")

    monkeypatch.setattr(
        routes_experiments,
        "run_evaluation",
        lambda **kwargs: {
            "indexed_evidence_count": 5,
            "evaluation_records": 2,
            "summaries": {
                "traditional": {"precision@5": 0.4, "abstention_rate": 0.0}
            },
            "run_dir": str(tmp_path / "run_001"),
        },
    )

    assert api_client.get("/api/experiments").json()["count"] == 0
    assert api_client.get("/api/experiments/missing").status_code == 404

    run_res = api_client.post(
        "/api/experiments/run",
        json={
            "experiment_name": "smoke test",
            "limit": 2,
            "dataset_path": str(dataset),
            "config_path": str(config),
        },
    )
    assert run_res.status_code == 200
    exp_id = run_res.json()["experiment_id"]
    assert run_res.json()["status"] == "completed"

    list_res = api_client.get("/api/experiments")
    assert list_res.json()["count"] == 1

    get_res = api_client.get(f"/api/experiments/{exp_id}")
    assert get_res.status_code == 200
    assert get_res.json()["metrics"]["traditional"]["precision@5"] == pytest.approx(0.4)
