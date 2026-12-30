import numpy as np
import pytest

from backend.app.services import retrieval
from backend.app.services.vector_store import VectorStore


def test_index_chunks(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0, 0.0]] * len(texts),
            dtype=np.float32,
        ),
    )

    store = VectorStore(dimension=3)
    chunks = [{"text": "RAG retrieval"}, {"text": "Vector search"}]

    count = retrieval.index_chunks(chunks, store)

    assert count == 2
    assert store.index.ntotal == 2


def test_retrieve_chunks(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "generate_embeddings",
        lambda texts: np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    store = VectorStore(dimension=3)
    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        [{"text": "Relevant document"}],
    )

    results = retrieval.retrieve_chunks("Find relevant information", store)

    assert len(results) == 1
    assert results[0]["metadata"]["text"] == "Relevant document"


def test_index_empty_chunks():
    store = VectorStore(dimension=3)

    assert retrieval.index_chunks([], store) == 0
    assert store.index.ntotal == 0


def test_empty_query():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        retrieval.retrieve_chunks("   ", store)


def test_invalid_top_k():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        retrieval.retrieve_chunks("Test query", store, top_k=0)
