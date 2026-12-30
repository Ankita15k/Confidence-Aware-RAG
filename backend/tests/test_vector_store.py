import numpy as np
import pytest

from backend.app.services import vector_store
from backend.app.services.vector_store import VectorStore


def test_add_and_search():
    store = VectorStore(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)

    chunks = [
        {"text": "First document"},
        {"text": "Second document"},
    ]

    store.add(embeddings, chunks)

    results = store.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["metadata"]["text"] == "First document"
    assert results[0]["score"] == pytest.approx(1.0)


def test_empty_store():
    store = VectorStore(dimension=3)

    results = store.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    assert results == []


def test_dimension_mismatch():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add(
            np.array([[1.0, 0.0]], dtype=np.float32),
            [{"text": "Test"}],
        )


def test_chunk_count_mismatch():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            [],
        )


def test_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "INDEX_DIR", tmp_path)

    store = VectorStore(dimension=3)
    store.add(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        [{"text": "Persistent document"}],
    )

    store.save("test_index")
    loaded = VectorStore.load("test_index")

    results = loaded.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    assert len(results) == 1
    assert results[0]["metadata"]["text"] == "Persistent document"


def test_invalid_top_k():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            top_k=0,
        )
