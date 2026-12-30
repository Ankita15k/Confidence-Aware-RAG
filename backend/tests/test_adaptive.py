import pytest

from backend.app.services import adaptive


def test_adaptive_retrieval_expands_top_k(monkeypatch):
    calls = []

    def mock_retrieve(query, store, top_k):
        calls.append(top_k)
        return [{"score": 0.2} for _ in range(top_k)]

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)

    result = adaptive.adaptive_retrieve(
        "Test query",
        None,
        initial_top_k=2,
        max_top_k=4,
    )

    assert calls == [2, 4]
    assert result["retrieval_info"]["final_top_k"] == 4
    assert result["retrieval_info"]["adaptive_retrieval_used"] is True


def test_high_confidence_stops_retrieval(monkeypatch):
    calls = []

    def mock_retrieve(query, store, top_k):
        calls.append(top_k)
        return [{"score": 0.95} for _ in range(top_k)]

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)

    result = adaptive.adaptive_retrieve(
        "Test query",
        None,
        initial_top_k=2,
        max_top_k=10,
    )

    assert calls == [2]
    assert result["retrieval_info"]["final_top_k"] == 2
    assert result["retrieval_info"]["adaptive_retrieval_used"] is False


def test_invalid_top_k():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve("Test", None, initial_top_k=0)


def test_invalid_max_top_k():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test", None, initial_top_k=5, max_top_k=3
        )


def test_invalid_confidence_threshold():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test", None, confidence_threshold=1.5
        )
