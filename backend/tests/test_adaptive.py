import pytest

from backend.app.services import adaptive


def test_adaptive_retrieval_expands_top_k(monkeypatch):
    calls = []

    def mock_retrieve(query, store, top_k):
        calls.append(top_k)
        return [{"score": 0.2} for _ in range(top_k)]

    confidence_calls = []

    def mock_confidence(**kwargs):
        confidence_calls.append(kwargs["top_k"])

        return {
            "confidence_score": 0.3,
            "confidence_level": "low",
            "components": {},
            "weights": {},
            "stability_available": False,
        }

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)
    monkeypatch.setattr(adaptive, "calculate_confidence", mock_confidence)

    result = adaptive.adaptive_retrieve(
        "Test query",
        None,
        required_facets=["test facet"],
        initial_top_k=2,
        max_top_k=4,
    )

    assert calls == [2, 4]
    assert confidence_calls == [2, 4]
    assert result["retrieval_info"]["final_top_k"] == 4
    assert result["retrieval_info"]["adaptive_retrieval_used"] is True


def test_high_confidence_stops_retrieval(monkeypatch):
    calls = []

    def mock_retrieve(query, store, top_k):
        calls.append(top_k)
        return [{"score": 0.95} for _ in range(top_k)]

    def mock_confidence(**kwargs):
        return {
            "confidence_score": 0.9,
            "confidence_level": "high",
            "components": {},
            "weights": {},
            "stability_available": False,
        }

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)
    monkeypatch.setattr(adaptive, "calculate_confidence", mock_confidence)

    result = adaptive.adaptive_retrieve(
        "Test query",
        None,
        required_facets=["test facet"],
        initial_top_k=2,
        max_top_k=10,
    )

    assert calls == [2]
    assert result["retrieval_info"]["final_top_k"] == 2
    assert result["retrieval_info"]["adaptive_retrieval_used"] is False


def test_invalid_top_k():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test", None, required_facets=["test"], initial_top_k=0
        )


def test_invalid_max_top_k():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test",
            None,
            required_facets=["test"],
            initial_top_k=5,
            max_top_k=3,
        )


def test_invalid_confidence_threshold():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test",
            None,
            required_facets=["test"],
            confidence_threshold=1.5,
        )


def test_missing_required_facets():
    with pytest.raises(ValueError):
        adaptive.adaptive_retrieve(
            "Test", None, required_facets=[]
        )