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


def test_abstains_when_confidence_remains_below_threshold_at_max_k(monkeypatch):
    def mock_retrieve(query, store, top_k):
        return [
            {"score": 0.2, "metadata": {"chunk_id": f"c{i}"}}
            for i in range(top_k)
        ]

    def mock_confidence(**kwargs):
        return {
            "confidence_score": 0.35,
            "confidence_level": "low",
            "components": {"evidence_relevance": 0.3, "evidence_coverage": 0.2},
            "weights": {},
            "stability_available": False,
        }

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)
    monkeypatch.setattr(adaptive, "calculate_confidence", mock_confidence)

    result = adaptive.adaptive_retrieve(
        "Hard question",
        None,
        required_facets=["facet 1"],
        initial_top_k=2,
        max_top_k=4,
        confidence_threshold=0.65,
    )

    assert result["abstained"] is True
    assert result["evidence_status"] == "insufficient"
    assert result["retrieval_rounds"] == 2
    assert "below threshold" in result["decision_reason"].lower()


def test_stops_when_expansion_returns_no_new_unique_items(monkeypatch):
    def mock_retrieve(query, store, top_k):
        return [
            {"score": 0.3, "metadata": {"chunk_id": "c1"}},
            {"score": 0.25, "metadata": {"chunk_id": "c2"}},
        ]

    def mock_confidence(**kwargs):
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
        "Duplicate pool",
        None,
        required_facets=["facet"],
        initial_top_k=2,
        max_top_k=8,
        confidence_threshold=0.65,
    )

    assert result["abstained"] is True
    assert result["retrieval_info"]["stopped_no_new_items"] is True
    assert result["retrieval_rounds"] == 2


def test_low_coverage_blocks_acceptance_even_with_high_overall(monkeypatch):
    def mock_retrieve(query, store, top_k):
        return [{"score": 0.9, "metadata": {"chunk_id": f"c{i}"}} for i in range(top_k)]

    def mock_confidence(**kwargs):
        return {
            "confidence_score": 0.80,
            "confidence_level": "high",
            "components": {"evidence_relevance": 0.85, "evidence_coverage": 0.20},
            "weights": {},
            "stability_available": False,
        }

    monkeypatch.setattr(adaptive, "retrieve_chunks", mock_retrieve)
    monkeypatch.setattr(adaptive, "calculate_confidence", mock_confidence)

    result = adaptive.adaptive_retrieve(
        "Multi-part query",
        None,
        required_facets=["part A", "part B"],
        initial_top_k=2,
        max_top_k=2,
        confidence_threshold=0.65,
        min_coverage=0.50,
    )

    assert result["abstained"] is True
    assert result["evidence_status"] == "insufficient"
    assert "coverage" in result["decision_reason"].lower()