import pytest

from backend.app.services import confidence


def mock_components(monkeypatch, values):
    monkeypatch.setattr(
        confidence,
        "calculate_semantic_similarity",
        lambda results: values["semantic_similarity"],
    )

    monkeypatch.setattr(
        confidence,
        "calculate_evidence_relevance",
        lambda query, results: values["evidence_relevance"],
    )

    monkeypatch.setattr(
        confidence,
        "calculate_evidence_agreement",
        lambda results: values["evidence_agreement"],
    )

    monkeypatch.setattr(
        confidence,
        "calculate_evidence_coverage",
        lambda facets, results, threshold: values["evidence_coverage"],
    )

    monkeypatch.setattr(
        confidence,
        "calculate_retrieval_stability",
        lambda runs: values.get("retrieval_stability", 0.5),
    )


def test_high_confidence(monkeypatch):
    values = {
        "semantic_similarity": 0.9,
        "evidence_relevance": 0.9,
        "evidence_agreement": 0.9,
        "evidence_coverage": 0.9,
    }

    mock_components(monkeypatch, values)

    result = confidence.calculate_confidence(
        query="Test query",
        results=[{"score": 0.9}],
        required_facets=["test facet"],
    )

    assert result["confidence_level"] == "high"
    assert result["confidence_score"] == 0.9
    assert result["stability_available"] is False
    assert "retrieval_stability" not in result["components"]


def test_low_confidence(monkeypatch):
    values = {
        "semantic_similarity": 0.1,
        "evidence_relevance": 0.1,
        "evidence_agreement": 0.1,
        "evidence_coverage": 0.1,
    }

    mock_components(monkeypatch, values)

    result = confidence.calculate_confidence(
        query="Test query",
        results=[{"score": 0.1}],
        required_facets=["test facet"],
    )

    assert result["confidence_level"] == "low"
    assert result["confidence_score"] == 0.1


def test_empty_results(monkeypatch):
    values = {
        "semantic_similarity": 0.0,
        "evidence_relevance": 0.0,
        "evidence_agreement": 0.0,
        "evidence_coverage": 0.0,
    }

    mock_components(monkeypatch, values)

    result = confidence.calculate_confidence(
        query="Test query",
        results=[],
        required_facets=["test facet"],
    )

    assert result["confidence_score"] == 0.0
    assert result["confidence_level"] == "low"


def test_invalid_query():
    with pytest.raises(ValueError):
        confidence.calculate_confidence(
            query="",
            results=[],
            required_facets=["test facet"],
        )


def test_missing_required_facets():
    with pytest.raises(ValueError):
        confidence.calculate_confidence(
            query="Test query",
            results=[],
            required_facets=[],
        )


def test_invalid_top_k():
    with pytest.raises(ValueError):
        confidence.calculate_confidence(
            query="Test query",
            results=[],
            required_facets=["test facet"],
            top_k=0,
        )


def test_invalid_query_variants():
    with pytest.raises(ValueError):
        confidence.calculate_confidence(
            query="Test query",
            results=[],
            required_facets=["test facet"],
            query_variants=["valid variant", ""],
        )


def test_weights_are_normalized_without_stability(monkeypatch):
    values = {
        "semantic_similarity": 0.8,
        "evidence_relevance": 0.8,
        "evidence_agreement": 0.8,
        "evidence_coverage": 0.8,
    }

    mock_components(monkeypatch, values)

    result = confidence.calculate_confidence(
        query="Test query",
        results=[{"score": 0.8}],
        required_facets=["test facet"],
    )

    assert sum(result["weights"].values()) == pytest.approx(1.0)
    assert "retrieval_stability" not in result["weights"]