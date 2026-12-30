import pytest

from backend.app.services.confidence import calculate_confidence


def test_high_confidence():
    result = calculate_confidence([
        {"score": 0.9},
        {"score": 0.8},
    ])

    assert result["confidence_level"] == "high"
    assert result["confidence_score"] > 0.65


def test_low_confidence():
    result = calculate_confidence([
        {"score": 0.2},
        {"score": 0.1},
    ])

    assert result["confidence_level"] == "low"


def test_empty_results():
    result = calculate_confidence([])

    assert result["confidence_score"] == 0.0
    assert result["confidence_level"] == "low"


def test_invalid_threshold():
    with pytest.raises(ValueError):
        calculate_confidence([], similarity_threshold=1.5)


def test_invalid_similarity_score():
    with pytest.raises(ValueError):
        calculate_confidence([{"score": float("nan")}])


def test_evidence_coverage():
    result = calculate_confidence([
        {"score": 0.9},
        {"score": 0.3},
    ])

    assert result["evidence_coverage"] == 0.5
