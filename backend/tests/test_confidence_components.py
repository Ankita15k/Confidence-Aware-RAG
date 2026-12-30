import pytest
import numpy as np
from unittest.mock import patch

from backend.app.services.confidence_components import (
    calculate_semantic_similarity,
    calculate_evidence_relevance,
)


def test_empty_results_returns_zero():
    assert calculate_semantic_similarity([]) == 0.0


def test_semantic_similarity_normalizes_cosine_scores():
    results = [
        {"score": 1.0},
        {"score": 0.5},
        {"score": 0.0},
    ]

    # Normalized: 1.0, 0.75, 0.5
    assert calculate_semantic_similarity(results) == 0.75


def test_semantic_similarity_uses_top_n_results():
    results = [
        {"score": 1.0},
        {"score": 0.5},
        {"score": -1.0},
    ]

    # Mean of first two normalized scores: (1.0 + 0.75) / 2
    assert calculate_semantic_similarity(results, top_n=2) == 0.875


def test_top_n_must_be_positive():
    with pytest.raises(ValueError):
        calculate_semantic_similarity(
            [{"score": 0.8}],
            top_n=0,
        )


def test_scores_outside_cosine_range_are_rejected():
    with pytest.raises(ValueError):
        calculate_semantic_similarity([{"score": 1.5}])


def test_non_finite_scores_are_rejected():
    with pytest.raises(ValueError):
        calculate_semantic_similarity([{"score": float("nan")}])


def test_top_n_larger_than_results_uses_available_results():
    results = [
        {"score": 1.0},
        {"score": 0.0},
    ]

    assert calculate_semantic_similarity(results, top_n=5) == 0.75
def test_evidence_relevance_empty_results():
    assert calculate_evidence_relevance("What is AI?", []) == 0.0


def test_evidence_relevance_rejects_empty_query():
    with pytest.raises(ValueError):
        calculate_evidence_relevance(
            "",
            [{"metadata": {"text": "Artificial intelligence."}}],
        )


def test_evidence_relevance_calculates_mean():
    results = [
        {"metadata": {"text": "Artificial intelligence is a field of computer science."}},
        {"metadata": {"text": "Machine learning is a subset of AI."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            return np.array([0.0, 2.0], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_relevance_model",
        return_value=MockModel(),
    ):
        score = calculate_evidence_relevance("What is AI?", results)

    expected = (0.5 + (1 / (1 + np.exp(-2)))) / 2

    assert score == round(float(expected), 4)


def test_evidence_relevance_rejects_missing_metadata():
    with pytest.raises(ValueError):
        calculate_evidence_relevance("What is AI?", [{}])


def test_evidence_relevance_rejects_missing_text():
    with pytest.raises(ValueError):
        calculate_evidence_relevance(
            "What is AI?",
            [{"metadata": {"page_number": 1}}],
        )
