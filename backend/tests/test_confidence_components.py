import pytest
import numpy as np
from unittest.mock import patch

from backend.app.services.confidence_components import (
    calculate_semantic_similarity,
    calculate_evidence_relevance,
    calculate_evidence_agreement,
    calculate_evidence_coverage,
    calculate_retrieval_stability,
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
def test_evidence_agreement_empty_results():
    assert calculate_evidence_agreement([]) == 0.0


def test_evidence_agreement_single_passage_returns_unknown():
    results = [
        {"metadata": {"text": "The Earth orbits the Sun."}}
    ]

    assert calculate_evidence_agreement(results) == 0.5


def test_evidence_agreement_duplicate_passages():
    results = [
        {"metadata": {"text": "The Earth orbits the Sun."}},
        {"metadata": {"text": "The Earth orbits the Sun."}},
    ]

    assert calculate_evidence_agreement(results) == 0.5


def test_evidence_agreement_calculates_pairwise_consistency():
    results = [
        {"metadata": {"text": "The Earth orbits the Sun."}},
        {"metadata": {"text": "Earth revolves around the Sun."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            assert len(pairs) == 2

            # Both directions: strong entailment, negligible contradiction.
            return np.array([
                [-5.0, 5.0, -5.0],
                [-5.0, 5.0, -5.0],
            ], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_nli_model",
        return_value=MockModel(),
    ):
        score = calculate_evidence_agreement(results)

    assert score > 0.99


def test_evidence_agreement_rejects_missing_metadata():
    with pytest.raises(ValueError):
        calculate_evidence_agreement([{}])


def test_evidence_agreement_rejects_missing_text():
    with pytest.raises(ValueError):
        calculate_evidence_agreement([
            {"metadata": {"page_number": 1}}
        ])
def test_evidence_coverage_empty_results():
    assert calculate_evidence_coverage(
        ["Definition of AI"],
        [],
    ) == 0.0


def test_evidence_coverage_all_facets_supported():
    results = [
        {"metadata": {"text": "Artificial intelligence is a field of computer science."}},
        {"metadata": {"text": "Machine learning is a subset of artificial intelligence."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            # Two facets × two passages
            return np.array([3.0, 1.0, 2.0, 3.0], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_relevance_model",
        return_value=MockModel(),
    ):
        score = calculate_evidence_coverage(
            ["Definition of AI", "Relationship between AI and ML"],
            results,
            threshold=0.7,
        )

    assert score == 1.0


def test_evidence_coverage_partially_supported_facets():
    results = [
        {"metadata": {"text": "Artificial intelligence is a field of computer science."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            return np.array([3.0, -3.0], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_relevance_model",
        return_value=MockModel(),
    ):
        score = calculate_evidence_coverage(
            ["Definition of AI", "Applications of AI"],
            results,
            threshold=0.7,
        )

    assert score == 0.5


def test_evidence_coverage_no_facets_supported():
    results = [
        {"metadata": {"text": "The Earth revolves around the Sun."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            return np.array([-3.0, -2.0], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_relevance_model",
        return_value=MockModel(),
    ):
        score = calculate_evidence_coverage(
            ["Definition of AI", "Applications of AI"],
            results,
            threshold=0.7,
        )

    assert score == 0.0


def test_evidence_coverage_rejects_empty_facets():
    with pytest.raises(ValueError):
        calculate_evidence_coverage([], [])


def test_evidence_coverage_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        calculate_evidence_coverage(
            ["Definition of AI"],
            [],
            threshold=1.5,
        )


def test_evidence_coverage_rejects_empty_facet():
    with pytest.raises(ValueError):
        calculate_evidence_coverage([""], [])


def test_evidence_coverage_rejects_missing_metadata():
    with pytest.raises(ValueError):
        calculate_evidence_coverage(
            ["Definition of AI"],
            [{}],
        )


def test_evidence_coverage_rejects_unexpected_model_output():
    results = [
        {"metadata": {"text": "Artificial intelligence."}},
    ]

    class MockModel:
        def predict(self, pairs, show_progress_bar=False):
            return np.array([[1.0]], dtype=np.float32)

    with patch(
        "backend.app.services.confidence_components.load_relevance_model",
        return_value=MockModel(),
    ):
        with pytest.raises(ValueError):
            calculate_evidence_coverage(
                ["Definition of AI"],
                results,
            )
def test_retrieval_stability_empty_runs():
    assert calculate_retrieval_stability([]) == 0.0


def test_retrieval_stability_single_run_returns_unknown():
    runs = [
        [{"metadata": {"chunk_id": "chunk_1"}}]
    ]

    assert calculate_retrieval_stability(runs) == 0.5


def test_retrieval_stability_identical_runs():
    runs = [
        [
            {"metadata": {"chunk_id": "chunk_1"}},
            {"metadata": {"chunk_id": "chunk_2"}},
        ],
        [
            {"metadata": {"chunk_id": "chunk_1"}},
            {"metadata": {"chunk_id": "chunk_2"}},
        ],
    ]

    assert calculate_retrieval_stability(runs) == 1.0


def test_retrieval_stability_completely_different_runs():
    runs = [
        [{"metadata": {"chunk_id": "chunk_1"}}],
        [{"metadata": {"chunk_id": "chunk_2"}}],
    ]

    assert calculate_retrieval_stability(runs) == 0.0


def test_retrieval_stability_partial_overlap():
    runs = [
        [
            {"metadata": {"chunk_id": "chunk_1"}},
            {"metadata": {"chunk_id": "chunk_2"}},
        ],
        [
            {"metadata": {"chunk_id": "chunk_2"}},
            {"metadata": {"chunk_id": "chunk_3"}},
        ],
    ]

    # Intersection = 1, union = 3
    assert calculate_retrieval_stability(runs) == 0.3333


def test_retrieval_stability_averages_multiple_pairs():
    runs = [
        [
            {"metadata": {"chunk_id": "a"}},
            {"metadata": {"chunk_id": "b"}},
        ],
        [
            {"metadata": {"chunk_id": "a"}},
            {"metadata": {"chunk_id": "b"}},
        ],
        [
            {"metadata": {"chunk_id": "c"}},
        ],
    ]

    # Pairwise scores: 1.0, 0.0, 0.0
    assert calculate_retrieval_stability(runs) == 0.3333


def test_retrieval_stability_duplicate_ids_count_once():
    runs = [
        [
            {"metadata": {"chunk_id": "chunk_1"}},
            {"metadata": {"chunk_id": "chunk_1"}},
        ],
        [
            {"metadata": {"chunk_id": "chunk_1"}},
        ],
    ]

    assert calculate_retrieval_stability(runs) == 1.0


def test_retrieval_stability_empty_sets():
    runs = [
        [],
        [],
    ]

    assert calculate_retrieval_stability(runs) == 1.0


def test_retrieval_stability_rejects_missing_chunk_id():
    runs = [
        [{"metadata": {"text": "Some evidence"}}],
        [],
    ]

    with pytest.raises(ValueError):
        calculate_retrieval_stability(runs)


def test_retrieval_stability_rejects_invalid_run():
    with pytest.raises(ValueError):
        calculate_retrieval_stability([
            [{"metadata": {"chunk_id": "chunk_1"}}],
            None,
        ])
