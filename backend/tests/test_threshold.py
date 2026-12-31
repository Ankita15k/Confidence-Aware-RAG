import pytest
from unittest.mock import patch

from backend.app.strategies.threshold import threshold_retrieve


MOCK_RESULTS = [
    {"score": 0.91, "metadata": {"text": "Relevant chunk 1"}},
    {"score": 0.75, "metadata": {"text": "Relevant chunk 2"}},
    {"score": 0.40, "metadata": {"text": "Weak chunk"}},
]


def test_threshold_retrieval_filters_low_scores():
    with patch(
        "backend.app.strategies.threshold.retrieve_chunks",
        return_value=MOCK_RESULTS,
    ):
        result = threshold_retrieve(
            query="What is RAG?",
            store=None,
            top_k=3,
            similarity_threshold=0.55,
        )

    assert len(result["results"]) == 2
    assert all(
        item["score"] >= 0.55
        for item in result["results"]
    )
    assert result["retrieval_info"]["retrieved_count"] == 3
    assert result["retrieval_info"]["filtered_count"] == 2


def test_threshold_includes_equal_score():
    with patch(
        "backend.app.strategies.threshold.retrieve_chunks",
        return_value=[
            {"score": 0.55, "metadata": {"text": "Boundary chunk"}}
        ],
    ):
        result = threshold_retrieve(
            query="Test query",
            store=None,
            similarity_threshold=0.55,
        )

    assert len(result["results"]) == 1


def test_threshold_returns_empty_when_no_scores_qualify():
    with patch(
        "backend.app.strategies.threshold.retrieve_chunks",
        return_value=MOCK_RESULTS,
    ):
        result = threshold_retrieve(
            query="Test query",
            store=None,
            similarity_threshold=0.95,
        )

    assert result["results"] == []
    assert result["retrieval_info"]["filtered_count"] == 0


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_threshold_rejects_invalid_values(threshold):
    with pytest.raises(ValueError):
        threshold_retrieve(
            query="Test query",
            store=None,
            similarity_threshold=threshold,
        )
