from unittest.mock import patch

from backend.app.strategies.confidence_aware import (
    confidence_aware_retrieve,
)


def test_confidence_aware_retrieval():
    mock_result = {
        "query": "What is RAG?",
        "results": [
            {"score": 0.91, "metadata": {"text": "RAG explanation"}}
        ],
        "confidence": {
            "confidence_score": 0.85,
            "confidence_level": "high",
        },
        "retrieval_info": {
            "initial_top_k": 5,
            "final_top_k": 5,
            "adaptive_retrieval_used": False,
        },
    }

    with patch(
        "backend.app.strategies.confidence_aware.adaptive_retrieve",
        return_value=mock_result.copy(),
    ) as mock_retrieve:

        result = confidence_aware_retrieve(
            query="What is RAG?",
            store=None,
            required_facets=["RAG definition"],
            initial_top_k=5,
            max_top_k=20,
            confidence_threshold=0.65,
        )

    mock_retrieve.assert_called_once_with(
        query="What is RAG?",
        store=None,
        required_facets=["RAG definition"],
        initial_top_k=5,
        max_top_k=20,
        confidence_threshold=0.65,
        query_variants=None,
    )

    assert result["strategy"] == "confidence_aware"
    assert result["confidence"]["confidence_level"] == "high"
    assert result["retrieval_info"]["final_top_k"] == 5


def test_confidence_aware_retrieval_preserves_adaptive_expansion():
    mock_result = {
        "query": "Explain RAG",
        "results": [
            {"score": 0.80, "metadata": {"text": "RAG explanation"}}
        ],
        "confidence": {
            "confidence_score": 0.70,
            "confidence_level": "high",
        },
        "retrieval_info": {
            "initial_top_k": 5,
            "final_top_k": 10,
            "adaptive_retrieval_used": True,
        },
    }

    with patch(
        "backend.app.strategies.confidence_aware.adaptive_retrieve",
        return_value=mock_result.copy(),
    ) as mock_retrieve:

        result = confidence_aware_retrieve(
            query="Explain RAG",
            store=None,
            required_facets=["RAG architecture"],
        )

    mock_retrieve.assert_called_once()

    assert result["retrieval_info"]["final_top_k"] == 10
    assert result["retrieval_info"]["adaptive_retrieval_used"] is True
    assert result["strategy"] == "confidence_aware"