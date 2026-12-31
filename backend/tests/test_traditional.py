from unittest.mock import patch

from backend.app.strategies.traditional import traditional_retrieve


def test_traditional_retrieval_returns_top_k_results():
    mock_results = [
        {"score": 0.91, "metadata": {"text": "Chunk 1"}},
        {"score": 0.82, "metadata": {"text": "Chunk 2"}},
    ]

    with patch(
        "backend.app.strategies.traditional.retrieve_chunks",
        return_value=mock_results,
    ) as mock_retrieve:

        result = traditional_retrieve(
            query="What is RAG?",
            store=None,
            top_k=2,
        )

    mock_retrieve.assert_called_once_with(
        query="What is RAG?",
        store=None,
        top_k=2,
    )

    assert result["strategy"] == "traditional"
    assert result["query"] == "What is RAG?"
    assert result["results"] == mock_results
    assert result["retrieval_info"]["top_k"] == 2
    assert result["retrieval_info"]["retrieved_count"] == 2


def test_traditional_retrieval_handles_empty_results():
    with patch(
        "backend.app.strategies.traditional.retrieve_chunks",
        return_value=[],
    ):
        result = traditional_retrieve(
            query="Unknown topic",
            store=None,
            top_k=5,
        )

    assert result["results"] == []
    assert result["retrieval_info"]["retrieved_count"] == 0
