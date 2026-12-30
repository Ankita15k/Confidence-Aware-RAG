from typing import Any

from backend.app.services.confidence import calculate_confidence
from backend.app.services.pipeline import load_chunking_config
from backend.app.services.retrieval import retrieve_chunks
from backend.app.services.vector_store import VectorStore


def adaptive_retrieve(
    query: str,
    store: VectorStore,
    initial_top_k: int = 5,
    max_top_k: int = 20,
    confidence_threshold: float = 0.65,
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    if initial_top_k <= 0:
        raise ValueError("initial_top_k must be greater than zero.")

    if max_top_k < initial_top_k:
        raise ValueError("max_top_k must be >= initial_top_k.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Invalid confidence threshold.")

    results = retrieve_chunks(query, store, top_k=initial_top_k)
    confidence = calculate_confidence(results, similarity_threshold)

    current_top_k = initial_top_k

    while (
        confidence["confidence_score"] < confidence_threshold
        and current_top_k < max_top_k
        and len(results) >= current_top_k
    ):
        current_top_k = min(current_top_k * 2, max_top_k)

        results = retrieve_chunks(query, store, top_k=current_top_k)
        confidence = calculate_confidence(results, similarity_threshold)

    return {
        "query": query,
        "results": results,
        "confidence": confidence,
        "retrieval_info": {
            "initial_top_k": initial_top_k,
            "final_top_k": current_top_k,
            "max_top_k": max_top_k,
            "adaptive_retrieval_used": current_top_k > initial_top_k,
        },
    }
