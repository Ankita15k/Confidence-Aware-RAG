from typing import Any

from backend.app.services.adaptive import adaptive_retrieve
from backend.app.services.vector_store import VectorStore


def confidence_aware_retrieve(
    query: str,
    store: VectorStore,
    initial_top_k: int = 5,
    max_top_k: int = 20,
    confidence_threshold: float = 0.65,
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    """
    Perform adaptive retrieval using confidence scoring.
    """
    result = adaptive_retrieve(
        query=query,
        store=store,
        initial_top_k=initial_top_k,
        max_top_k=max_top_k,
        confidence_threshold=confidence_threshold,
        similarity_threshold=similarity_threshold,
    )

    result["strategy"] = "confidence_aware"

    return result
