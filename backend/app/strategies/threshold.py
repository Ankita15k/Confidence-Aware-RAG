from typing import Any

from backend.app.services.retrieval import retrieve_chunks
from backend.app.services.vector_store import VectorStore


def threshold_retrieve(
    query: str,
    store: VectorStore,
    top_k: int = 5,
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    """
    Retrieve top-k chunks and filter them using
    a fixed similarity threshold.
    """
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            "Similarity threshold must be between 0 and 1."
        )

    results = retrieve_chunks(
        query=query,
        store=store,
        top_k=top_k,
    )

    filtered_results = [
        result
        for result in results
        if result["score"] >= similarity_threshold
    ]

    abstained = len(filtered_results) == 0
    evidence_status = "insufficient" if abstained else "sufficient"

    return {
        "query": query,
        "strategy": "threshold",
        "results": filtered_results,
        "abstained": abstained,
        "evidence_status": evidence_status,
        "decision_reason": (
            f"No chunks met similarity threshold ({similarity_threshold:.2f})."
            if abstained
            else f"{len(filtered_results)} chunk(s) met similarity threshold."
        ),
        "retrieval_info": {
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "retrieved_count": len(results),
            "filtered_count": len(filtered_results),
            "abstained": abstained,
            "evidence_status": evidence_status,
        },
    }
