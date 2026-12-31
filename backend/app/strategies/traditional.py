from typing import Any

from backend.app.services.retrieval import retrieve_chunks
from backend.app.services.vector_store import VectorStore


def traditional_retrieve(
    query: str,
    store: VectorStore,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Perform standard fixed top-k semantic retrieval.

    No confidence scoring, threshold filtering,
    or adaptive retrieval is applied.
    """
    results = retrieve_chunks(
        query=query,
        store=store,
        top_k=top_k,
    )

    abstained = len(results) == 0
    evidence_status = "insufficient" if abstained else "sufficient"

    return {
        "query": query,
        "strategy": "traditional",
        "results": results,
        "abstained": abstained,
        "evidence_status": evidence_status,
        "retrieval_info": {
            "top_k": top_k,
            "retrieved_count": len(results),
            "abstained": abstained,
            "evidence_status": evidence_status,
        },
    }
