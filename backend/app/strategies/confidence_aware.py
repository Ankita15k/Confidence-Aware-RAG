from typing import Any

from backend.app.services.adaptive import adaptive_retrieve
from backend.app.services.vector_store import VectorStore


def confidence_aware_retrieve(
    query: str,
    store: VectorStore,
    required_facets: list[str],
    initial_top_k: int = 5,
    max_top_k: int = 20,
    confidence_threshold: float = 0.65,
    query_variants: list[str] | None = None,
) -> dict[str, Any]:
    result = adaptive_retrieve(
        query=query,
        store=store,
        required_facets=required_facets,
        initial_top_k=initial_top_k,
        max_top_k=max_top_k,
        confidence_threshold=confidence_threshold,
        query_variants=query_variants,
    )

    result["strategy"] = "confidence_aware"
    result.setdefault("abstained", len(result.get("results", [])) == 0)
    result.setdefault(
        "evidence_status",
        "insufficient" if result["abstained"] else "sufficient",
    )
    return result