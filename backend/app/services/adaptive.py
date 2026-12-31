from typing import Any

from backend.app.services.confidence import calculate_confidence
from backend.app.services.retrieval import retrieve_chunks
from backend.app.services.vector_store import VectorStore


def _item_id(item: dict[str, Any]) -> str | None:
    """Extract a stable identifier for deduplication across retrieval rounds."""
    metadata = item.get("metadata")
    if isinstance(metadata, dict):
        for key in ("chunk_id", "evidence_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _deduplicate_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve order while removing duplicate chunk/evidence IDs."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []

    for item in results:
        item_id = _item_id(item)
        if item_id is None:
            unique.append(item)
            continue
        if item_id in seen:
            continue
        seen.add(item_id)
        unique.append(item)

    return unique


def evaluate_evidence_sufficiency(
    confidence: dict[str, Any],
    confidence_threshold: float,
    min_relevance: float | None = None,
    min_coverage: float | None = None,
) -> tuple[bool, str]:
    """Determine whether retrieved evidence satisfies acceptance criteria."""
    score = confidence.get("confidence_score", 0.0)
    components = confidence.get("components", {})

    reasons: list[str] = []

    if score < confidence_threshold:
        reasons.append(
            f"Composite confidence ({score:.4f}) is below threshold "
            f"({confidence_threshold:.4f})."
        )

    if (
        min_relevance is not None
        and "evidence_relevance" in components
        and components["evidence_relevance"] < min_relevance
    ):
        reasons.append(
            f"Evidence relevance ({components['evidence_relevance']:.4f}) is "
            f"below minimum ({min_relevance:.4f})."
        )

    if (
        min_coverage is not None
        and "evidence_coverage" in components
        and components["evidence_coverage"] < min_coverage
    ):
        reasons.append(
            f"Evidence coverage ({components['evidence_coverage']:.4f}) is "
            f"below minimum ({min_coverage:.4f})."
        )

    if not reasons:
        return True, "Retrieved evidence satisfies confidence sufficiency criteria."

    return False, " ".join(reasons)


def adaptive_retrieve(
    query: str,
    store: VectorStore,
    required_facets: list[str],
    initial_top_k: int = 5,
    max_top_k: int = 20,
    confidence_threshold: float = 0.65,
    query_variants: list[str] | None = None,
    max_rounds: int | None = None,
    min_relevance: float | None = None,
    min_coverage: float | None = None,
) -> dict[str, Any]:
    """
    Perform bounded adaptive retrieval with explicit evidence sufficiency
    checking and abstention metadata.
    """
    if initial_top_k <= 0:
        raise ValueError("initial_top_k must be greater than zero.")

    if max_top_k < initial_top_k:
        raise ValueError("max_top_k must be >= initial_top_k.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Invalid confidence threshold.")

    if not isinstance(required_facets, list) or not required_facets:
        raise ValueError("Required facets cannot be empty.")

    if max_rounds is not None and max_rounds < 0:
        raise ValueError("max_rounds must be non-negative.")

    if min_relevance is not None and not 0.0 <= min_relevance <= 1.0:
        raise ValueError("min_relevance must be between 0 and 1.")

    if min_coverage is not None and not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be between 0 and 1.")

    current_top_k = initial_top_k
    retrieval_rounds = 1

    raw_results = retrieve_chunks(
        query,
        store,
        top_k=current_top_k,
    )
    results = _deduplicate_results(raw_results)
    seen_ids = {
        item_id for item in results if (item_id := _item_id(item)) is not None
    }

    confidence = calculate_confidence(
        query=query,
        results=results,
        required_facets=required_facets,
        store=store,
        query_variants=query_variants,
        top_k=current_top_k,
    )

    is_sufficient, reason = evaluate_evidence_sufficiency(
        confidence=confidence,
        confidence_threshold=confidence_threshold,
        min_relevance=min_relevance,
        min_coverage=min_coverage,
    )

    stopped_no_new_items = False

    while not is_sufficient and current_top_k < max_top_k:
        if max_rounds is not None and retrieval_rounds > max_rounds:
            break

        if len(raw_results) < current_top_k:
            break

        next_top_k = min(current_top_k * 2, max_top_k)
        candidates = retrieve_chunks(
            query,
            store,
            top_k=next_top_k,
        )
        deduped_candidates = _deduplicate_results(candidates)
        candidate_ids = {
            item_id
            for item in deduped_candidates
            if (item_id := _item_id(item)) is not None
        }

        if seen_ids and candidate_ids.issubset(seen_ids):
            stopped_no_new_items = True
            current_top_k = next_top_k
            retrieval_rounds += 1
            reason = (
                f"{reason} Retrieval expansion returned no new unique passages."
            )
            break

        current_top_k = next_top_k
        retrieval_rounds += 1
        raw_results = candidates
        results = deduped_candidates
        seen_ids = candidate_ids

        confidence = calculate_confidence(
            query=query,
            results=results,
            required_facets=required_facets,
            store=store,
            query_variants=query_variants,
            top_k=current_top_k,
        )

        is_sufficient, reason = evaluate_evidence_sufficiency(
            confidence=confidence,
            confidence_threshold=confidence_threshold,
            min_relevance=min_relevance,
            min_coverage=min_coverage,
        )

    abstained = not is_sufficient or len(results) == 0
    if len(results) == 0:
        reason = "No supporting evidence was retrieved."

    evidence_status = "insufficient" if abstained else "sufficient"

    return {
        "query": query,
        "results": results,
        "confidence": confidence,
        "abstained": abstained,
        "evidence_status": evidence_status,
        "decision_reason": reason,
        "retrieval_rounds": retrieval_rounds,
        "retrieval_info": {
            "initial_top_k": initial_top_k,
            "final_top_k": current_top_k,
            "max_top_k": max_top_k,
            "retrieval_rounds": retrieval_rounds,
            "adaptive_retrieval_used": current_top_k > initial_top_k,
            "stopped_no_new_items": stopped_no_new_items,
            "abstained": abstained,
            "evidence_status": evidence_status,
        },
    }