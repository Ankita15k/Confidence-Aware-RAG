
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from backend.app.services.confidence_components import (
    calculate_semantic_similarity,
    calculate_evidence_relevance,
    calculate_evidence_agreement,
    calculate_evidence_coverage,
    calculate_retrieval_stability,
    predict_relevance_pairs,
)
from backend.app.services.retrieval import retrieve_chunks
from backend.app.services.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "experiments" / "configs" / "base.yaml"


def load_confidence_config(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    weights = config.get("confidence_weights", {})

    expected_components = {
        "semantic_similarity",
        "evidence_relevance",
        "evidence_agreement",
        "evidence_coverage",
        "retrieval_stability",
    }

    if not isinstance(weights, dict):
        raise ValueError("Confidence weights must be a dictionary.")

    if set(weights) != expected_components:
        raise ValueError("Invalid confidence component weights.")

    try:
        weights = {
            name: float(value)
            for name, value in weights.items()
        }
    except (TypeError, ValueError):
        raise ValueError("Confidence weights must be numeric.")

    if any(
        not np.isfinite(value) or value < 0
        for value in weights.values()
    ):
        raise ValueError(
            "Confidence weights must be finite and non-negative."
        )

    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("Confidence weights must sum to 1.")

    coverage_threshold = float(
        config.get("coverage_threshold", 0.70)
    )

    if (
        not np.isfinite(coverage_threshold)
        or not 0.0 <= coverage_threshold <= 1.0
    ):
        raise ValueError("Invalid coverage threshold.")

    confidence_threshold = float(
        config.get("confidence_threshold", 0.65)
    )

    if (
        not np.isfinite(confidence_threshold)
        or not 0.0 <= confidence_threshold <= 1.0
    ):
        raise ValueError("Invalid confidence threshold.")

    return {
        "confidence_weights": weights,
        "coverage_threshold": coverage_threshold,
        "confidence_threshold": confidence_threshold,
    }


def calculate_confidence(
    query: str,
    results: list[dict[str, Any]],
    required_facets: list[str],
    store: VectorStore | None = None,
    query_variants: list[str] | None = None,
    top_k: int = 5,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """
    Calculate composite confidence using five indicators.

    Query-passage relevance scores are reused for evidence
    coverage when the query itself is a required facet.

    Retrieval stability is calculated only when at least
    two meaning-preserving query variants are supplied.

    Missing stability is excluded and remaining weights
    are normalized.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(results, list):
        raise ValueError("Results must be a list.")

    if not required_facets:
        raise ValueError("Required facets cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if query_variants is not None:
        if not isinstance(query_variants, list):
            raise ValueError("Query variants must be a list.")

        if any(
            not isinstance(variant, str) or not variant.strip()
            for variant in query_variants
        ):
            raise ValueError("Query variants must be non-empty strings.")

    config = load_confidence_config(config_path)

    components = {
        "semantic_similarity": calculate_semantic_similarity(results),
        "evidence_agreement": calculate_evidence_agreement(results),
    }

    if query in required_facets and results:
        passages = []

        for result in results:
            if not isinstance(result, dict):
                raise ValueError("Each result must be a dictionary.")

            metadata = result.get("metadata")

            if not isinstance(metadata, dict):
                raise ValueError("Each result must contain metadata.")

            passage = metadata.get("text")

            if not isinstance(passage, str) or not passage.strip():
                raise ValueError(
                    "Each result must contain non-empty passage text."
                )

            passages.append(passage)

        relevance_scores = predict_relevance_pairs(
            query,
            passages,
        )

        components["evidence_relevance"] = round(
            float(np.mean(relevance_scores)),
            4,
        )

        components["evidence_coverage"] = calculate_evidence_coverage(
            required_facets,
            results,
            threshold=config["coverage_threshold"],
            precomputed_scores={
                query: relevance_scores,
            },
        )

    else:
        components["evidence_relevance"] = (
            calculate_evidence_relevance(query, results)
        )

        components["evidence_coverage"] = calculate_evidence_coverage(
            required_facets,
            results,
            threshold=config["coverage_threshold"],
        )

    weights = config["confidence_weights"].copy()

    stability_available = (
        store is not None
        and query_variants is not None
        and len(query_variants) >= 2
    )

    if stability_available:
        retrieval_runs = [results]

        for variant in query_variants:
            retrieval_runs.append(
                retrieve_chunks(variant, store, top_k=top_k)
            )

        components["retrieval_stability"] = (
            calculate_retrieval_stability(retrieval_runs)
        )
    else:
        weights.pop("retrieval_stability")

    total_weight = sum(weights.values())

    normalized_weights = {
        name: weight / total_weight
        for name, weight in weights.items()
    }

    confidence_score = sum(
        normalized_weights[name] * components[name]
        for name in normalized_weights
    )

    confidence_score = float(
        np.clip(confidence_score, 0.0, 1.0)
    )

    if confidence_score >= 0.65:
        confidence_level = "high"
    elif confidence_score >= 0.40:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    return {
        "confidence_score": round(confidence_score, 4),
        "confidence_level": confidence_level,
        "components": components,
        "weights": normalized_weights,
        "stability_available": stability_available,
    }
