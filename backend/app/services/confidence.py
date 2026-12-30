from typing import Any

import numpy as np

from backend.app.services.pipeline import load_chunking_config


def calculate_confidence(
    results: list[dict[str, Any]],
    similarity_threshold: float = 0.55,
) -> dict[str, Any]:
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1.")

    if not results:
        return {
            "confidence_score": 0.0,
            "evidence_coverage": 0.0,
            "score_consistency": 0.0,
            "average_similarity": 0.0,
            "confidence_level": "low",
        }

    scores = np.asarray(
        [result["score"] for result in results],
        dtype=np.float32,
    )

    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores must be finite.")

    scores = np.clip(scores, 0.0, 1.0)

    average_similarity = float(np.mean(scores))

    evidence_coverage = float(
        np.mean(scores >= similarity_threshold)
    )

    score_consistency = float(
        1.0 - np.std(scores)
    )

    score_consistency = float(
        np.clip(score_consistency, 0.0, 1.0)
    )

    confidence_score = (
        0.5 * average_similarity
        + 0.3 * evidence_coverage
        + 0.2 * score_consistency
    )

    if confidence_score >= 0.65:
        confidence_level = "high"
    elif confidence_score >= 0.40:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    return {
        "confidence_score": round(confidence_score, 4),
        "evidence_coverage": round(evidence_coverage, 4),
        "score_consistency": round(score_consistency, 4),
        "average_similarity": round(average_similarity, 4),
        "confidence_level": confidence_level,
    }
