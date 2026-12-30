from typing import Any
from functools import lru_cache
from sentence_transformers import CrossEncoder
import numpy as np


def calculate_semantic_similarity(
    results: list[dict[str, Any]],
    top_n: int = 5,
) -> float:
    """
    Calculate normalized semantic similarity
    using the mean of the top-n retrieval scores.

    FAISS scores are cosine similarities in [-1, 1].
    They are mapped to [0, 1].
    """
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if not results:
        return 0.0

    scores = np.asarray(
        [result["score"] for result in results],
        dtype=np.float32,
    )

    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores must be finite.")

    if np.any(scores < -1.0) or np.any(scores > 1.0):
        raise ValueError(
            "Cosine similarity scores must be between -1 and 1."
        )

    normalized_scores = (scores + 1.0) / 2.0

    top_scores = normalized_scores[:top_n]

    return round(float(np.mean(top_scores)), 4)
@lru_cache(maxsize=1)
def load_relevance_model() -> CrossEncoder:
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )


def calculate_evidence_relevance(
    query: str,
    results: list[dict[str, Any]],
) -> float:
    """
    Calculate mean query-passage relevance.

    Cross-encoder logits are converted to [0, 1]
    using sigmoid. These are relevance indicators,
    not calibrated probabilities of answer correctness.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not results:
        return 0.0

    passages = []

    for result in results:
        metadata = result.get("metadata")

        if not isinstance(metadata, dict):
            raise ValueError("Each result must contain metadata.")

        text = metadata.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each result must contain non-empty passage text.")

        passages.append(text)

    model = load_relevance_model()

    predictions = model.predict(
        [(query, passage) for passage in passages],
        show_progress_bar=False,
    )

    predictions = np.asarray(predictions, dtype=np.float32)

    if predictions.ndim != 1 or len(predictions) != len(passages):
        raise ValueError("Unexpected relevance model output.")

    if not np.isfinite(predictions).all():
        raise ValueError("Relevance scores must be finite.")

    relevance_scores = 1.0 / (1.0 + np.exp(-np.clip(predictions, -50, 50)))

    return round(float(np.mean(relevance_scores)), 4)
