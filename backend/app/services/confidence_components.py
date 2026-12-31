
from typing import Any
from functools import lru_cache

from sentence_transformers import CrossEncoder
import numpy as np


@lru_cache(maxsize=1)
def load_relevance_model() -> CrossEncoder:
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )


@lru_cache(maxsize=1)
def load_nli_model() -> CrossEncoder:
    return CrossEncoder(
        "cross-encoder/nli-deberta-v3-small",
        device="cpu",
    )


def _extract_passages(
    results: list[dict[str, Any]],
) -> list[str]:
    """Validate and extract passage text from retrieval results."""
    passages = []

    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Each result must be a dictionary.")

        metadata = result.get("metadata")

        if not isinstance(metadata, dict):
            raise ValueError("Each result must contain metadata.")

        text = metadata.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Each result must contain non-empty passage text."
            )

        passages.append(text)

    return passages


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    """Convert logits into numerically stable sigmoid scores."""
    return 1.0 / (
        1.0 + np.exp(-np.clip(scores, -50, 50))
    )


def calculate_semantic_similarity(
    results: list[dict[str, Any]],
    top_n: int = 5,
) -> float:
    """
    Calculate normalized semantic similarity using the
    mean of the top-n retrieval scores.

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


def predict_relevance_pairs(
    facet: str,
    passages: list[str],
) -> np.ndarray:
    """Return sigmoid relevance scores for facet-passage pairs."""
    if not isinstance(facet, str) or not facet.strip():
        raise ValueError("Facet cannot be empty.")

    if not passages:
        return np.asarray([], dtype=np.float32)

    model = load_relevance_model()

    predictions = np.asarray(
        model.predict(
            [(facet, passage) for passage in passages],
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    if predictions.ndim != 1 or len(predictions) != len(passages):
        raise ValueError("Unexpected relevance model output.")

    if not np.isfinite(predictions).all():
        raise ValueError("Relevance scores must be finite.")

    return _sigmoid(predictions)


def calculate_evidence_relevance(
    query: str,
    results: list[dict[str, Any]],
) -> float:
    """Calculate mean query-passage relevance using sigmoid scores."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not results:
        return 0.0

    passages = _extract_passages(results)
    relevance_scores = predict_relevance_pairs(query, passages)

    return round(float(np.mean(relevance_scores)), 4)


def calculate_evidence_agreement(
    results: list[dict[str, Any]],
) -> float:
    """
    Calculate consistency between independent retrieved passages.

    Bidirectional NLI comparisons are used to detect contradictions.
    Neutral predictions are not treated as affirmative entailment.
    """
    if not results:
        return 0.0

    passages = _extract_passages(results)

    unique_passages = []
    seen = set()

    for text in passages:
        normalized = " ".join(text.lower().split())

        if normalized not in seen:
            seen.add(normalized)
            unique_passages.append(normalized)

    if len(unique_passages) < 2:
        return 0.5

    pairs = []

    for i in range(len(unique_passages)):
        for j in range(i + 1, len(unique_passages)):
            pairs.append(
                (unique_passages[i], unique_passages[j])
            )
            pairs.append(
                (unique_passages[j], unique_passages[i])
            )

    model = load_nli_model()

    logits = np.asarray(
        model.predict(
            pairs,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    if logits.shape != (len(pairs), 3):
        raise ValueError("Unexpected NLI model output shape.")

    if not np.isfinite(logits).all():
        raise ValueError("NLI model returned non-finite values.")

    # Numerically stable softmax.
    shifted = logits - np.max(
        logits,
        axis=1,
        keepdims=True,
    )

    probabilities = np.exp(shifted)
    probabilities /= np.sum(
        probabilities,
        axis=1,
        keepdims=True,
    )

    # Label mapping:
    # contradiction = 0
    # entailment = 1
    # neutral = 2
    pair_scores = []

    for i in range(0, len(probabilities), 2):
        contradiction_forward = probabilities[i][0]
        contradiction_reverse = probabilities[i + 1][0]

        pair_agreement = 1.0 - max(
            contradiction_forward,
            contradiction_reverse,
        )

        pair_scores.append(pair_agreement)

    return round(float(np.mean(pair_scores)), 4)


def calculate_evidence_coverage(
    required_facets: list[str],
    results: list[dict[str, Any]],
    threshold: float = 0.5,
    precomputed_scores: dict[str, np.ndarray] | None = None,
) -> float:
    """
    Calculate the proportion of required facets supported by passages.

    Missing facet scores are predicted together in one model call.
    Precomputed per-passage scores can be reused to avoid duplicate
    relevance inference.
    """
    if not required_facets:
        raise ValueError("At least one required facet is necessary.")

    if any(
        not isinstance(facet, str) or not facet.strip()
        for facet in required_facets
    ):
        raise ValueError("Each facet must be a non-empty string.")

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if not results:
        return 0.0

    passages = _extract_passages(results)
    scores_by_facet = precomputed_scores or {}

    relevance_scores = {}
    missing_facets = []

    for facet in required_facets:
        if facet in relevance_scores:
            continue

        if facet in scores_by_facet:
            scores = np.asarray(
                scores_by_facet[facet],
                dtype=np.float32,
            )

            if scores.shape != (len(passages),):
                raise ValueError(
                    "Unexpected precomputed relevance score shape."
                )

            if not np.isfinite(scores).all():
                raise ValueError(
                    "Precomputed relevance scores must be finite."
                )

            if np.any(scores < 0.0) or np.any(scores > 1.0):
                raise ValueError(
                    "Precomputed relevance scores must be between 0 and 1."
                )

            relevance_scores[facet] = scores

        else:
            missing_facets.append(facet)

    # Predict all missing facet-passage pairs in one batch.
    if missing_facets:
        pairs = [
            (facet, passage)
            for facet in missing_facets
            for passage in passages
        ]

        model = load_relevance_model()

        predictions = np.asarray(
            model.predict(
                pairs,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        expected_count = len(missing_facets) * len(passages)

        if predictions.ndim != 1 or len(predictions) != expected_count:
            raise ValueError("Unexpected relevance model output.")

        if not np.isfinite(predictions).all():
            raise ValueError("Relevance scores must be finite.")

        prediction_matrix = _sigmoid(
            predictions.reshape(
                len(missing_facets),
                len(passages),
            )
        )

        for index, facet in enumerate(missing_facets):
            relevance_scores[facet] = prediction_matrix[index]

    relevance_matrix = np.asarray(
        [relevance_scores[facet] for facet in required_facets],
        dtype=np.float32,
    )

    if relevance_matrix.shape != (
        len(required_facets),
        len(passages),
    ):
        raise ValueError("Unexpected relevance score matrix shape.")

    if not np.isfinite(relevance_matrix).all():
        raise ValueError("Relevance scores must be finite.")

    supported_facets = np.any(
        relevance_matrix >= threshold,
        axis=1,
    )

    return round(float(np.mean(supported_facets)), 4)


def calculate_retrieval_stability(
    retrieval_runs: list[list[dict[str, Any]]],
) -> float:
    """
    Calculate mean pairwise Jaccard similarity between
    controlled retrieval runs using stable chunk IDs.
    """
    if not retrieval_runs:
        return 0.0

    if len(retrieval_runs) < 2:
        return 0.5

    retrieval_sets = []

    for run in retrieval_runs:
        if not isinstance(run, list):
            raise ValueError("Each retrieval run must be a list.")

        chunk_ids = set()

        for result in run:
            if not isinstance(result, dict):
                raise ValueError("Each result must be a dictionary.")

            metadata = result.get("metadata")

            if not isinstance(metadata, dict):
                raise ValueError("Each result must contain metadata.")

            chunk_id = metadata.get("chunk_id")

            if chunk_id is None:
                raise ValueError("Each result must contain a chunk_id.")

            if not isinstance(chunk_id, (str, int)):
                raise ValueError(
                    "chunk_id must be a string or integer."
                )

            chunk_ids.add(chunk_id)

        retrieval_sets.append(chunk_ids)

    pairwise_scores = []

    for i in range(len(retrieval_sets)):
        for j in range(i + 1, len(retrieval_sets)):
            first = retrieval_sets[i]
            second = retrieval_sets[j]

            union = first | second

            if not union:
                similarity = 1.0
            else:
                intersection = first & second
                similarity = len(intersection) / len(union)

            pairwise_scores.append(similarity)

    return round(float(np.mean(pairwise_scores)), 4)
