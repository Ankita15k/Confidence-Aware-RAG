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

@lru_cache(maxsize=1)
def load_nli_model() -> CrossEncoder:
    return CrossEncoder(
        "cross-encoder/nli-deberta-v3-small",
        device="cpu",
    )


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

    passages = []

    for result in results:
        metadata = result.get("metadata")

        if not isinstance(metadata, dict):
            raise ValueError("Each result must contain metadata.")

        text = metadata.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each result must contain non-empty passage text.")

        normalized = " ".join(text.lower().split())

        if normalized not in passages:
            passages.append(normalized)

    if len(passages) < 2:
        return 0.5

    pairs = []

    for i in range(len(passages)):
        for j in range(i + 1, len(passages)):
            pairs.append((passages[i], passages[j]))
            pairs.append((passages[j], passages[i]))

    model = load_nli_model()

    logits = np.asarray(
        model.predict(pairs, show_progress_bar=False),
        dtype=np.float32,
    )

    if logits.shape != (len(pairs), 3):
        raise ValueError("Unexpected NLI model output shape.")

    if not np.isfinite(logits).all():
        raise ValueError("NLI model returned non-finite values.")

    # Numerically stable softmax.
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)

    # Label mapping: contradiction=0, entailment=1, neutral=2.
    pair_scores = []

    for i in range(0, len(probabilities), 2):
        contradiction_forward = probabilities[i][0]
        contradiction_reverse = probabilities[i + 1][0]

        # Conservative penalty: use the stronger contradiction signal.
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
) -> float:
    """
    Calculate the proportion of required question facets
    supported by at least one retrieved passage.

    Each facet is evaluated independently against all passages.
    The threshold is provisional and must be calibrated.
    """
    if not required_facets:
        raise ValueError("At least one required facet is necessary.")

    if any(
        not isinstance(facet, str) or not facet.strip()
        for facet in required_facets
    ):
        raise ValueError("Each facet must be a non-empty string.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if not results:
        return 0.0

    passages = []
    for result in results:
        metadata = result.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("Each result must contain metadata.")

        passage = metadata.get("text")
        if not isinstance(passage, str) or not passage.strip():
            raise ValueError(
                "Each result must contain non-empty passage text."
            )

        passages.append(passage)

    model = load_relevance_model()

    pairs = [
        (facet, passage)
        for facet in required_facets
        for passage in passages
    ]

    predictions = np.asarray(
        model.predict(pairs, show_progress_bar=False),
        dtype=np.float32,
    )

    if predictions.ndim != 1 or len(predictions) != len(pairs):
        raise ValueError("Unexpected relevance model output.")

    if not np.isfinite(predictions).all():
        raise ValueError("Relevance scores must be finite.")

    relevance_scores = 1.0 / (
        1.0 + np.exp(-np.clip(predictions, -50, 50))
    )

    relevance_matrix = relevance_scores.reshape(
        len(required_facets),
        len(passages),
    )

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
        return 0.5  # Stability is unknown with one run.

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
                raise ValueError("chunk_id must be a string or integer.")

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
