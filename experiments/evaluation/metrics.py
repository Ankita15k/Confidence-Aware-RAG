from collections import Counter
import math
import re
import string
from typing import Any


def normalize_answer(text: str) -> str:
    """Normalize answers following standard SQuAD EM/F1 preprocessing."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def exact_match_score(prediction: str, references: list[str]) -> float:
    """Return 1.0 if normalized prediction matches any reference, else 0.0."""
    if not references:
        raise ValueError("References cannot be empty.")

    normalized_pred = normalize_answer(prediction)
    return float(
        any(normalized_pred == normalize_answer(ref) for ref in references)
    )


def token_f1_score(prediction: str, references: list[str]) -> float:
    """Return maximum token-level F1 score across reference answers."""
    if not references:
        raise ValueError("References cannot be empty.")

    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0

    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred_tokens and not ref_tokens:
            return 1.0
        if not pred_tokens or not ref_tokens:
            continue

        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue

        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1

    return best_f1


def answer_metrics(prediction: str, references: list[str]) -> dict[str, float]:
    """Compute Exact Match and Token-level F1 for a single prediction."""
    return {
        "exact_match": exact_match_score(prediction, references),
        "token_f1": token_f1_score(prediction, references),
    }


def abstention_rate(abstained_flags: list[bool]) -> float:
    """Fraction of queries for which the system abstained."""
    if not abstained_flags:
        raise ValueError("abstained_flags cannot be empty.")
    return sum(1 for flag in abstained_flags if flag) / len(abstained_flags)


def selective_risk(
    abstained_flags: list[bool],
    correct_flags: list[bool],
) -> float | None:
    """
    Error rate among answered (non-abstained) queries.
    Returns None if the system abstained on every query.
    """
    if len(abstained_flags) != len(correct_flags):
        raise ValueError("abstained_flags and correct_flags must match length.")
    if not abstained_flags:
        raise ValueError("Input lists cannot be empty.")

    answered = [
        correct
        for abstained, correct in zip(abstained_flags, correct_flags)
        if not abstained
    ]
    if not answered:
        return None

    errors = sum(1 for correct in answered if not correct)
    return errors / len(answered)


def answer_support_rate(
    answer: str,
    evidence_texts: list[str],
) -> float:
    """
    Lightweight lexical proxy measuring the fraction of normalized content
    tokens in the answer that appear in the supplied evidence texts.

    Note: Not a substitute for NLI entailment or human support annotation.
    """
    answer_tokens = normalize_answer(answer).split()
    if not answer_tokens:
        return 0.0

    evidence_vocab: set[str] = set()
    for text in evidence_texts:
        evidence_vocab.update(normalize_answer(text).split())

    if not evidence_vocab:
        return 0.0

    supported = sum(1 for token in answer_tokens if token in evidence_vocab)
    return supported / len(answer_tokens)


def brier_score(
    probabilities: list[float],
    outcomes: list[int | bool],
) -> float:
    """Mean squared error between calibrated probabilities and binary outcomes."""
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length.")
    if not probabilities:
        raise ValueError("Inputs cannot be empty.")

    total = 0.0
    for prob, outcome in zip(probabilities, outcomes):
        if not 0.0 <= prob <= 1.0:
            raise ValueError("Probabilities must be in [0, 1].")
        y = 1.0 if outcome else 0.0
        total += (prob - y) ** 2

    return total / len(probabilities)


def expected_calibration_error(
    probabilities: list[float],
    outcomes: list[int | bool],
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE) over equal-width bins in [0, 1].
    Should only be computed after calibrating confidence scores on a held-out
    validation split.
    """
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length.")
    if not probabilities:
        raise ValueError("Inputs cannot be empty.")
    if n_bins <= 0:
        raise ValueError("n_bins must be greater than zero.")

    for prob in probabilities:
        if not 0.0 <= prob <= 1.0:
            raise ValueError("Probabilities must be in [0, 1].")

    n = len(probabilities)
    ece = 0.0

    for bin_idx in range(n_bins):
        low = bin_idx / n_bins
        high = (bin_idx + 1) / n_bins
        if bin_idx == n_bins - 1:
            members = [
                (p, 1.0 if y else 0.0)
                for p, y in zip(probabilities, outcomes)
                if low <= p <= high
            ]
        else:
            members = [
                (p, 1.0 if y else 0.0)
                for p, y in zip(probabilities, outcomes)
                if low <= p < high
            ]

        if not members:
            continue

        avg_conf = sum(p for p, _ in members) / len(members)
        avg_acc = sum(y for _, y in members) / len(members)
        ece += (len(members) / n) * abs(avg_conf - avg_acc)

    return ece


def retrieval_metrics(
    results: list[dict[str, Any]],
    relevant_evidence_ids: set[str],
    k: int = 5,
) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_evidence_ids:
        raise ValueError("Relevant evidence IDs cannot be empty.")

    retrieved_ids = [
        result.get("metadata", {}).get("evidence_id")
        for result in results[:k]
    ]

    relevant = [
        evidence_id
        for evidence_id in retrieved_ids
        if evidence_id in relevant_evidence_ids
    ]

    precision = len(relevant) / k
    recall = len(set(relevant)) / len(relevant_evidence_ids)

    reciprocal_rank = 0.0
    for rank, evidence_id in enumerate(retrieved_ids, start=1):
        if evidence_id in relevant_evidence_ids:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, evidence_id in enumerate(retrieved_ids, start=1)
        if evidence_id in relevant_evidence_ids
    )

    ideal_relevant = min(len(relevant_evidence_ids), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": ndcg,
    }


def aggregate_metrics(
    records: list[dict[str, float]],
) -> dict[str, float]:
    if not records:
        raise ValueError("Cannot aggregate an empty metric list.")

    metric_names = records[0].keys()

    return {
        name: sum(record[name] for record in records) / len(records)
        for name in metric_names
    }
