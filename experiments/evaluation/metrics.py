from typing import Any
import math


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
