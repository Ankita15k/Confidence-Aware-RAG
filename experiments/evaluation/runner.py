import json
import time
from pathlib import Path
from typing import Any

import yaml

from backend.app.services.retrieval import index_chunks
from backend.app.services.vector_store import VectorStore
from backend.app.strategies.traditional import traditional_retrieve
from backend.app.strategies.threshold import threshold_retrieve
from backend.app.strategies.confidence_aware import confidence_aware_retrieve
from experiments.evaluation.metrics import retrieval_metrics, aggregate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data/processed/squad_v2/validation.jsonl"
DEFAULT_CONFIG = PROJECT_ROOT / "experiments/configs/base.yaml"


def load_dataset(path: str | Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    records = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not record.get("question") or not record.get("evidence_ids"):
                continue

            records.append(record)

    return records


def build_evidence_store(
    records: list[dict[str, Any]],
) -> VectorStore:
    evidence = {}

    for record in records:
        evidence_id = record["evidence_ids"][0]
        context = record.get("context", "").strip()

        if context:
            evidence[evidence_id] = context

    if not evidence:
        raise ValueError("No evidence contexts found.")

    chunks = [
        {
            "chunk_id": evidence_id,
            "evidence_id": evidence_id,
            "text": context,
        }
        for evidence_id, context in evidence.items()
    ]

    store = VectorStore()
    index_chunks(chunks, store)

    return store


def run_strategy(
    strategy: str,
    query: str,
    store: VectorStore,
    config: dict[str, Any],
) -> dict[str, Any]:
    if strategy == "traditional":
        return traditional_retrieve(
            query, store, top_k=config["initial_top_k"]
        )

    if strategy == "threshold":
        return threshold_retrieve(
            query,
            store,
            top_k=config["initial_top_k"],
            similarity_threshold=config["similarity_threshold"],
        )

    if strategy == "confidence_aware":
        return confidence_aware_retrieve(
            query,
            store,
            required_facets=[query],
            initial_top_k=config["initial_top_k"],
            max_top_k=config["max_top_k"],
            confidence_threshold=config["confidence_threshold"],
        )

    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_query(
    record: dict[str, Any],
    strategy: str,
    store: VectorStore,
    config: dict[str, Any],
) -> dict[str, Any]:
    start = time.perf_counter()

    output = run_strategy(
        strategy,
        record["question"],
        store,
        config,
    )

    latency = time.perf_counter() - start

    metrics = retrieval_metrics(
        output["results"],
        set(record["evidence_ids"]),
        k=config["initial_top_k"],
    )

    return {
        "example_id": record["example_id"],
        "question": record["question"],
        "strategy": strategy,
        "metrics": metrics,
        "latency_seconds": round(latency, 6),
        "retrieved_evidence_ids": [
            result["metadata"].get("evidence_id")
            for result in output["results"]
        ],
        "retrieval_info": output.get("retrieval_info", {}),
        "confidence": output.get("confidence"),
    }


def run_evaluation(
    limit: int | None = 10,
    dataset_path: str | Path = DEFAULT_DATASET,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    all_records = load_dataset(dataset_path)

    # Index the complete validation evidence corpus.
    store = build_evidence_store(all_records)

    # Evaluate answerable questions only.
    records = [
        record for record in all_records
        if record.get("is_answerable") is True
    ]

    if limit is not None:
        records = records[:limit]

    if not records:
        raise ValueError("No evaluation records found.")

    strategies = [
        "traditional",
        "threshold",
        "confidence_aware",
    ]

    results = {}
    summaries = {}

    for strategy in strategies:
        strategy_records = []

        for record in records:
            strategy_records.append(
                evaluate_query(record, strategy, store, config)
            )

        results[strategy] = strategy_records

        summaries[strategy] = aggregate_metrics(
            [item["metrics"] for item in strategy_records]
        )

        summaries[strategy]["mean_latency_seconds"] = round(
            sum(item["latency_seconds"] for item in strategy_records)
            / len(strategy_records),
            6,
        )

    return {
        "dataset": str(dataset_path),
        "evaluation_records": len(records),
        "indexed_evidence_count": store.index.ntotal,
        "summaries": summaries,
        "predictions": results,
    }
