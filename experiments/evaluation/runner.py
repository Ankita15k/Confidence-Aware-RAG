from datetime import datetime, timezone
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from backend.app.services.generation import generate_answer
from backend.app.services.retrieval import index_chunks
from backend.app.services.vector_store import VectorStore
from backend.app.strategies.confidence_aware import confidence_aware_retrieve
from backend.app.strategies.threshold import threshold_retrieve
from backend.app.strategies.traditional import traditional_retrieve
from experiments.evaluation.metrics import (
    abstention_rate,
    aggregate_metrics,
    answer_metrics,
    answer_support_rate,
    retrieval_metrics,
    selective_risk,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data/processed/squad_v2/validation.jsonl"
DEFAULT_CONFIG = PROJECT_ROOT / "experiments/configs/base.yaml"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "experiments/runs"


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
    enable_generation: bool = False,
) -> dict[str, Any]:
    total_start = time.perf_counter()

    retrieval_start = time.perf_counter()
    output = run_strategy(
        strategy,
        record["question"],
        store,
        config,
    )
    retrieval_latency = time.perf_counter() - retrieval_start

    results = output.get("results", [])
    is_answerable = bool(record.get("is_answerable", True))
    abstained = bool(output.get("abstained", len(results) == 0))
    evidence_status = output.get(
        "evidence_status",
        "insufficient" if abstained else "sufficient",
    )

    metrics: dict[str, float] = {}
    if is_answerable and record.get("evidence_ids"):
        metrics.update(
            retrieval_metrics(
                results,
                set(record["evidence_ids"]),
                k=config["initial_top_k"],
            )
        )

    generated_answer = ""
    generation_latency = 0.0
    citation_info: dict[str, Any] = {}
    evidence_texts = [
        item.get("metadata", {}).get("text", "")
        for item in results
        if isinstance(item.get("metadata"), dict)
    ]
    context_size_chars = sum(len(text) for text in evidence_texts)

    if enable_generation:
        if abstained:
            generated_answer = (
                "Insufficient evidence was retrieved to answer this question."
            )
        else:
            gen_start = time.perf_counter()
            gen_result = generate_answer(record["question"], results)
            generation_latency = time.perf_counter() - gen_start
            generated_answer = gen_result.get("answer", "")
            abstained = bool(gen_result.get("abstained", abstained))
            citation_info = {
                "cited_source_ids": gen_result.get("cited_source_ids", []),
                "invalid_citations": gen_result.get("invalid_citations", []),
                "citations_valid": gen_result.get("citations_valid", True),
            }

        if is_answerable and record.get("answers") and not abstained:
            metrics.update(answer_metrics(generated_answer, record["answers"]))
            metrics["answer_support_rate"] = answer_support_rate(
                generated_answer,
                evidence_texts,
            )

    total_latency = time.perf_counter() - total_start

    retrieval_info = output.get("retrieval_info", {})
    retrieval_rounds = int(
        output.get(
            "retrieval_rounds",
            retrieval_info.get("retrieval_rounds", 1),
        )
    )

    return {
        "example_id": record["example_id"],
        "question": record["question"],
        "is_answerable": is_answerable,
        "strategy": strategy,
        "abstained": abstained,
        "evidence_status": evidence_status,
        "answer": generated_answer if enable_generation else None,
        "metrics": metrics,
        "latency_seconds": round(total_latency, 6),
        "retrieval_latency_seconds": round(retrieval_latency, 6),
        "generation_latency_seconds": round(generation_latency, 6),
        "retrieval_rounds": retrieval_rounds,
        "context_size_chars": context_size_chars,
        "retrieved_evidence_ids": [
            item.get("metadata", {}).get("evidence_id")
            for item in results
            if isinstance(item.get("metadata"), dict)
        ],
        "retrieval_info": retrieval_info,
        "confidence": output.get("confidence"),
        "citations": citation_info if citation_info else None,
    }


def _summarize_strategy(
    strategy_records: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    retrieval_keys = [
        item["metrics"]
        for item in strategy_records
        if any(k.startswith(("precision@", "recall@", "ndcg@")) or k == "mrr" for k in item["metrics"])
    ]
    if retrieval_keys:
        common_retrieval = {
            k: v
            for k, v in retrieval_keys[0].items()
            if k.startswith(("precision@", "recall@", "ndcg@")) or k == "mrr"
        }
        filtered_retrieval = [
            {k: rec[k] for k in common_retrieval if k in rec}
            for rec in retrieval_keys
        ]
        summary.update(aggregate_metrics(filtered_retrieval))

    answer_keys = ("exact_match", "token_f1", "answer_support_rate")
    answer_records = [
        {k: item["metrics"][k] for k in answer_keys if k in item["metrics"]}
        for item in strategy_records
        if any(k in item["metrics"] for k in answer_keys)
    ]
    if answer_records:
        summary.update(aggregate_metrics(answer_records))

    abstained_flags = [bool(item["abstained"]) for item in strategy_records]
    summary["abstention_rate"] = round(abstention_rate(abstained_flags), 6)

    correct_flags = [
        bool(item["metrics"].get("exact_match", 0.0) >= 1.0)
        if item.get("is_answerable")
        else bool(item["abstained"])
        for item in strategy_records
    ]
    has_answer_eval = any("exact_match" in item["metrics"] for item in strategy_records)
    if has_answer_eval:
        summary["selective_risk"] = selective_risk(abstained_flags, correct_flags)

    count = len(strategy_records)
    summary["mean_latency_seconds"] = round(
        sum(item["latency_seconds"] for item in strategy_records) / count,
        6,
    )
    summary["mean_retrieval_latency_seconds"] = round(
        sum(item["retrieval_latency_seconds"] for item in strategy_records) / count,
        6,
    )
    summary["mean_generation_latency_seconds"] = round(
        sum(item["generation_latency_seconds"] for item in strategy_records) / count,
        6,
    )
    summary["mean_retrieval_rounds"] = round(
        sum(item["retrieval_rounds"] for item in strategy_records) / count,
        4,
    )
    summary["mean_context_size_chars"] = round(
        sum(item["context_size_chars"] for item in strategy_records) / count,
        2,
    )

    return summary


def run_evaluation(
    limit: int | None = 10,
    dataset_path: str | Path = DEFAULT_DATASET,
    config_path: str | Path = DEFAULT_CONFIG,
    include_unanswerable: bool = True,
    enable_generation: bool = False,
    save_run: bool = False,
    run_name: str | None = None,
    output_root: str | Path = DEFAULT_RUNS_DIR,
) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    all_records = load_dataset(dataset_path)

    # Index the complete evidence corpus for fair retrieval evaluation.
    store = build_evidence_store(all_records)

    if include_unanswerable:
        records = list(all_records)
    else:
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

    results: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for strategy in strategies:
        strategy_records = [
            evaluate_query(
                record,
                strategy,
                store,
                config,
                enable_generation=enable_generation,
            )
            for record in records
        ]

        results[strategy] = strategy_records
        summaries[strategy] = _summarize_strategy(strategy_records)

    run_result: dict[str, Any] = {
        "dataset": str(dataset_path),
        "evaluation_records": len(records),
        "include_unanswerable": include_unanswerable,
        "enable_generation": enable_generation,
        "indexed_evidence_count": store.index.ntotal,
        "summaries": summaries,
        "predictions": results,
    }

    if save_run:
        run_dir = save_experiment_run(
            run_result=run_result,
            config=config,
            run_name=run_name,
            output_root=output_root,
        )
        run_result["run_dir"] = str(run_dir)

    return run_result


def _get_git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
    except OSError:
        pass
    return "unknown"


def save_experiment_run(
    run_result: dict[str, Any],
    config: dict[str, Any],
    run_name: str | None = None,
    output_root: str | Path = DEFAULT_RUNS_DIR,
) -> Path:
    """
    Persist a reproducible experiment run following Handbook §14.8:
    config.yaml, environment.txt, predictions.jsonl, retrieved_evidence.jsonl,
    metrics.json, timings.json, and notes.md.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    folder_name = f"{timestamp}_{run_name}" if run_name else timestamp
    run_dir = Path(output_root) / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    env_lines = [
        f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}",
        f"git_commit: {_get_git_commit()}",
        f"python: {sys.version.replace(chr(10), ' ')}",
        f"platform: {platform.platform()}",
        f"random_seed: {config.get('random_seed', 'unspecified')}",
        f"dataset: {run_result.get('dataset')}",
        f"evaluation_records: {run_result.get('evaluation_records')}",
        f"indexed_evidence_count: {run_result.get('indexed_evidence_count')}",
    ]
    (run_dir / "environment.txt").write_text(
        "\n".join(env_lines) + "\n",
        encoding="utf-8",
    )

    with (
        (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as pred_file,
        (run_dir / "retrieved_evidence.jsonl").open("w", encoding="utf-8") as ev_file,
    ):
        for strategy, items in run_result.get("predictions", {}).items():
            for item in items:
                pred_record = {
                    "strategy": strategy,
                    "example_id": item.get("example_id"),
                    "question": item.get("question"),
                    "is_answerable": item.get("is_answerable"),
                    "abstained": item.get("abstained"),
                    "evidence_status": item.get("evidence_status"),
                    "answer": item.get("answer"),
                    "confidence": item.get("confidence"),
                    "metrics": item.get("metrics"),
                    "citations": item.get("citations"),
                }
                pred_file.write(json.dumps(pred_record) + "\n")

                ev_record = {
                    "strategy": strategy,
                    "example_id": item.get("example_id"),
                    "retrieved_evidence_ids": item.get("retrieved_evidence_ids"),
                    "retrieval_rounds": item.get("retrieval_rounds"),
                    "context_size_chars": item.get("context_size_chars"),
                    "retrieval_info": item.get("retrieval_info"),
                }
                ev_file.write(json.dumps(ev_record) + "\n")

    summaries = run_result.get("summaries", {})
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2)

    timings = {
        strategy: {
            "mean_latency_seconds": summary.get("mean_latency_seconds"),
            "mean_retrieval_latency_seconds": summary.get(
                "mean_retrieval_latency_seconds"
            ),
            "mean_generation_latency_seconds": summary.get(
                "mean_generation_latency_seconds"
            ),
            "mean_retrieval_rounds": summary.get("mean_retrieval_rounds"),
            "mean_context_size_chars": summary.get("mean_context_size_chars"),
        }
        for strategy, summary in summaries.items()
    }
    with (run_dir / "timings.json").open("w", encoding="utf-8") as file:
        json.dump(timings, file, indent=2)

    notes = (
        f"# Experiment Run Notes\n\n"
        f"- **Run ID:** `{folder_name}`\n"
        f"- **Dataset:** `{run_result.get('dataset')}`\n"
        f"- **Records:** {run_result.get('evaluation_records')}\n"
        f"- **Include Unanswerable:** {run_result.get('include_unanswerable')}\n"
        f"- **Generation Enabled:** {run_result.get('enable_generation')}\n"
    )
    (run_dir / "notes.md").write_text(notes, encoding="utf-8")

    return run_dir
