"""
Reproducible stratified E1/E2/E3 benchmark on SQuAD 2.0 validation split.

Indexes the full validation evidence corpus and evaluates a stratified sample
(equal answerable and unanswerable questions) with fixed random seed.
"""

import argparse
import json
import random
import time
from pathlib import Path

import yaml

from experiments.evaluation.runner import (
    DEFAULT_CONFIG,
    DEFAULT_DATASET,
    _summarize_strategy,
    build_evidence_store,
    evaluate_query,
    load_dataset,
    save_experiment_run,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=10, help="Samples per answerable/unanswerable class")
    parser.add_argument("--run-name", type=str, default="squad_v2_val_strat20_e1_e2_e3")
    parser.add_argument("--enable-generation", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with Path(DEFAULT_CONFIG).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    seed = int(config.get("random_seed", 42))
    all_records = load_dataset(DEFAULT_DATASET)
    print(f"Loaded {len(all_records)} SQuAD v2 validation records.", flush=True)

    rng = random.Random(seed)
    answerable = [r for r in all_records if r.get("is_answerable") is True]
    unanswerable = [r for r in all_records if r.get("is_answerable") is False]
    sample = rng.sample(answerable, args.per_class) + rng.sample(unanswerable, args.per_class)
    rng.shuffle(sample)
    print(
        f"Stratified sample: {len(sample)} records "
        f"({args.per_class} answerable, {args.per_class} unanswerable, seed={seed})",
        flush=True,
    )

    store = build_evidence_store(all_records)
    print(
        f"Indexed full validation corpus: {store.index.ntotal} unique contexts "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    strategies = ["traditional", "threshold", "confidence_aware"]
    results = {}
    summaries = {}

    for strategy in strategies:
        s_start = time.perf_counter()
        s_records = []
        for idx, rec in enumerate(sample, start=1):
            res = evaluate_query(
                rec,
                strategy,
                store,
                config,
                enable_generation=args.enable_generation,
            )
            s_records.append(res)
            if strategy == "confidence_aware" or idx in (1, len(sample)):
                print(
                    f"  [{strategy}] {idx}/{len(sample)} "
                    f"latency={res['latency_seconds']}s "
                    f"rounds={res['retrieval_rounds']} "
                    f"abstained={res['abstained']} "
                    f"ans={res['is_answerable']}",
                    flush=True,
                )
        results[strategy] = s_records
        summaries[strategy] = _summarize_strategy(s_records)
        print(f"Finished {strategy} in {time.perf_counter() - s_start:.1f}s", flush=True)

    run_result = {
        "dataset": str(DEFAULT_DATASET),
        "evaluation_records": len(sample),
        "include_unanswerable": True,
        "enable_generation": args.enable_generation,
        "indexed_evidence_count": store.index.ntotal,
        "summaries": summaries,
        "predictions": results,
    }
    run_dir = save_experiment_run(run_result, config, run_name=args.run_name)
    print(f"RUN_DIR: {run_dir}", flush=True)
    print("SUMMARIES:", json.dumps(summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
