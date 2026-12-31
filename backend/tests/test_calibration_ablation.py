import json

import pytest

from experiments.evaluation.ablation import (
    build_ablation_configs,
    renormalize_without,
)
from experiments.evaluation.calibration import (
    PlattCalibrator,
    evaluate_calibration,
)
from experiments.evaluation.runner import save_experiment_run


def test_platt_calibrator_and_evaluate_calibration():
    val_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    val_outcomes = [0, 0, 0, 1, 1, 1]
    test_scores = [0.15, 0.85]
    test_outcomes = [0, 1]

    cal = PlattCalibrator().fit(val_scores, val_outcomes)
    probs = cal.transform(test_scores)
    assert len(probs) == 2
    assert probs[1] > probs[0]

    report = evaluate_calibration(
        val_scores,
        val_outcomes,
        test_scores,
        test_outcomes,
        n_bins=5,
    )
    assert 0.0 <= report["brier_score"] <= 1.0
    assert 0.0 <= report["ece"] <= 1.0
    assert report["method"] == "platt_scaling"


def test_renormalize_without_component():
    weights = {
        "semantic_similarity": 0.20,
        "evidence_relevance": 0.25,
        "evidence_agreement": 0.20,
        "evidence_coverage": 0.20,
        "retrieval_stability": 0.15,
    }
    ablated = renormalize_without(weights, "evidence_agreement")
    assert ablated["evidence_agreement"] == 0.0
    assert sum(ablated.values()) == pytest.approx(1.0)


def test_build_ablation_configs_contains_expected_variants():
    base = {
        "initial_top_k": 5,
        "max_top_k": 20,
        "confidence_weights": {
            "semantic_similarity": 0.20,
            "evidence_relevance": 0.25,
            "evidence_agreement": 0.20,
            "evidence_coverage": 0.20,
            "retrieval_stability": 0.15,
        },
    }
    configs = build_ablation_configs(base)
    assert "full" in configs
    assert "without_semantic_similarity" in configs
    assert "without_evidence_relevance" in configs
    assert "without_evidence_agreement" in configs
    assert "without_evidence_coverage" in configs
    assert "without_retrieval_stability" in configs
    assert "without_adaptive_retrieval" in configs
    assert "without_abstention" in configs
    assert configs["without_adaptive_retrieval"]["max_top_k"] == 5


def test_save_experiment_run_writes_full_manifest(tmp_path):
    run_result = {
        "dataset": "dummy.jsonl",
        "evaluation_records": 1,
        "include_unanswerable": True,
        "enable_generation": False,
        "indexed_evidence_count": 3,
        "summaries": {
            "traditional": {
                "precision@5": 0.2,
                "abstention_rate": 0.0,
                "mean_latency_seconds": 0.01,
                "mean_retrieval_latency_seconds": 0.01,
                "mean_generation_latency_seconds": 0.0,
                "mean_retrieval_rounds": 1.0,
                "mean_context_size_chars": 120.0,
            }
        },
        "predictions": {
            "traditional": [
                {
                    "example_id": "ex1",
                    "question": "What?",
                    "is_answerable": True,
                    "abstained": False,
                    "evidence_status": "sufficient",
                    "answer": None,
                    "confidence": None,
                    "metrics": {"precision@5": 0.2},
                    "citations": None,
                    "retrieved_evidence_ids": ["e1"],
                    "retrieval_rounds": 1,
                    "context_size_chars": 120,
                    "retrieval_info": {"top_k": 5},
                }
            ]
        },
    }
    config = {"random_seed": 42, "initial_top_k": 5}
    run_dir = save_experiment_run(
        run_result,
        config,
        run_name="unit_test",
        output_root=tmp_path,
    )

    for filename in (
        "config.yaml",
        "environment.txt",
        "predictions.jsonl",
        "retrieved_evidence.jsonl",
        "metrics.json",
        "timings.json",
        "notes.md",
    ):
        assert (run_dir / filename).exists()

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["traditional"]["precision@5"] == pytest.approx(0.2)
