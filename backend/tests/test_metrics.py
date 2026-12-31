import pytest

from experiments.evaluation.metrics import retrieval_metrics, aggregate_metrics


def make_result(evidence_id):
    return {"metadata": {"evidence_id": evidence_id}}


def test_retrieval_metrics_exact_values():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
        make_result("D"),
    ]

    metrics = retrieval_metrics(
        results,
        relevant_evidence_ids={"B", "D"},
        k=4,
    )

    assert metrics["precision@4"] == pytest.approx(0.5)
    assert metrics["recall@4"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["ndcg@4"] == pytest.approx(
        (1 / 1.5849625007 + 1 / 2.3219280949)
        / (1 + 1 / 1.5849625007)
    )


def test_retrieval_metrics_with_no_relevant_results():
    results = [make_result("A"), make_result("B")]

    metrics = retrieval_metrics(
        results,
        relevant_evidence_ids={"C"},
        k=2,
    )

    assert metrics["precision@2"] == 0.0
    assert metrics["recall@2"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["ndcg@2"] == 0.0


def test_precision_uses_requested_k_when_fewer_results_returned():
    results = [make_result("A")]

    metrics = retrieval_metrics(
        results,
        relevant_evidence_ids={"A"},
        k=5,
    )

    assert metrics["precision@5"] == pytest.approx(0.2)
    assert metrics["recall@5"] == pytest.approx(1.0)
    assert metrics["mrr"] == 1.0


def test_recall_counts_unique_relevant_evidence_ids():
    results = [
        make_result("A"),
        make_result("A"),
        make_result("B"),
    ]

    metrics = retrieval_metrics(
        results,
        relevant_evidence_ids={"A", "B"},
        k=3,
    )

    assert metrics["recall@3"] == 1.0


def test_retrieval_metrics_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be greater than zero"):
        retrieval_metrics([make_result("A")], {"A"}, k=0)


def test_retrieval_metrics_rejects_empty_relevant_ids():
    with pytest.raises(ValueError, match="Relevant evidence IDs cannot be empty"):
        retrieval_metrics([make_result("A")], set(), k=5)


def test_aggregate_metrics_calculates_macro_average():
    records = [
        {"precision@5": 0.2, "recall@5": 0.4},
        {"precision@5": 0.6, "recall@5": 0.8},
    ]

    metrics = aggregate_metrics(records)

    assert metrics["precision@5"] == pytest.approx(0.4)
    assert metrics["recall@5"] == pytest.approx(0.6)


def test_aggregate_metrics_rejects_empty_records():
    with pytest.raises(ValueError, match="Cannot aggregate an empty metric list"):
        aggregate_metrics([])


def test_answer_quality_metrics_em_and_f1():
    from experiments.evaluation.metrics import (
        answer_metrics,
        exact_match_score,
        token_f1_score,
    )

    assert exact_match_score("The Paris!", ["Paris"]) == 1.0
    assert exact_match_score("Lyon", ["Paris"]) == 0.0
    assert token_f1_score("quick brown fox", ["brown fox"]) == pytest.approx(0.8)

    result = answer_metrics("the quick brown fox", ["quick brown fox"])
    assert result["exact_match"] == 1.0
    assert result["token_f1"] == 1.0


def test_reliability_metrics():
    from experiments.evaluation.metrics import (
        abstention_rate,
        answer_support_rate,
        selective_risk,
    )

    assert abstention_rate([True, False, True, False]) == pytest.approx(0.5)
    assert selective_risk([True, False, False], [False, True, False]) == pytest.approx(0.5)
    assert selective_risk([True, True], [False, False]) is None
    assert answer_support_rate(
        "RAG uses FAISS retrieval",
        ["FAISS supports vector retrieval for RAG systems."],
    ) == pytest.approx(0.75)


def test_calibration_metrics():
    from experiments.evaluation.metrics import (
        brier_score,
        expected_calibration_error,
    )

    assert brier_score([0.9, 0.1], [1, 0]) == pytest.approx(0.01)
    assert expected_calibration_error([0.0, 1.0], [0, 1], n_bins=2) == pytest.approx(0.0)
