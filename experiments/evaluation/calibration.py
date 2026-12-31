from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.evaluation.metrics import (
    brier_score,
    expected_calibration_error,
)


class PlattCalibrator:
    """
    Map composite confidence scores in [0, 1] to calibrated probabilities
    using logistic (Platt) scaling fitted strictly on a validation/calibration split.
    """

    def __init__(self, random_state: int = 42) -> None:
        self._model = LogisticRegression(random_state=random_state)
        self._fitted = False

    def fit(
        self,
        scores: list[float],
        outcomes: list[int | bool],
    ) -> "PlattCalibrator":
        if len(scores) != len(outcomes):
            raise ValueError("scores and outcomes must have equal length.")
        if len(scores) < 2:
            raise ValueError("At least two calibration examples are required.")

        x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        y = np.asarray([1 if o else 0 for o in outcomes], dtype=np.int64)

        if len(np.unique(y)) < 2:
            raise ValueError(
                "Calibration outcomes must contain both positive and negative classes."
            )

        self._model.fit(x, y)
        self._fitted = True
        return self

    def transform(self, scores: list[float]) -> list[float]:
        if not self._fitted:
            raise RuntimeError("Calibrator must be fitted before transform().")
        if not scores:
            return []

        x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        probs = self._model.predict_proba(x)[:, 1]
        return [float(np.clip(p, 0.0, 1.0)) for p in probs]


def evaluate_calibration(
    validation_scores: list[float],
    validation_outcomes: list[int | bool],
    test_scores: list[float],
    test_outcomes: list[int | bool],
    n_bins: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Fit Platt scaling on validation data and report Brier Score and ECE
    on untouched test data.
    """
    calibrator = PlattCalibrator(random_state=random_state).fit(
        validation_scores,
        validation_outcomes,
    )
    calibrated_probs = calibrator.transform(test_scores)

    return {
        "method": "platt_scaling",
        "n_bins": n_bins,
        "validation_count": len(validation_scores),
        "test_count": len(test_scores),
        "brier_score": brier_score(calibrated_probs, test_outcomes),
        "ece": expected_calibration_error(
            calibrated_probs,
            test_outcomes,
            n_bins=n_bins,
        ),
        "calibrated_probabilities": calibrated_probs,
    }
