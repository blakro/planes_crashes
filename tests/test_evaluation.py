"""Tests for the operating point, metric reporting and drift instrumentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, evaluate, train


# --------------------------------------------------------------------------- #
# Operating point
# --------------------------------------------------------------------------- #
def _separable_scores(n: int = 400, prevalence: float = 0.67, noise: float = 0.25):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < prevalence).astype(int)
    scores = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(0, noise, n), 0.001, 0.999)
    return y, scores


def test_youden_threshold_beats_f1_threshold_on_balanced_accuracy():
    """The reason ``THRESHOLD_POLICY`` is "youden" rather than F1-maximisation.

    At this dataset's prevalence, F1-maximisation slides the cut-off down until
    almost everything is predicted positive; balanced accuracy is what exposes
    it, because unlike F1 it counts true negatives.
    """
    from sklearn.metrics import balanced_accuracy_score

    y, scores = _separable_scores()
    f1_cut, _ = train.best_f1_threshold(y, scores)
    youden_cut, _ = train.youden_threshold(y, scores)

    assert youden_cut > f1_cut, "Youden should sit above the F1-optimal cut-off here"
    assert (
        balanced_accuracy_score(y, (scores >= youden_cut).astype(int))
        > balanced_accuracy_score(y, (scores >= f1_cut).astype(int))
    )


def test_youden_threshold_is_a_usable_probability():
    y, scores = _separable_scores()
    cut, j = train.youden_threshold(y, scores)
    assert 0.0 < cut <= 1.0
    assert np.isfinite(cut)
    assert 0.0 <= j <= 1.0


def test_youden_threshold_on_a_useless_score_yields_no_separation():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    j = train.youden_threshold(y, np.full(500, 0.67))[1]
    assert j == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Metric reporting
# --------------------------------------------------------------------------- #
def test_classification_report_is_internally_consistent():
    y, scores = _separable_scores()
    report = evaluate.classification_report(y, scores, threshold=0.5)
    matrix = report["confusion_matrix"]

    assert matrix["tp"] + matrix["fn"] == int(y.sum())
    assert sum(matrix.values()) == len(y)
    assert report["recall"] == pytest.approx(
        matrix["tp"] / (matrix["tp"] + matrix["fn"]), abs=1e-3
    )
    assert report["precision"] == pytest.approx(
        matrix["tp"] / (matrix["tp"] + matrix["fp"]), abs=1e-3
    )
    assert 0 <= report["roc_auc"] <= 1
    assert 0 <= report["brier_score"] <= 1


def test_classification_report_threshold_is_honoured():
    y, scores = _separable_scores()
    permissive = evaluate.classification_report(y, scores, threshold=0.05)
    strict = evaluate.classification_report(y, scores, threshold=0.95)
    assert permissive["recall"] > strict["recall"]


# --------------------------------------------------------------------------- #
# Drift
# --------------------------------------------------------------------------- #
def test_psi_is_zero_for_identical_distributions():
    series = pd.Series(np.random.default_rng(2).normal(size=2000))
    assert evaluate.population_stability_index(series, series.copy()) == pytest.approx(
        0.0, abs=1e-6
    )


def test_psi_grows_with_a_shifted_distribution():
    rng = np.random.default_rng(3)
    reference = pd.Series(rng.normal(0, 1, 4000))
    mild = pd.Series(rng.normal(0.2, 1, 4000))
    severe = pd.Series(rng.normal(2.5, 1, 4000))
    assert (evaluate.population_stability_index(reference, mild)
            < evaluate.population_stability_index(reference, severe))
    assert evaluate.population_stability_index(reference, severe) > 0.25


def test_psi_handles_categoricals_and_unseen_categories():
    reference = pd.Series(["a"] * 90 + ["b"] * 10)
    current = pd.Series(["a"] * 50 + ["b"] * 30 + ["c"] * 20)   # "c" is unseen
    psi = evaluate.population_stability_index(reference, current)
    assert np.isfinite(psi) and psi > 0.25


def test_calendar_features_are_flagged_rather_than_alerted_on():
    """PSI on ``year`` is infinite by construction under an out-of-time split."""
    train_df = pd.DataFrame({"year": range(1950, 1990), "aboard": range(40)})
    test_df = pd.DataFrame({"year": range(1990, 2010), "aboard": range(20)})
    baseline = evaluate.drift_baseline(train_df, test_df)
    year_row = next(r for r in baseline["features"] if r["feature"] == "year")
    assert year_row["alertable"] is False
    assert "split design" in year_row["status"]
    aboard_row = next(r for r in baseline["features"] if r["feature"] == "aboard")
    assert aboard_row["alertable"] is True


# --------------------------------------------------------------------------- #
# Reproducibility of the shipped artefacts
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (config.METRICS_DIR / "evaluation_report.json").exists(),
                    reason="evaluation not run — run `python -m src.evaluate`")
def test_shipped_report_documents_the_adopted_operating_point():
    import json

    report = json.loads((config.METRICS_DIR / "evaluation_report.json").read_text())
    assert report["threshold_policy"] == config.THRESHOLD_POLICY
    assert report["test_metrics"], "no test metrics recorded"
    assert report["leakage_stress_test"]["available"] is True
    # The quarantine has to be demonstrated, not merely asserted.
    assert "uplift" in report["leakage_stress_test"]
