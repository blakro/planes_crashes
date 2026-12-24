"""Model validation: performance, explainability, leakage audit and drift.

Everything an independent validation function needs to sign the model off is
produced here and written to ``reports/`` as machine-readable JSON plus figures:

* discrimination and calibration on the untouched out-of-time test set;
* the benchmark-vs-advanced comparison at a threshold frozen before test;
* global and local SHAP attributions;
* a **leakage stress test** that quantifies exactly how much apparent skill the
  quarantined narrative features would have bought;
* a **population-stability** (PSI) drift baseline for monitoring.

Usage
-----
    python -m src.evaluate
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from itertools import cycle, islice

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone as sk_clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src import config, train
from src import features as feat

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
)
LOGGER = logging.getLogger("evaluate")

PALETTE = {"champion": "#1b4965", "benchmark": "#bc4749", "accent": "#5fa8d3",
           "muted": "#8d99ae", "grid": "#e0e0e0"}


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.3, color=PALETTE["grid"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def classification_report(y_true: np.ndarray, scores: np.ndarray,
                          threshold: float) -> dict:
    """Full metric set at a *pre-committed* decision threshold."""
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predicted)), 4),
        "brier_score": round(float(brier_score_loss(y_true, scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_curves(y_true: np.ndarray, curves: dict[str, np.ndarray]) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = (PALETTE["champion"], PALETTE["benchmark"], PALETTE["accent"])
    colours = list(islice(cycle(palette), len(curves)))

    for (name, scores), colour in zip(curves.items(), colours, strict=True):
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, color=colour, lw=2,
                    label=f"{name} (AUC={roc_auc_score(y_true, scores):.3f})")
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax_pr.plot(recall, precision, color=colour, lw=2,
                   label=f"{name} (AP={average_precision_score(y_true, scores):.3f})")

    ax_roc.plot([0, 1], [0, 1], "--", color=PALETTE["muted"], lw=1, label="Chance")
    _style(ax_roc, "ROC — out-of-time test set", "False positive rate", "True positive rate")
    ax_roc.legend(loc="lower right", fontsize=9, frameon=False)

    ax_pr.axhline(y_true.mean(), ls="--", color=PALETTE["muted"], lw=1,
                  label=f"Prevalence ({y_true.mean():.3f})")
    _style(ax_pr, "Precision–Recall — out-of-time test set", "Recall", "Precision")
    ax_pr.legend(loc="lower left", fontsize=9, frameon=False)

    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                   title: str, filename: str) -> None:
    matrix = confusion_matrix(y_true, (scores >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(matrix, cmap="Blues")
    labels = ["Survivor(s)", "No survivors"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    total = matrix.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]}\n({matrix[i, j] / total:.1%})",
                    ha="center", va="center", fontsize=12,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_title(f"{title}\n(threshold = {threshold:.2f})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def plot_calibration(y_true: np.ndarray, curves: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["muted"], lw=1, label="Perfect calibration")
    palette = (PALETTE["champion"], PALETTE["benchmark"])
    for (name, scores), colour in zip(curves.items(),
                                      islice(cycle(palette), len(curves)), strict=True):
        observed, predicted = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, "o-", color=colour, lw=2, ms=5, label=name)
    _style(ax, "Calibration — out-of-time test set",
           "Mean predicted probability", "Observed frequency")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "calibration.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def _positive_class_shap(values: np.ndarray) -> np.ndarray:
    """Normalise SHAP output to ``(n_samples, n_features)`` for the positive class."""
    values = np.asarray(values)
    if values.ndim == 3:
        return values[:, :, -1]
    return values


def shap_analysis(pipeline, X_test: pd.DataFrame, test_df: pd.DataFrame,
                  champion_name: str) -> dict:
    """Global and local SHAP attributions for the champion model."""
    try:
        import shap
    except ImportError:  # pragma: no cover
        LOGGER.warning("shap not installed — skipping explainability section")
        return {"available": False}

    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    X_transformed = preprocessor.transform(X_test)
    names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    frame = pd.DataFrame(X_transformed, columns=names, index=X_test.index)

    explainer = shap.TreeExplainer(model)
    values = _positive_class_shap(explainer.shap_values(frame))

    # --- global -----------------------------------------------------------
    importance = (
        pd.Series(np.abs(values).mean(axis=0), index=names)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    top = importance.head(20)[::-1]
    ax.barh(top.index, top.to_numpy(), color=PALETTE["champion"])
    _style(ax, f"Global SHAP importance — {champion_name}",
           "Mean |SHAP value| (impact on P(no survivors))", "")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "shap_global_importance.png", dpi=150)
    plt.close(fig)

    plt.figure(figsize=(9, 7))
    shap.summary_plot(values, frame, max_display=20, show=False)
    plt.title(f"SHAP beeswarm — {champion_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "shap_beeswarm.png", dpi=150)
    plt.close()

    # --- local ------------------------------------------------------------
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[-1])

    scores = pipeline.predict_proba(X_test)[:, 1]
    picks = {
        "highest_risk": int(np.argmax(scores)),
        "lowest_risk": int(np.argmin(scores)),
        "most_uncertain": int(np.argmin(np.abs(scores - 0.5))),
    }
    local: dict[str, dict] = {}
    for label, position in picks.items():
        contributions = pd.Series(values[position], index=names)
        drivers = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
        record = test_df.iloc[position]
        local[label] = {
            "date": str(record["date"]),
            "operator": str(record["operator"]),
            "aircraft_type": str(record["aircraft_type"]),
            "location": str(record["location"]),
            "aboard": float(record["aboard"]),
            "actual_no_survivors": int(record[config.TARGET]),
            "predicted_probability": round(float(scores[position]), 4),
            "base_value": round(float(base_value), 4),
            "top_drivers": [
                {"feature": f, "shap_value": round(float(v), 4),
                 "feature_value": round(float(frame.iloc[position][f]), 3)}
                for f, v in drivers.head(8).items()
            ],
        }

        fig, ax = plt.subplots(figsize=(8.5, 5))
        subset = drivers.head(10)[::-1]
        ax.barh(subset.index, subset.to_numpy(),
                color=[PALETTE["benchmark"] if v > 0 else PALETTE["accent"]
                       for v in subset.to_numpy()])
        ax.axvline(0, color="black", lw=0.8)
        _style(ax, f"Local explanation — {label.replace('_', ' ')}\n"
                   f"{record['date']} · {str(record['operator'])[:40]} · "
                   f"P={scores[position]:.3f} (actual={int(record[config.TARGET])})",
               "SHAP contribution", "")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"shap_local_{label}.png", dpi=150)
        plt.close(fig)

    return {
        "available": True,
        "base_value": round(float(base_value), 4),
        "total_mean_abs_shap": round(float(importance.sum()), 5),
        "global_top20": [{"feature": f, "mean_abs_shap": round(float(v), 5)}
                         for f, v in importance.head(20).items()],
        "local_cases": local,
    }


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def error_analysis(test_df: pd.DataFrame, scores: np.ndarray,
                   threshold: float) -> dict:
    """Where the champion fails: by aircraft size, and its worst misses."""
    frame = test_df.assign(score=np.asarray(scores, dtype=float),
                           predicted=(scores >= threshold).astype(int))
    frame["correct"] = frame["predicted"] == frame[config.TARGET]

    by_size = (
        frame.groupby("aboard_band")
        .agg(n=("correct", "size"), actual_rate=(config.TARGET, "mean"),
             predicted_rate=("predicted", "mean"), accuracy=("correct", "mean"))
        .reindex(feat.ABOARD_BANDS).dropna()
    )
    by_size["n"] = by_size["n"].astype(int)
    misses = frame[(frame[config.TARGET] == 1) & (frame["predicted"] == 0)]

    return {
        "by_aircraft_size": by_size.round(4).reset_index().to_dict(orient="records"),
        "most_confident_misses": (
            misses.nsmallest(5, "score")[
                ["date", "operator", "aircraft_type", "aboard", "fatalities", "score"]
            ].round({"score": 4}).to_dict(orient="records")
        ),
    }


# --------------------------------------------------------------------------- #
# Leakage stress test
# --------------------------------------------------------------------------- #
def leakage_stress_test(pipeline, train_df: pd.DataFrame,
                        test_df: pd.DataFrame) -> dict:
    """Quantify the skill the quarantined narrative features would have added.

    The Summary field is written after the investigation and frequently states
    the death toll outright, so any gain it produces is an artefact of the
    label, not a signal about the flight. Measuring the gap is the evidence that
    excluding it was the right call rather than a conservative guess.
    """
    narrative = [c for c in train_df.columns
                 if c.startswith(config.NARRATIVE_FEATURE_PREFIX)]
    if not narrative:
        return {"available": False}

    columns = (list(feat.MODEL_NUMERIC_FEATURES) + narrative
               + list(feat.MODEL_CATEGORICAL_FEATURES))

    # Reuse the production preprocessor rather than rebuilding one: the only
    # difference between the two configurations must be the narrative columns
    # themselves, or the measured uplift confounds them with a preprocessing
    # change.
    leaky = Pipeline([
        ("prep", train.build_preprocessor(scale_numeric=False, extra_numeric=narrative)),
        ("model", sk_clone(pipeline.named_steps["model"])),
    ])
    leaky.fit(train_df[columns], train_df[config.TARGET])

    scores = leaky.predict_proba(test_df[columns])[:, 1]
    leaky_auc = float(roc_auc_score(test_df[config.TARGET], scores))
    clean_auc = float(roc_auc_score(
        test_df[config.TARGET],
        pipeline.predict_proba(test_df[list(feat.MODEL_FEATURES)])[:, 1],
    ))

    return {
        "available": True,
        "narrative_features_tested": len(narrative),
        "production_test_roc_auc": round(clean_auc, 4),
        "with_narrative_test_roc_auc": round(leaky_auc, 4),
        "uplift": round(leaky_auc - clean_auc, 4),
        "verdict": (
            "Narrative features are excluded from production. The uplift they "
            "produce is not usable skill: the Summary is authored after the "
            "investigation and states the outcome, so it is unavailable at "
            "scoring time and contaminated by the label."
        ),
    }


# --------------------------------------------------------------------------- #
# Drift baseline
# --------------------------------------------------------------------------- #
def population_stability_index(expected: pd.Series, actual: pd.Series,
                               bins: int = 10) -> float:
    """PSI between a reference and a current distribution.

    Convention: < 0.10 stable, 0.10–0.25 moderate shift, > 0.25 material shift.
    """
    expected = expected.dropna()
    actual = actual.dropna()
    if expected.empty or actual.empty:
        return float("nan")

    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > bins:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        expected_share = pd.cut(expected, edges).value_counts(normalize=True).sort_index()
        actual_share = pd.cut(actual, edges).value_counts(normalize=True).sort_index()
    else:
        categories = sorted(set(expected.unique()) | set(actual.unique()), key=str)
        expected_share = expected.value_counts(normalize=True).reindex(categories).fillna(0)
        actual_share = actual.value_counts(normalize=True).reindex(categories).fillna(0)

    epsilon = 1e-6
    expected_share = expected_share.to_numpy() + epsilon
    actual_share = actual_share.to_numpy() + epsilon
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


# Under an out-of-time split the calendar features are disjoint between the two
# partitions *by construction*, so their PSI is arbitrarily large and says
# nothing about drift. They are computed for completeness and flagged, never
# alerted on.
STRUCTURALLY_SHIFTED = {"year", "decade"}


def drift_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    monitored = [
        "aboard", "year", "hour", "route_legs", "has_flight_number",
        "over_water", "operator_category", "manufacturer_bloc", "region",
        "time_of_day", "aboard_band",
    ]
    rows = []
    for column in monitored:
        if column not in train_df.columns:
            continue
        psi = population_stability_index(train_df[column], test_df[column])
        if column in STRUCTURALLY_SHIFTED:
            status = "not monitored (disjoint by split design)"
        elif psi < 0.10:
            status = "stable"
        elif psi < 0.25:
            status = "moderate shift"
        else:
            status = "material shift"
        rows.append({
            "feature": column,
            "psi_train_vs_test": round(psi, 4) if np.isfinite(psi) else None,
            "status": status,
            "alertable": column not in STRUCTURALLY_SHIFTED,
        })
    alertable = [r for r in rows if r["alertable"]]
    return {
        "reference": "training partition (1908-1996)",
        "current": "out-of-time test partition (1997-2009)",
        "thresholds": {"stable": "<0.10", "moderate": "0.10-0.25", "material": ">0.25"},
        "features": rows,
        "n_material_shifts": sum(1 for r in alertable if r["status"] == "material shift"),
        "n_moderate_shifts": sum(1 for r in alertable if r["status"] == "moderate shift"),
    }


# --------------------------------------------------------------------------- #
# Descriptive analytics for the executive report
# --------------------------------------------------------------------------- #
def descriptive_insights(df: pd.DataFrame) -> dict:
    prefix = config.NARRATIVE_FEATURE_PREFIX

    by_decade = df.groupby("decade").agg(
        crashes=("aboard", "size"),
        aboard=("aboard", "sum"),
        fatalities=("fatalities", "sum"),
        ground_fatalities=("ground", "sum"),
        no_survivor_rate=(config.TARGET, "mean"),
    )
    by_decade["survival_rate"] = 1 - by_decade["fatalities"] / by_decade["aboard"]
    by_decade["mean_aboard"] = by_decade["aboard"] / by_decade["crashes"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].bar(by_decade.index, by_decade["crashes"], width=7, color=PALETTE["champion"])
    _style(axes[0], "Recorded occurrences per decade", "Decade", "Occurrences")
    axes[1].plot(by_decade.index, by_decade["survival_rate"] * 100, "o-",
                 color=PALETTE["accent"], lw=2)
    _style(axes[1], "Occupant survival rate per decade", "Decade", "Survivors / aboard (%)")
    axes[2].plot(by_decade.index, by_decade["mean_aboard"], "o-",
                 color=PALETTE["benchmark"], lw=2)
    _style(axes[2], "Mean occupants per occurrence", "Decade", "Persons aboard")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "historical_trends.png", dpi=150)
    plt.close(fig)

    phase = (
        df[df.primary_phase != "unspecified"]
        .groupby("primary_phase")
        .agg(occurrences=("aboard", "size"),
             fatalities=("fatalities", "sum"),
             aboard=("aboard", "sum"),
             no_survivor_rate=(config.TARGET, "mean"))
    )
    phase["fatality_rate"] = phase["fatalities"] / phase["aboard"]
    phase = phase.sort_values("occurrences", ascending=False)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(phase.index, phase["fatality_rate"] * 100, color=PALETTE["champion"])
    for i, (occurrences, rate) in enumerate(
            zip(phase["occurrences"], phase["fatality_rate"], strict=True)):
        ax.text(i, rate * 100 + 1, f"n={occurrences}", ha="center", fontsize=9)
    _style(ax, "Occupant fatality rate by phase of flight\n"
               "(phase inferred from investigator narrative)",
           "Phase of flight", "Fatalities / aboard (%)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "phase_of_flight.png", dpi=150)
    plt.close(fig)

    causes = {
        name.replace(f"{prefix}cause_", ""): {
            "share_of_documented_occurrences": round(
                float(df.loc[df[f"{prefix}has_summary"] == 1, name].mean()), 4),
            "no_survivor_rate": round(float(df.loc[df[name] == 1, config.TARGET].mean()), 4),
            "fatality_rate": round(
                float(df.loc[df[name] == 1, "fatalities"].sum()
                      / df.loc[df[name] == 1, "aboard"].sum()), 4),
            "occurrences": int(df[name].sum()),
        }
        for name in df.columns if name.startswith(f"{prefix}cause_")
    }

    def severity_by(column: str) -> pd.DataFrame:
        """Deaths over people aboard: the one definition used in every table."""
        table = df.groupby(column).agg(
            occurrences=("aboard", "size"), fatalities=("fatalities", "sum"),
            aboard=("aboard", "sum"), no_survivor_rate=(config.TARGET, "mean"))
        table["fatality_rate"] = table["fatalities"] / table["aboard"]
        return table

    operator = severity_by("operator_category")
    region = severity_by("region")
    over_water = severity_by("over_water")
    size = severity_by("aboard_band").reindex(feat.ABOARD_BANDS)
    manufacturers = (
        severity_by("manufacturer")
        .query("occurrences >= 40")
        .sort_values("occurrences", ascending=False)
    )

    worst = (
        df.nlargest(10, "fatalities")[
            ["date", "operator", "aircraft_type", "location", "aboard",
             "fatalities", "ground"]
        ]
    )

    return {
        "coverage": {
            "occurrences": int(len(df)),
            "period": [str(df["date"].min())[:10], str(df["date"].max())[:10]],
            "total_aboard": int(df["aboard"].sum()),
            "total_onboard_fatalities": int(df["fatalities"].sum()),
            "total_ground_fatalities": int(df["ground"].sum()),
            "overall_survival_rate": round(
                float(1 - df["fatalities"].sum() / df["aboard"].sum()), 4),
            "no_survivor_share": round(float(df[config.TARGET].mean()), 4),
        },
        "by_decade": by_decade.round(4).reset_index().to_dict(orient="records"),
        "by_phase_of_flight": phase.round(4).reset_index().to_dict(orient="records"),
        "by_aircraft_size": size.round(4).reset_index().to_dict(orient="records"),
        "by_cause": causes,
        "by_operator_category": operator.round(4).reset_index().to_dict(orient="records"),
        "by_region": region.round(4).reset_index().to_dict(orient="records"),
        "over_water": over_water.round(4).reset_index().to_dict(orient="records"),
        "by_manufacturer": manufacturers.round(4).reset_index().to_dict(orient="records"),
        "deadliest_occurrences": worst.to_dict(orient="records"),
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run() -> dict:
    summary_path = config.METRICS_DIR / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found. Run `python -m src.train`.")
    training = json.loads(summary_path.read_text())

    train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    full_df = pd.read_csv(config.FEATURES_CSV)

    champion_name, benchmark_name = training["champion"], training["benchmark"]
    champion = joblib.load(config.MODELS_DIR / f"{_slug(champion_name)}.joblib")
    benchmark = joblib.load(config.MODELS_DIR / f"{_slug(benchmark_name)}.joblib")

    X_test = test_df[list(feat.MODEL_FEATURES)]
    y_test = test_df[config.TARGET].to_numpy()
    feat.assert_no_leakage(list(X_test.columns))

    leaderboard_by_name = {row["name"]: row for row in training["leaderboard"]}
    thresholds = {name: row["decision_threshold"]
                  for name, row in leaderboard_by_name.items()}
    scores = {
        champion_name: champion.predict_proba(X_test)[:, 1],
        benchmark_name: benchmark.predict_proba(X_test)[:, 1],
    }

    LOGGER.info("Scoring on the untouched out-of-time test set (n=%d)", len(test_df))
    test_metrics = {
        name: classification_report(y_test, score, thresholds[name])
        for name, score in scores.items()
    }

    # The rejected operating point, scored on the same predictions, so the
    # dossier can show *why* F1-maximisation was not adopted.
    alternative_metrics = {
        name: classification_report(
            y_test, score, leaderboard_by_name[name]["threshold_f1_max"]
        )
        for name, score in scores.items()
        if "threshold_f1_max" in leaderboard_by_name[name]
    }
    for name, metrics in test_metrics.items():
        LOGGER.info("%-22s ROC-AUC=%.4f  PR-AUC=%.4f  F1=%.4f  recall=%.4f",
                    name, metrics["roc_auc"], metrics["pr_auc"],
                    metrics["f1"], metrics["recall"])

    plot_curves(y_test, scores)
    plot_calibration(y_test, scores)
    plot_confusion(y_test, scores[champion_name], thresholds[champion_name],
                   f"Confusion matrix — {champion_name}", "confusion_champion.png")
    plot_confusion(y_test, scores[benchmark_name], thresholds[benchmark_name],
                   f"Confusion matrix — {benchmark_name}", "confusion_benchmark.png")

    LOGGER.info("Computing SHAP attributions")
    explainability = shap_analysis(champion, X_test, test_df, champion_name)

    errors = error_analysis(test_df, scores[champion_name], thresholds[champion_name])

    LOGGER.info("Running leakage stress test")
    leakage = leakage_stress_test(champion, train_df, test_df)
    if leakage.get("available"):
        LOGGER.info("  production ROC-AUC=%.4f vs with-narrative ROC-AUC=%.4f (uplift %+.4f)",
                    leakage["production_test_roc_auc"],
                    leakage["with_narrative_test_roc_auc"], leakage["uplift"])

    LOGGER.info("Building drift baseline and descriptive insights")
    drift = drift_baseline(train_df, test_df)
    insights = descriptive_insights(full_df)

    report = {
        "champion": champion_name,
        "benchmark": benchmark_name,
        "split": training["split"],
        "cv_leaderboard": training["leaderboard"],
        "expanding_window_cv": training["expanding_window_cv"],
        "threshold_policy": training.get("threshold_policy"),
        "test_metrics": test_metrics,
        "test_metrics_at_f1_max_threshold": alternative_metrics,
        "error_analysis": errors,
        "explainability": explainability,
        "leakage_stress_test": leakage,
        "drift_baseline": drift,
        "descriptive_insights": insights,
    }
    out = config.METRICS_DIR / "evaluation_report.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    LOGGER.info("Wrote %s and %d figures", out, len(list(config.FIGURES_DIR.glob('*.png'))))
    return report


if __name__ == "__main__":
    run()
    sys.exit(0)
