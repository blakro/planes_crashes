"""Model training: benchmark vs advanced, with an auditable split protocol.

Protocol
--------
1. **Out-of-time split** (primary). Train on every occurrence before
   ``config.SPLIT_YEAR``, test on everything from that year onward. This is the
   only split that answers the deployment question — *does a model fitted on
   history generalise to flights it has never seen?* — and it makes temporal
   leakage structurally impossible.
2. **Stratified 5-fold CV inside the training partition** for model selection
   and hyper-parameter search. Every transformer is fitted inside the fold, so
   one-hot vocabularies and imputation values never see the validation rows.
3. **Expanding-window CV** as a robustness check, reported in the dossier.
4. **Decision threshold** is chosen on out-of-fold training predictions and then
   frozen before the test set is touched.

Usage
-----
    python -m src.train
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone as sk_clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src import features as feat

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
)
LOGGER = logging.getLogger("train")

N_JOBS = max(1, os.cpu_count() or 1)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def temporal_split(
    df: pd.DataFrame, split_year: int = config.SPLIT_YEAR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-time partition: strictly-before vs on-or-after ``split_year``."""
    train = df[df["year"] < split_year].copy()
    test = df[df["year"] >= split_year].copy()
    if train.empty or test.empty:
        raise ValueError(f"split_year={split_year} produces an empty partition")
    return train, test


def assert_temporal_integrity(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Guarantee the two partitions are disjoint and correctly ordered in time."""
    if train["year"].max() >= test["year"].min():
        raise ValueError(
            "Temporal leakage: training partition overlaps the test partition "
            f"(train max year {train['year'].max()}, test min year {test['year'].min()})"
        )
    overlap = set(train.index) & set(test.index)
    if overlap:
        raise ValueError(f"{len(overlap)} rows appear in both partitions")


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor(
    scale_numeric: bool, extra_numeric: Sequence[str] = ()
) -> ColumnTransformer:
    """Column transformer fitted *inside* each fold — never on the full data.

    ``min_frequency=10`` collapses the long tail of one-off operators and
    countries into an ``infrequent`` bucket, which both controls dimensionality
    and stops the model memorising a single historical carrier.

    ``extra_numeric`` exists solely for the leakage stress test in
    ``evaluate.py``, which must reproduce this preprocessing exactly and differ
    only by the columns under test — otherwise the measured uplift would
    confound the narrative features with a preprocessing difference.
    """
    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps),
             list(feat.MODEL_NUMERIC_FEATURES) + list(extra_numeric)),
            ("cat", categorical, list(feat.MODEL_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def candidate_models(y_train: np.ndarray) -> dict[str, dict]:
    """Return ``{name: {estimator, param_grid, tier, scale_numeric}}``.

    ``scale_pos_weight`` is set from the observed class ratio so the boosted
    models see the same balancing treatment as ``class_weight="balanced"`` gives
    the linear and tree benchmarks.
    """
    negative, positive = int((y_train == 0).sum()), int((y_train == 1).sum())
    pos_weight = negative / max(positive, 1)

    zoo: dict[str, dict] = {
        "Baseline (majority class)": {
            "estimator": DummyClassifier(strategy="prior"),
            "param_grid": {},
            "tier": "baseline",
            "scale_numeric": False,
        },
        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=2000, class_weight="balanced",
                random_state=config.RANDOM_STATE,
            ),
            "param_grid": {"model__C": [0.05, 0.3, 1.0, 3.0]},
            "tier": "benchmark",
            "scale_numeric": True,
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                class_weight="balanced", random_state=config.RANDOM_STATE,
            ),
            "param_grid": {
                "model__max_depth": [4, 6, 10],
                "model__min_samples_leaf": [10, 30, 60],
            },
            "tier": "benchmark",
            "scale_numeric": False,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=400, class_weight="balanced_subsample",
                n_jobs=1, random_state=config.RANDOM_STATE,
            ),
            "param_grid": {
                "model__max_depth": [8, 14, None],
                "model__min_samples_leaf": [1, 5, 15],
            },
            "tier": "advanced",
            "scale_numeric": False,
        },
    }

    if HAS_XGB:
        zoo["XGBoost"] = {
            "estimator": XGBClassifier(
                n_estimators=400, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss",
                scale_pos_weight=pos_weight, tree_method="hist",
                random_state=config.RANDOM_STATE, n_jobs=1,
            ),
            "param_grid": {
                "model__max_depth": [3, 5, 7],
                "model__min_child_weight": [1, 5, 20],
                "model__reg_lambda": [1.0, 5.0],
            },
            "tier": "advanced",
            "scale_numeric": False,
        }
    if HAS_LGBM:
        zoo["LightGBM"] = {
            "estimator": LGBMClassifier(
                n_estimators=500, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, scale_pos_weight=pos_weight,
                random_state=config.RANDOM_STATE, n_jobs=1, verbose=-1,
            ),
            "param_grid": {
                "model__num_leaves": [15, 31, 63],
                "model__min_child_samples": [10, 30, 60],
            },
            "tier": "advanced",
            "scale_numeric": False,
        }
    return zoo


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #
def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Grid-search the probability cut-off that maximises F1 out of fold."""
    grid = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, (y_score >= t).astype(int), zero_division=0) for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Cut-off maximising Youden's J = sensitivity + specificity - 1.

    F1 ignores true negatives, so at this dataset's 67% prevalence the F1-optimal
    cut-off collapses towards "predict positive for everything" — high F1, no
    discrimination. J weights both classes, so it yields an operating point that
    actually separates them, and it is what ``config.THRESHOLD_POLICY`` selects.
    """
    false_positive, true_positive, cuts = roc_curve(y_true, y_score)
    j = true_positive - false_positive
    best = int(np.argmax(j))
    cut = float(cuts[best])
    # roc_curve prepends an infinite threshold for the all-negative corner.
    if not np.isfinite(cut):
        cut = 1.0
    return cut, float(j[best])


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_all(train_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Tune and cross-validate every candidate on the training partition."""
    X = train_df[list(feat.MODEL_FEATURES)]
    y = train_df[config.TARGET].to_numpy()
    feat.assert_no_leakage(list(X.columns))

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    results: dict[str, dict] = {}
    rows: list[dict] = []

    for name, spec in candidate_models(y).items():
        started = time.time()
        pipeline = Pipeline([
            ("prep", build_preprocessor(spec["scale_numeric"])),
            ("model", spec["estimator"]),
        ])

        if spec["param_grid"]:
            # Parallelism lives at the fold level only. The estimators
            # themselves run single-threaded, so the two levels cannot
            # oversubscribe the CPU.
            search = GridSearchCV(
                pipeline, spec["param_grid"], scoring="roc_auc", cv=cv,
                n_jobs=N_JOBS, refit=True,
            )
            search.fit(X, y)
            fitted, best_params = search.best_estimator_, search.best_params_
            cv_auc = float(search.best_score_)
        else:
            fitted = pipeline.fit(X, y)
            best_params, cv_auc = {}, float("nan")

        # Out-of-fold predictions for the tuned configuration: these drive the
        # threshold choice and the honest in-sample-family metrics.
        oof = cross_val_predict(fitted, X, y, cv=cv,
                                method="predict_proba", n_jobs=N_JOBS)[:, 1]
        f1_cut, oof_f1 = best_f1_threshold(y, oof)
        youden_cut, oof_j = youden_threshold(y, oof)
        threshold = youden_cut if config.THRESHOLD_POLICY == "youden" else f1_cut

        record = {
            "name": name,
            "tier": spec["tier"],
            "best_params": {k.replace("model__", ""): v for k, v in best_params.items()},
            "cv_roc_auc": cv_auc if not np.isnan(cv_auc) else float(roc_auc_score(y, oof)),
            "oof_roc_auc": float(roc_auc_score(y, oof)),
            "oof_pr_auc": float(average_precision_score(y, oof)),
            "oof_f1_at_f1_threshold": oof_f1,
            "threshold_f1_max": round(f1_cut, 4),
            "threshold_youden": round(youden_cut, 4),
            "oof_youden_j": round(oof_j, 4),
            "threshold_policy": config.THRESHOLD_POLICY,
            "decision_threshold": round(threshold, 4),
            "fit_seconds": round(time.time() - started, 1),
        }
        results[name] = {**record, "pipeline": fitted, "oof_scores": oof}
        rows.append(record)
        LOGGER.info(
            "%-26s tier=%-9s CV ROC-AUC=%.4f  OOF PR-AUC=%.4f  J=%.4f @ t=%.2f  (%.1fs)",
            name, spec["tier"], record["cv_roc_auc"], record["oof_pr_auc"],
            oof_j, threshold, record["fit_seconds"],
        )

    return results, pd.DataFrame(rows)


def expanding_window_cv(train_df: pd.DataFrame, spec_name: str, results: dict) -> list[dict]:
    """Robustness check: refit on an expanding history, score the next era.

    Stratified K-fold shuffles across time, which is optimistic for a register
    whose composition drifts. This repeats the evaluation the way the model
    would actually be used.
    """
    pipeline = results[spec_name]["pipeline"]
    folds: list[dict] = []
    for cutoff in (1960, 1970, 1980, 1990):
        past = train_df[train_df["year"] < cutoff]
        future = train_df[(train_df["year"] >= cutoff) & (train_df["year"] < cutoff + 10)]
        if len(past) < 200 or len(future) < 50 or future[config.TARGET].nunique() < 2:
            continue
        model = sk_clone(pipeline)
        model.fit(past[list(feat.MODEL_FEATURES)], past[config.TARGET])
        scores = model.predict_proba(future[list(feat.MODEL_FEATURES)])[:, 1]
        folds.append({
            "train_before": cutoff,
            "test_window": f"{cutoff}-{cutoff + 9}",
            "n_train": int(len(past)),
            "n_test": int(len(future)),
            "roc_auc": float(roc_auc_score(future[config.TARGET], scores)),
            "pr_auc": float(average_precision_score(future[config.TARGET], scores)),
        })
        LOGGER.info("  expanding window <%d -> %s: ROC-AUC=%.4f",
                    cutoff, folds[-1]["test_window"], folds[-1]["roc_auc"])
    return folds


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(features_path: Path | None = None) -> dict:
    features_path = features_path or config.FEATURES_CSV
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run `python -m src.features`.")

    df = pd.read_csv(features_path)
    train_df, test_df = temporal_split(df)
    assert_temporal_integrity(train_df, test_df)

    LOGGER.info("Out-of-time split at %d: train=%d (%d-%d), test=%d (%d-%d)",
                config.SPLIT_YEAR, len(train_df), train_df.year.min(), train_df.year.max(),
                len(test_df), test_df.year.min(), test_df.year.max())
    LOGGER.info("Positive rate  train=%.3f  test=%.3f",
                train_df[config.TARGET].mean(), test_df[config.TARGET].mean())

    train_df.to_csv(config.TRAIN_CSV, index=False)
    test_df.to_csv(config.TEST_CSV, index=False)

    results, leaderboard = train_all(train_df)

    advanced = leaderboard[leaderboard.tier == "advanced"]
    benchmark = leaderboard[leaderboard.tier == "benchmark"]
    champion = advanced.loc[advanced.cv_roc_auc.idxmax(), "name"]
    challenger = benchmark.loc[benchmark.cv_roc_auc.idxmax(), "name"]
    LOGGER.info("Champion (advanced): %s | Benchmark: %s", champion, challenger)

    windows = expanding_window_cv(train_df, champion, results)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, record in results.items():
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(record["pipeline"], config.MODELS_DIR / f"{slug}.joblib")

    summary = {
        "split": {
            "protocol": "out-of-time",
            "split_year": config.SPLIT_YEAR,
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "train_years": [int(train_df.year.min()), int(train_df.year.max())],
            "test_years": [int(test_df.year.min()), int(test_df.year.max())],
            "train_positive_rate": round(float(train_df[config.TARGET].mean()), 4),
            "test_positive_rate": round(float(test_df[config.TARGET].mean()), 4),
        },
        "cv": {"scheme": f"StratifiedKFold(n_splits={config.CV_FOLDS}, shuffle=True)",
               "random_state": config.RANDOM_STATE},
        "threshold_policy": config.THRESHOLD_POLICY,
        "leaderboard": leaderboard.to_dict(orient="records"),
        "champion": champion,
        "benchmark": challenger,
        "champion_threshold": results[champion]["decision_threshold"],
        "expanding_window_cv": windows,
        "n_model_features": len(feat.MODEL_FEATURES),
        "model_features": list(feat.MODEL_FEATURES),
    }
    (config.METRICS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    leaderboard.to_csv(config.METRICS_DIR / "cv_leaderboard.csv", index=False)
    LOGGER.info("Wrote %s", config.METRICS_DIR / "training_summary.json")
    return summary


if __name__ == "__main__":
    run()
    sys.exit(0)
