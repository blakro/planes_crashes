"""Leakage controls.

These are the tests a model-risk function would run first: they assert that no
outcome-derived quantity, and no post-investigation narrative, can reach the
feature matrix, and that the out-of-time partition is genuinely disjoint.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config, train
from src import features as feat


# --------------------------------------------------------------------------- #
# Static guarantees
# --------------------------------------------------------------------------- #
def test_declared_feature_set_contains_no_outcome_column():
    overlap = set(feat.MODEL_FEATURES) & set(config.LEAKY_OUTCOME_COLUMNS)
    assert not overlap, f"outcome columns declared as features: {sorted(overlap)}"


def test_declared_feature_set_contains_no_narrative_column():
    narrative = [c for c in feat.MODEL_FEATURES
                 if c.startswith(config.NARRATIVE_FEATURE_PREFIX)]
    assert not narrative


def test_target_itself_is_not_a_feature():
    assert config.TARGET not in feat.MODEL_FEATURES


@pytest.mark.parametrize("offender", ["fatalities", "survivors", "fatality_rate",
                                      "no_survivors", "ground"])
def test_assert_no_leakage_rejects_outcome_columns(offender):
    with pytest.raises(ValueError, match="Data leakage"):
        feat.assert_no_leakage(list(feat.MODEL_FEATURES) + [offender])


def test_assert_no_leakage_rejects_narrative_columns():
    with pytest.raises(ValueError, match="quarantined"):
        feat.assert_no_leakage(
            list(feat.MODEL_FEATURES) + [f"{config.NARRATIVE_FEATURE_PREFIX}cause_fire"]
        )


def test_assert_no_leakage_accepts_the_production_set():
    feat.assert_no_leakage(list(feat.MODEL_FEATURES))


# --------------------------------------------------------------------------- #
# Split integrity
# --------------------------------------------------------------------------- #
def _toy_frame() -> pd.DataFrame:
    years = np.repeat(np.arange(1960, 2000), 5)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"year": years, config.TARGET: rng.integers(0, 2, len(years))})


def test_temporal_split_is_disjoint_and_ordered():
    train_df, test_df = train.temporal_split(_toy_frame(), split_year=1990)
    assert train_df["year"].max() == 1989
    assert test_df["year"].min() == 1990
    train.assert_temporal_integrity(train_df, test_df)


def test_temporal_split_rejects_an_empty_partition():
    with pytest.raises(ValueError, match="empty partition"):
        train.temporal_split(_toy_frame(), split_year=1900)


def test_assert_temporal_integrity_catches_overlap():
    frame = _toy_frame()
    overlapping_train = frame[frame["year"] <= 1990]
    overlapping_test = frame[frame["year"] >= 1990]
    with pytest.raises(ValueError, match="Temporal leakage"):
        train.assert_temporal_integrity(overlapping_train, overlapping_test)


@pytest.mark.skipif(not config.TRAIN_CSV.exists() or not config.TEST_CSV.exists(),
                    reason="partitions not materialised — run `python -m src.train`")
def test_materialised_partitions_do_not_overlap():
    train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    assert train_df["year"].max() < test_df["year"].min()
    # No occurrence should appear in both partitions.
    key = ["date", "operator", "aircraft_type", "location", "aboard"]
    merged = train_df[key].merge(test_df[key], on=key, how="inner")
    assert merged.empty, f"{len(merged)} occurrences present in both partitions"


# --------------------------------------------------------------------------- #
# Behavioural guarantee
# --------------------------------------------------------------------------- #
def _out_of_fold_target_encoding(df: pd.DataFrame, column: str,
                                 y: np.ndarray) -> np.ndarray:
    """Target-encode a categorical without letting a row see its own label.

    Encoding a 2,475-category column such as ``operator`` in-sample simply
    memorises the label — it scores 0.91 univariate ROC-AUC while carrying
    almost no transferable signal. Cross-fitting the encoding is what separates
    the two, and it is the same discipline the production pipeline enforces by
    fitting its one-hot vocabulary inside each fold.
    """
    from sklearn.model_selection import StratifiedKFold

    encoded = np.full(len(df), np.nan)
    splitter = StratifiedKFold(n_splits=5, shuffle=True,
                               random_state=config.RANDOM_STATE)
    for fit_idx, apply_idx in splitter.split(df, y):
        rates = df.iloc[fit_idx].groupby(column, observed=True)[config.TARGET].mean()
        encoded[apply_idx] = (
            df.iloc[apply_idx][column].map(rates).fillna(y[fit_idx].mean()).to_numpy()
        )
    return encoded


@pytest.mark.skipif(not config.FEATURES_CSV.exists(),
                    reason="feature table absent — run `python -m src.features`")
def test_no_single_feature_reproduces_the_target():
    """A feature that alone predicts the label almost perfectly is a leak.

    Applied to every production feature. Categoricals are scored with an
    out-of-fold target encoding so that memorisation of rare categories is not
    mistaken for signal. ``aboard`` legitimately carries real signal (small
    aircraft are less survivable), so the bar is set at 0.90 — where genuine
    signal ends and label reconstruction begins.
    """
    df = pd.read_csv(config.FEATURES_CSV)
    y = df[config.TARGET].to_numpy()

    offenders = {}
    for column in feat.MODEL_FEATURES:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            values = series.fillna(series.median()).to_numpy()
        else:
            values = _out_of_fold_target_encoding(df, column, y)
        auc = roc_auc_score(y, values)
        auc = max(auc, 1 - auc)
        if auc > 0.90:
            offenders[column] = round(float(auc), 4)

    assert not offenders, f"features that all but reconstruct the label: {offenders}"


@pytest.mark.skipif(not config.FEATURES_CSV.exists(),
                    reason="feature table absent — run `python -m src.features`")
def test_high_cardinality_categoricals_carry_no_transferable_memorisation():
    """Guard the specific failure mode above, so a regression is caught by name.

    ``operator`` scores ~0.91 ROC-AUC when target-encoded in sample and ~0.55
    out of fold. If those two ever converge it means the encoding started
    generalising — or that the label leaked into the category.
    """
    df = pd.read_csv(config.FEATURES_CSV)
    y = df[config.TARGET].to_numpy()

    in_sample_rates = df.groupby("operator", observed=True)[config.TARGET].mean()
    in_sample_auc = roc_auc_score(y, df["operator"].map(in_sample_rates).fillna(y.mean()))
    out_of_fold_auc = roc_auc_score(y, _out_of_fold_target_encoding(df, "operator", y))

    assert in_sample_auc > out_of_fold_auc + 0.20, (
        "operator no longer looks memorised in sample — re-examine the encoding"
    )
    assert out_of_fold_auc < 0.70, (
        f"operator generalises unexpectedly well ({out_of_fold_auc:.3f}); "
        "check that the target has not leaked into the operator string"
    )


@pytest.mark.skipif(not config.FEATURES_CSV.exists(),
                    reason="feature table absent — run `python -m src.features`")
def test_narrative_features_are_present_but_quarantined():
    """The narrative family must exist (the dossier measures it) and be excluded."""
    df = pd.read_csv(config.FEATURES_CSV)
    narrative = feat.narrative_feature_names(df)
    assert narrative, "narrative features should be built for the leakage audit"
    assert not set(narrative) & set(feat.MODEL_FEATURES)
