"""Feature-engineering tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src import data_processing as dp
from src import features as feat


# --------------------------------------------------------------------------- #
# Aircraft
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("aircraft_type, expected", [
    ("Boeing B-747-121", "Boeing"),
    ("Airbus A320-214", "Airbus"),
    ("Douglas DC-3", "Douglas"),
    ("McDonnell Douglas DC-9-32", "McDonnell Douglas"),   # must beat "Douglas"
    ("de Havilland Canada DHC-6 Twin Otter 300", "De Havilland Canada"),
    ("de Havilland DH-4", "De Havilland"),                # must not beat "Canada"
    ("Antonov AN-26", "Antonov"),
    ("Yakovlev YAK-40", "Yakovlev"),
    ("Britten-Norman BN-2A Islander", "Britten-Norman"),
    ("Gates Learjet 25D", "Learjet"),
    ("Curtiss-Wright C-46", "Curtiss"),
    ("British Aerospace BAe-146", "BAe"),
])
def test_extract_manufacturer(aircraft_type, expected):
    assert feat.extract_manufacturer(aircraft_type) == expected


def test_extract_manufacturer_handles_missing():
    assert feat.extract_manufacturer(None) == "Unknown"
    assert feat.extract_manufacturer(np.nan) == "Unknown"


@pytest.mark.parametrize("manufacturer, expected", [
    ("Boeing", "Western transport"),
    ("Antonov", "Soviet/CIS transport"),
    ("Cessna", "General aviation / regional"),
    ("Junkers", "Other / historic"),
    ("Unknown", "Unknown"),
])
def test_manufacturer_bloc(manufacturer, expected):
    assert feat.manufacturer_bloc(manufacturer) == expected


# --------------------------------------------------------------------------- #
# Operator
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("operator, expected", [
    ("Military - U.S. Air Force", "Military"),
    ("Air Taxi", "Air taxi"),
    ("Private", "Private"),
    ("Aeroflot", "Commercial airline"),
    ("US Aerial Mail Service", "Cargo / mail"),
    ("Sunrise Charter", "Charter"),
    (None, "Unknown"),
])
def test_classify_operator(operator, expected):
    assert feat.classify_operator(operator) == expected


# --------------------------------------------------------------------------- #
# Row-wise helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("route, expected", [
    ("Amsterdam - Tenerife - Las Palmas", 3.0),
    ("London - New York", 2.0),
    ("Demonstration", 1.0),
])
def test_count_route_legs(route, expected):
    assert feat.count_route_legs(route) == expected


def test_count_route_legs_missing_is_nan():
    assert math.isnan(feat.count_route_legs(None))
    assert math.isnan(feat.count_route_legs("?"))


@pytest.mark.parametrize("hour, expected", [
    (8, "morning"), (14, "afternoon"), (19, "evening"),
    (2, "night"), (23, "night"), (None, "unknown"),
])
def test_time_of_day(hour, expected):
    assert feat.time_of_day(hour) == expected


@pytest.mark.parametrize("aboard, expected", [
    (1, "1-2"), (5, "3-9"), (12, "10-19"), (30, "20-49"),
    (75, "50-99"), (150, "100-199"), (400, "200+"),
])
def test_aboard_band(aboard, expected):
    assert feat.aboard_band(aboard) == expected


# --------------------------------------------------------------------------- #
# Narrative extraction
# --------------------------------------------------------------------------- #
def test_narrative_flags_detect_cause_and_phase():
    flags = feat.extract_narrative_flags(
        "Collided with another aircraft on the runway in heavy fog during takeoff."
    )
    prefix = config.NARRATIVE_FEATURE_PREFIX
    assert flags[f"{prefix}has_summary"] == 1
    assert flags[f"{prefix}cause_weather"] == 1
    assert flags[f"{prefix}phase_takeoff"] == 1
    assert flags[f"{prefix}cause_hostile_action"] == 0


def test_narrative_flags_empty_for_missing_summary():
    prefix = config.NARRATIVE_FEATURE_PREFIX
    flags = feat.extract_narrative_flags(None)
    assert flags[f"{prefix}has_summary"] == 0
    assert flags[f"{prefix}length"] == 0
    assert set(flags.values()) == {0}


def test_primary_phase_prefers_the_more_specific_phase():
    prefix = config.NARRATIVE_FEATURE_PREFIX
    row = pd.Series({f"{prefix}phase_approach": 1, f"{prefix}phase_landing": 1})
    assert feat.primary_phase(row) == "landing"
    assert feat.primary_phase(pd.Series({})) == "unspecified"


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def test_build_features_produces_the_declared_columns(raw_like_frame):
    tidy, _ = dp.clean(raw_like_frame)
    built = feat.build_features(tidy)
    missing = set(feat.MODEL_FEATURES) - set(built.columns)
    assert not missing, f"declared but not produced: {sorted(missing)}"
    assert built["log_aboard"].notna().all()
    assert built["over_water"].isin([0, 1]).all()


def test_build_features_is_row_wise(real_clean_data):
    """Refeaturising any subset must give byte-identical values.

    This is the structural guarantee that no feature is computed from a
    statistic over the dataset, which is what would make the train/test split
    leak.
    """
    df = real_clean_data
    full = feat.build_features(df)
    subset = feat.build_features(df.iloc[100:200].copy())
    for column in feat.MODEL_FEATURES:
        pd.testing.assert_series_equal(
            full[column].iloc[100:200].reset_index(drop=True),
            subset[column].reset_index(drop=True),
            check_names=False,
        )


def test_real_features_are_well_formed(real_features_data):
    df = real_features_data
    assert df["manufacturer"].notna().all()
    assert (df["manufacturer"] == "Unknown").mean() < 0.02
    assert df["operator_category"].notna().all()
    assert df["year"].between(1908, 2030).all()
    assert df["month"].between(1, 12).all()
    assert df["day_of_week"].between(0, 6).all()
    assert df["hour"].dropna().between(0, 23).all()
