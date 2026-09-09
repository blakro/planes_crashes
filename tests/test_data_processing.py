"""Cleaning-layer tests: parsing, geography resolution and integrity rules."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src import data_processing as dp


# --------------------------------------------------------------------------- #
# Time parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw, expected", [
    ("17:18", 17.0),
    ("0:30", 0.0),
    ("c:09:00", 9.0),      # "circa" prefix used throughout the register
    ("c: 1:00", 1.0),
    ("c16:50", 16.0),
    ("0943", 9.0),         # no separator
    ("18.40", 18.0),       # dot separator
    ("22'08", 22.0),       # apostrophe separator
    ("114:20", 14.0),      # doubled leading digit
])
def test_parse_hour_recovers_messy_times(raw, expected):
    assert dp.parse_hour(raw) == expected


@pytest.mark.parametrize("raw", [None, np.nan, "", "?", "-", "not a time", "99:99"])
def test_parse_hour_returns_nan_when_unrecoverable(raw):
    assert math.isnan(dp.parse_hour(raw))


def test_parse_dates_handles_us_format():
    parsed = dp.parse_dates(pd.Series(["09/17/1908", "12/21/1988", "garbage"]))
    assert parsed.iloc[0].year == 1908
    assert (parsed.iloc[1].month, parsed.iloc[1].day) == (12, 21)
    assert pd.isna(parsed.iloc[2])


# --------------------------------------------------------------------------- #
# Geography
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("location, expected", [
    ("Fort Myer, Virginia", "United States"),
    ("Anchorage, Alaska", "United States"),
    ("Boston, Ma", "United States"),                  # postal abbreviation
    ("New Bedford, Massachusett", "United States"),   # typo in the source register
    ("Camden, Tennesee", "United States"),            # typo in the source register
    ("Lockerbie, Scotland", "United Kingdom"),
    ("Kinshasa, DemocratiRepubliCongo", "DR Congo"),  # typo in the source register
    ("Vancouver, British Columbia", "Canada"),
    ("Moscow, Russia", "Russia"),
    ("Somewhere, USSR", "Soviet Union"),
    ("Atlantic Ocean", "Over water"),
    ("Off Gibraltar", "Over water"),
    ("Rio de Janeiro, Brazil", "Brazil"),
])
def test_resolve_country(location, expected):
    assert dp.resolve_country(location) == expected


@pytest.mark.parametrize("location", [None, np.nan, "", "   "])
def test_resolve_country_handles_missing(location):
    assert dp.resolve_country(location) == "Unknown"


@pytest.mark.parametrize("location, expected", [
    ("Atlantic Ocean, 200 miles east", True),
    ("Off the Oregon Coast", True),
    ("Gulf of Mexico", True),
    ("Denver, Colorado", False),
])
def test_is_over_water(location, expected):
    assert dp.is_over_water(location) is expected


def test_resolve_region_is_total_over_known_countries():
    assert dp.resolve_region("France") == "Europe"
    assert dp.resolve_region("Over water") == "Over water"
    assert dp.resolve_region("Atlantis") == "Other/Unknown"


# --------------------------------------------------------------------------- #
# Column normalisation
# --------------------------------------------------------------------------- #
def test_normalise_columns_drops_mirror_index_and_aliases():
    frame = pd.DataFrame({
        "index": [0], "Date": ["01/01/1990"], "Flight #": ["1"],
        "cn/In": ["x"], "description": ["s"], "Type": ["Boeing 737"],
    })
    out = dp.normalise_columns(frame)
    assert "index" not in out.columns
    assert {"date", "flight_number", "construction_number",
            "summary", "aircraft_type"} <= set(out.columns)


# --------------------------------------------------------------------------- #
# Integrity rules
# --------------------------------------------------------------------------- #
def test_clean_end_to_end(raw_like_frame):
    tidy, report = dp.clean(raw_like_frame)

    # The unparseable date is dropped and counted, nothing else is.
    assert report["rows_dropped_unparseable_date"] == 1
    assert len(tidy) == 4

    assert config.TARGET in tidy.columns
    # Tenerife and Lockerbie killed everyone aboard; the Hudson ditching did not.
    by_year = tidy.set_index(tidy["date"].dt.year)[config.TARGET]
    assert by_year.loc[1977] == 1
    assert by_year.loc[1988] == 1
    assert by_year.loc[2009] == 0

    assert (tidy["survivors"] >= 0).all()
    assert tidy["fatality_rate"].between(0, 1).all()
    assert tidy["date"].is_monotonic_increasing


def test_clean_voids_records_where_fatalities_exceed_aboard():
    frame = pd.DataFrame({
        "Date": ["01/01/1990", "01/02/1990"], "Time": [None, None],
        "Location": ["A, France", "B, France"], "Operator": ["X", "Y"],
        "Flight #": [None, None], "Route": [None, None], "Type": ["T", "T"],
        "Registration": [None, None], "cn/In": [None, None],
        "Aboard": [10.0, 5.0], "Fatalities": [3.0, 9.0],   # second row is impossible
        "Ground": [0.0, 0.0], "Summary": [None, None],
    })
    tidy, report = dp.clean(frame)
    assert report["rows_with_fatalities_gt_aboard"] == 1
    assert report["rows_without_derivable_target"] == 1
    assert len(tidy) == 1


def test_clean_excludes_zero_occupant_records():
    """With nobody aboard the target is undefined, so the row cannot be used."""
    frame = pd.DataFrame({
        "Date": ["01/01/1990"], "Time": [None], "Location": ["A, France"],
        "Operator": ["X"], "Flight #": [None], "Route": [None], "Type": ["T"],
        "Registration": [None], "cn/In": [None], "Aboard": [0.0],
        "Fatalities": [0.0], "Ground": [5.0], "Summary": [None],
    })
    tidy, report = dp.clean(frame)
    assert tidy.empty
    assert report["rows_without_derivable_target"] == 1


# --------------------------------------------------------------------------- #
# Properties of the real register
# --------------------------------------------------------------------------- #
def test_real_dataset_is_the_historical_register(real_clean_data):
    df = real_clean_data
    assert len(df) > 5000, "far fewer rows than the published Kaggle volumetry"
    years = pd.to_datetime(df["date"]).dt.year
    assert years.min() == 1908, "the register starts at the 1908 Fort Myer crash"
    assert years.max() >= 2009
    assert df[config.TARGET].isin([0, 1]).all()
    assert (df["fatalities"] <= df["aboard"]).all()
    assert (df["aboard"] > 0).all()


def test_real_dataset_geography_is_almost_fully_resolved(real_clean_data):
    unresolved = (real_clean_data["region"] == "Other/Unknown").mean()
    assert unresolved < 0.02, f"{unresolved:.1%} of locations unresolved"


def test_clean_is_byte_reproducible(raw_like_frame):
    """Same input must give the same row order, every run.

    ``sort_values`` defaults to a non-stable quicksort, so records sharing a
    date used to come out in a different order run to run. Nothing about the
    data changed, but the CV fold assignment did, which made every
    cross-validated score irreproducible. Ties must keep their source order.
    """
    duplicated_dates = raw_like_frame.copy()
    duplicated_dates["Date"] = ["01/01/1990"] * len(duplicated_dates)
    duplicated_dates["Aboard"] = [10.0, 20.0, 30.0, 40.0, 50.0]
    duplicated_dates["Fatalities"] = [1.0, 20.0, 3.0, 40.0, 5.0]

    first, _ = dp.clean(duplicated_dates)
    second, _ = dp.clean(duplicated_dates)
    pd.testing.assert_frame_equal(first, second)
    # And the order is the source order, not an arbitrary permutation.
    assert first["aboard"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]
