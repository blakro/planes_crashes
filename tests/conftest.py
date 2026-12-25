"""Shared fixtures.

The fixtures below are *test scaffolding*, not modelling data: they are tiny
hand-written frames used to pin down the behaviour of individual functions.
The pipeline itself is only ever run against the real downloaded register, and
the tests that need it skip cleanly when it has not been fetched yet.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src import config


@pytest.fixture(autouse=True)
def _figures_go_to_a_temporary_folder(tmp_path, monkeypatch):
    """Tests draw for real, but never over the published ``reports/figures``."""
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)


@pytest.fixture(scope="session")
def real_clean_data() -> pd.DataFrame:
    if not config.CLEAN_CSV.exists():
        pytest.skip("clean dataset absent — run `python -m src.data_processing`")
    return pd.read_csv(config.CLEAN_CSV)


@pytest.fixture(scope="session")
def real_features_data() -> pd.DataFrame:
    if not config.FEATURES_CSV.exists():
        pytest.skip("feature table absent — run `python -m src.features`")
    return pd.read_csv(config.FEATURES_CSV)


@pytest.fixture
def raw_like_frame() -> pd.DataFrame:
    """A miniature frame in the exact shape of the raw Kaggle file."""
    return pd.DataFrame({
        "Date": ["09/17/1908", "03/27/1977", "12/21/1988", "01/15/2009", "bad-date"],
        "Time": ["17:18", "17:06", "19:03", "c:15:27", "09:00"],
        "Location": [
            "Fort Myer, Virginia",
            "Tenerife, Canary Islands",
            "Lockerbie, Scotland",
            "New York, New York",
            "Off the Irish Coast",
        ],
        "Operator": [
            "Military - U.S. Army", "KLM Royal Dutch Airlines",
            "Pan American World Airways", "US Airways", "Air Taxi",
        ],
        "Flight #": [None, "4805", "103", "1549", None],
        "Route": [
            "Demonstration", "Amsterdam - Tenerife - Las Palmas",
            "London - New York", "New York - Charlotte", None,
        ],
        "Type": [
            "Wright Flyer III", "Boeing B-747-206B", "Boeing B-747-121",
            "Airbus A320-214", "Cessna 208B",
        ],
        "Registration": [None, "PH-BUF", "N739PA", "N106US", None],
        "cn/In": ["1", "20400/157", "19646/93", "1044", None],
        "Aboard": [2.0, 248.0, 259.0, 155.0, 4.0],
        "Fatalities": [1.0, 248.0, 259.0, 0.0, 4.0],
        "Ground": [0.0, 335.0, 11.0, 0.0, 0.0],
        "Summary": [
            "Nose-dived into the ground during a demonstration flight.",
            "Collided with another aircraft on the runway in heavy fog during takeoff.",
            "Destroyed by a bomb at cruising altitude.",
            "Ditched in the Hudson River after both engines failed on climb.",
            None,
        ],
    })
