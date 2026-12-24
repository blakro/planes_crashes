"""Feature engineering.

Design rule: every function here is **row-wise and deterministic**. Nothing in
this module looks at the target, and nothing computes a statistic across rows.
That keeps feature construction safe to run on the full table before splitting —
any encoding that must be *fitted* (one-hot vocabularies, imputation values,
scaling) happens inside the scikit-learn pipeline in ``train.py``, which only
ever sees the training fold.

Three feature families are produced:

``MODEL_NUMERIC_FEATURES`` / ``MODEL_CATEGORICAL_FEATURES``
    The production feature set. Everything in it is knowable *before* the
    outcome of the flight is known.

``NARRATIVE_FEATURES`` (``nar_`` prefix)
    Derived from the ``Summary`` field, which investigators write *after* the
    accident and which routinely states the death toll. These are quarantined:
    they feed the descriptive analytics and the leakage stress test, never the
    production model.

Usage
-----
    python -m src.features
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
)
LOGGER = logging.getLogger("features")


# --------------------------------------------------------------------------- #
# Aircraft manufacturer
# --------------------------------------------------------------------------- #
# Ordered longest-prefix-first so "McDonnell Douglas" wins over "Douglas" and
# "de Havilland Canada" over "de Havilland".
MANUFACTURER_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^mcdonnell[\s-]?douglas", "McDonnell Douglas"),
    (r"^de\s?havilland\s+canada", "De Havilland Canada"),
    (r"^de\s?havilland", "De Havilland"),
    (r"^britten[\s-]?norman", "Britten-Norman"),
    (r"^curtiss[\s-]?wright", "Curtiss"),
    (r"^fairchild[\s-]?hiller", "Fairchild"),
    (r"^sud[\s-]?aviation|^sud[\s-]?est|^sud[\s-]?ouest|^sud\b", "Sud Aviation"),
    (r"^british\s+aerospace|^bae\b|^b\.a\.e", "BAe"),
    (r"^hawker", "Hawker Siddeley"),
    (r"^handley", "Handley Page"),
    (r"^gates\s+learjet|^learjet", "Learjet"),
    (r"^douglas", "Douglas"),
    (r"^boeing", "Boeing"),
    (r"^airbus", "Airbus"),
    (r"^lockheed", "Lockheed"),
    (r"^cessna", "Cessna"),
    (r"^antonov", "Antonov"),
    (r"^fokker", "Fokker"),
    (r"^piper", "Piper"),
    (r"^curtiss", "Curtiss"),
    (r"^beech", "Beechcraft"),
    (r"^ilyushin", "Ilyushin"),
    (r"^vickers", "Vickers"),
    (r"^tupolev", "Tupolev"),
    (r"^convair", "Convair"),
    (r"^junkers", "Junkers"),
    (r"^fairchild", "Fairchild"),
    (r"^bell\b", "Bell"),
    (r"^embraer", "Embraer"),
    (r"^yakovlev|^yak-", "Yakovlev"),
    (r"^sikorsky", "Sikorsky"),
    (r"^avro", "Avro"),
    (r"^consolidated", "Consolidated"),
    (r"^casa\b", "CASA"),
    (r"^swearingen", "Swearingen"),
    (r"^mil\b|^mi-\d", "Mil"),
    (r"^shorts?\b", "Short"),
    (r"^let\b", "LET"),
    (r"^aerospatiale|^ats?r\b|^atr\b", "Aerospatiale/ATR"),
    (r"^ford", "Ford"),
    (r"^bristol", "Bristol"),
    (r"^breguet", "Breguet"),
    (r"^grumman", "Grumman"),
    (r"^martin", "Martin"),
    (r"^canadair", "Canadair"),
    (r"^dornier", "Dornier"),
    (r"^latecoere", "Latecoere"),
    (r"^bac\b", "BAC"),
    (r"^zeppelin", "Zeppelin"),
    (r"^stinson", "Stinson"),
    (r"^aero\s+commander|^aero\b", "Aero"),
    (r"^nord\b", "Nord"),
    (r"^farman", "Farman"),
    (r"^pilatus", "Pilatus"),
    (r"^rockwell", "Rockwell"),
    (r"^saab", "Saab"),
    (r"^lisunov", "Lisunov"),
    (r"^mitsubishi", "Mitsubishi"),
    (r"^nakajima", "Nakajima"),
    (r"^savoia", "Savoia-Marchetti"),
    (r"^gulfstream", "Gulfstream"),
    (r"^dassault", "Dassault"),
    (r"^dehavilland", "De Havilland"),
    (r"^harbin|^xian|^shaanxi|^namc", "Chinese/Japanese state builders"),
)

# Western jet-age airframers, used for a coarse "airframe origin" split that is
# stable across the whole century covered by the register.
WESTERN_MAJORS = {
    "Boeing", "Airbus", "McDonnell Douglas", "Douglas", "Lockheed",
    "De Havilland", "De Havilland Canada", "Fokker", "Vickers", "Convair",
    "BAe", "BAC", "Hawker Siddeley", "Embraer", "Aerospatiale/ATR", "Canadair",
}
SOVIET_MAJORS = {"Antonov", "Ilyushin", "Tupolev", "Yakovlev", "Mil", "Lisunov", "LET"}
GENERAL_AVIATION = {
    "Cessna", "Piper", "Beechcraft", "Britten-Norman", "Swearingen", "Learjet",
    "Pilatus", "Aero", "Gulfstream", "Bell", "Sikorsky",
}


def extract_manufacturer(aircraft_type: object) -> str:
    """Map a free-text aircraft designation onto its airframer."""
    if aircraft_type is None or (isinstance(aircraft_type, float) and np.isnan(aircraft_type)):
        return "Unknown"
    text = str(aircraft_type).strip().lower()
    if not text or text == "nan":
        return "Unknown"
    for pattern, manufacturer in MANUFACTURER_PATTERNS:
        if re.search(pattern, text):
            return manufacturer
    first = re.split(r"[\s/-]", text, maxsplit=1)[0]
    return first.capitalize() if first else "Unknown"


def manufacturer_bloc(manufacturer: str) -> str:
    if manufacturer in WESTERN_MAJORS:
        return "Western transport"
    if manufacturer in SOVIET_MAJORS:
        return "Soviet/CIS transport"
    if manufacturer in GENERAL_AVIATION:
        return "General aviation / regional"
    if manufacturer == "Unknown":
        return "Unknown"
    return "Other / historic"


# --------------------------------------------------------------------------- #
# Operator
# --------------------------------------------------------------------------- #
def classify_operator(operator: object) -> str:
    """Bucket the operator into the categories a regulator actually supervises."""
    if operator is None or (isinstance(operator, float) and np.isnan(operator)):
        return "Unknown"
    text = str(operator).strip().lower()
    if not text or text == "nan":
        return "Unknown"
    if text.startswith("military"):
        return "Military"
    if "air taxi" in text:
        return "Air taxi"
    if text.startswith("private"):
        return "Private"
    if "charter" in text:
        return "Charter"
    if any(token in text for token in ("cargo", "freight", "air mail", "aerial mail")):
        return "Cargo / mail"
    return "Commercial airline"


# --------------------------------------------------------------------------- #
# Narrative (quarantined) — cause and phase of flight
# --------------------------------------------------------------------------- #
CAUSE_PATTERNS: dict[str, str] = {
    "weather": r"\b(weather|fog|storm|thunderstorm|icing|ice|snow|turbulen|"
               r"wind shear|windshear|downdraft|microburst|heavy rain|"
               r"poor visibility|low visibility|blizzard|hail|lightning)\b",
    "mechanical": r"\b(engine failure|engine fail|mechanical|structural failure|"
                  r"metal fatigue|fatigue crack|malfunction|hydraulic|"
                  r"lost an engine|loss of an engine|propeller|separated in flight|"
                  r"disintegrat|failure of the)\b",
    "human_error": r"\b(pilot error|crew error|human error|misjudg|"
                   r"failure of the (?:pilot|crew)|improper|disorient|"
                   r"navigational error|failed to (?:maintain|follow|observe)|"
                   r"descended below|controlled flight into terrain|cfit)\b",
    "fire": r"\b(fire|caught fire|burst into flames|explosion|exploded|smoke)\b",
    "fuel": r"\b(fuel exhaustion|ran out of fuel|fuel starvation|out of fuel|"
            r"insufficient fuel|fuel contamination)\b",
    "hostile_action": r"\b(shot down|shotdown|hijack|bomb|sabotage|terroris|"
                      r"missile|anti-aircraft|surface-to-air|gunfire)\b",
    "midair": r"\b(mid-?air collision|collided with another|midair)\b",
    "terrain": r"\b(crashed into a mountain|flew into a mountain|"
               r"struck a mountain|into terrain|hillside|mountainside)\b",
}

PHASE_PATTERNS: dict[str, str] = {
    "takeoff": r"\b(takeoff|taking off|take-off|after departure|during departure|"
               r"lift[- ]?off|rotation)\b",
    "climb": r"\b(climb|climbing|initial climb|ascent)\b",
    "cruise": r"\b(cruise|cruising|en route|enroute|at cruising altitude)\b",
    "approach": r"\b(approach|final approach|descent|descending|"
                r"on approach|go-?around|missed approach)\b",
    "landing": r"\b(landing|touchdown|touched down|overran the runway|"
               r"runway excursion|while landing|on landing)\b",
    "ground": r"\b(taxi|taxiing|on the ground|parked|at the gate)\b",
}


def extract_narrative_flags(summary: object) -> dict[str, int]:
    """Regex-match cause and phase-of-flight cues in the investigator summary."""
    blank = {f"{config.NARRATIVE_FEATURE_PREFIX}cause_{name}": 0 for name in CAUSE_PATTERNS}
    blank |= {f"{config.NARRATIVE_FEATURE_PREFIX}phase_{name}": 0 for name in PHASE_PATTERNS}
    blank[f"{config.NARRATIVE_FEATURE_PREFIX}has_summary"] = 0
    blank[f"{config.NARRATIVE_FEATURE_PREFIX}length"] = 0

    if summary is None or (isinstance(summary, float) and np.isnan(summary)):
        return blank
    text = str(summary).strip().lower()
    if not text or text == "nan":
        return blank

    blank[f"{config.NARRATIVE_FEATURE_PREFIX}has_summary"] = 1
    blank[f"{config.NARRATIVE_FEATURE_PREFIX}length"] = len(text)
    for name, pattern in CAUSE_PATTERNS.items():
        blank[f"{config.NARRATIVE_FEATURE_PREFIX}cause_{name}"] = int(
            re.search(pattern, text) is not None
        )
    for name, pattern in PHASE_PATTERNS.items():
        blank[f"{config.NARRATIVE_FEATURE_PREFIX}phase_{name}"] = int(
            re.search(pattern, text) is not None
        )
    return blank


def primary_phase(row: pd.Series) -> str:
    """Single most specific phase of flight, for descriptive reporting only."""
    prefix = config.NARRATIVE_FEATURE_PREFIX
    # Ordered by specificity: a summary mentioning both "approach" and "landing"
    # is a landing accident.
    for phase in ("landing", "takeoff", "approach", "climb", "ground", "cruise"):
        if row.get(f"{prefix}phase_{phase}", 0) == 1:
            return phase
    return "unspecified"


# --------------------------------------------------------------------------- #
# Misc row-wise helpers
# --------------------------------------------------------------------------- #
def count_route_legs(route: object) -> float:
    """Number of waypoints in the filed route, ``NaN`` when unrecorded."""
    if route is None or (isinstance(route, float) and np.isnan(route)):
        return np.nan
    text = str(route).strip()
    if not text or text.lower() in {"nan", "?", "-"}:
        return np.nan
    return float(len(re.split(r"\s+-\s+", text)))


def time_of_day(hour: object) -> str:
    if hour is None or (isinstance(hour, float) and np.isnan(hour)):
        return "unknown"
    hour = int(hour)
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


ABOARD_BANDS: tuple[str, ...] = (
    "1-2", "3-9", "10-19", "20-49", "50-99", "100-199", "200+",
)


def aboard_band(aboard: float) -> str:
    if aboard <= 2:
        return "1-2"
    if aboard <= 9:
        return "3-9"
    if aboard <= 19:
        return "10-19"
    if aboard <= 49:
        return "20-49"
    if aboard <= 99:
        return "50-99"
    if aboard <= 199:
        return "100-199"
    return "200+"


def _present(series: pd.Series) -> pd.Series:
    """1 when a free-text field carries real content, 0 otherwise."""
    text = series.astype("string").str.strip().str.lower()
    return (~(text.isna() | text.isin(["", "nan", "?", "-", "unknown"]))).astype(int)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
MODEL_NUMERIC_FEATURES: tuple[str, ...] = (
    "year", "decade", "month", "day_of_week", "hour", "hour_missing",
    "aboard", "log_aboard", "route_legs", "route_legs_missing",
    "has_flight_number", "has_route", "has_registration",
    "has_construction_number", "over_water",
)

MODEL_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "operator_category", "manufacturer", "manufacturer_bloc", "region",
    "country", "time_of_day", "aboard_band", "operator",
)

MODEL_FEATURES: tuple[str, ...] = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every engineered column to the tidy frame."""
    out = df.copy()
    date = pd.to_datetime(out["date"])

    # --- temporal ----------------------------------------------------------
    out["year"] = date.dt.year
    out["decade"] = (out["year"] // 10) * 10
    out["month"] = date.dt.month
    out["day_of_week"] = date.dt.day_of_week
    out["hour_missing"] = out["hour"].isna().astype(int)
    out["time_of_day"] = out["hour"].map(time_of_day)

    # --- aircraft ----------------------------------------------------------
    out["manufacturer"] = out["aircraft_type"].map(extract_manufacturer)
    out["manufacturer_bloc"] = out["manufacturer"].map(manufacturer_bloc)

    # --- operator ----------------------------------------------------------
    out["operator_category"] = out["operator"].map(classify_operator)
    out["operator"] = out["operator"].fillna("Unknown")

    # --- capacity ----------------------------------------------------------
    out["log_aboard"] = np.log1p(out["aboard"])
    out["aboard_band"] = out["aboard"].map(aboard_band)

    # --- flight context ----------------------------------------------------
    out["route_legs"] = out["route"].map(count_route_legs)
    out["route_legs_missing"] = out["route_legs"].isna().astype(int)
    out["has_flight_number"] = _present(out["flight_number"])
    out["has_route"] = _present(out["route"])
    out["has_registration"] = _present(out["registration"])
    out["has_construction_number"] = _present(out["construction_number"])

    # --- geography ---------------------------------------------------------
    out["over_water"] = out["over_water"].astype(int)
    out["country"] = out["country"].fillna("Unknown")

    # --- narrative (quarantined) -------------------------------------------
    narrative = pd.DataFrame(
        [extract_narrative_flags(s) for s in out["summary"]], index=out.index
    )
    out = pd.concat([out, narrative], axis=1)
    out["primary_phase"] = out.apply(primary_phase, axis=1)

    return out


def narrative_feature_names(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(config.NARRATIVE_FEATURE_PREFIX)]


def assert_no_leakage(feature_names: list[str] | tuple[str, ...]) -> None:
    """Fail loudly if an outcome-derived column reached the feature matrix."""
    offenders = sorted(set(feature_names) & set(config.LEAKY_OUTCOME_COLUMNS))
    if offenders:
        raise ValueError(
            "Data leakage: outcome-derived column(s) present in the feature "
            f"matrix: {', '.join(offenders)}"
        )
    narrative = [c for c in feature_names
                 if c.startswith(config.NARRATIVE_FEATURE_PREFIX)]
    if narrative:
        raise ValueError(
            "Narrative (post-investigation) features are quarantined from the "
            f"production model: {', '.join(sorted(narrative))}"
        )


def run(in_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    in_path = in_path or config.CLEAN_CSV
    out_path = out_path or config.FEATURES_CSV
    if not in_path.exists():
        raise FileNotFoundError(f"{in_path} not found. Run `python -m src.data_processing`.")

    tidy = pd.read_csv(in_path)
    featured = build_features(tidy)
    assert_no_leakage(MODEL_FEATURES)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(out_path, index=False)
    LOGGER.info("Built %d features on %d rows -> %s",
                len(MODEL_FEATURES), len(featured), out_path)
    LOGGER.info("Model features: %s", ", ".join(MODEL_FEATURES))
    LOGGER.info("Quarantined narrative features: %d",
                len(narrative_feature_names(featured)))
    return featured


if __name__ == "__main__":
    run()
    sys.exit(0)
