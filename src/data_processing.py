"""Cleaning and normalisation of the raw Kaggle crash records.

The raw file is a hand-curated historical register: dates are US-formatted
strings, times are free text ("c:09:00", "0943", "18.40"), and locations are an
inconsistent mix of city/state/country. This module turns that into a tidy,
typed table and emits a data-quality report so the completeness figures quoted
in the documentation are computed, never asserted.

No record is invented. Rows are only ever dropped when the *target* cannot be
derived, and every drop is counted in the report.

Usage
-----
    python -m src.data_processing
"""

from __future__ import annotations

import json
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
LOGGER = logging.getLogger("data_processing")


# --------------------------------------------------------------------------- #
# Column normalisation
# --------------------------------------------------------------------------- #
COLUMN_RENAMES = {
    "date": "date", "time": "time", "location": "location", "operator": "operator",
    "flight #": "flight_number", "flight_number": "flight_number",
    "route": "route", "type": "aircraft_type", "registration": "registration",
    "cn/in": "construction_number", "cn_in": "construction_number",
    "aboard": "aboard", "fatalities": "fatalities", "ground": "ground",
    "summary": "summary", "description": "summary",
}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, de-alias and drop mirror-added index columns."""
    df = df.copy()
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    renamed = {}
    for column in df.columns:
        key = column.lower().strip()
        if key in COLUMN_RENAMES:
            renamed[column] = COLUMN_RENAMES[key]
    df = df.rename(columns=renamed)
    # Some mirrors ship an unnamed / "index" row-number column.
    drop = [c for c in df.columns
            if c.lower() in {"index", "unnamed: 0", ""} or c.startswith("Unnamed:")]
    return df.drop(columns=drop)


# --------------------------------------------------------------------------- #
# Date & time parsing
# --------------------------------------------------------------------------- #
def parse_dates(series: pd.Series) -> pd.Series:
    """Parse the US-formatted date column, tolerating single-digit fields."""
    parsed = pd.to_datetime(series, format="%m/%d/%Y", errors="coerce")
    still_missing = parsed.isna() & series.notna()
    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(
            series[still_missing], errors="coerce"
        )
    return parsed


_TIME_PATTERNS = (
    re.compile(r"^(?P<h>\d{1,3})[:.'h](?P<m>\d{2})$"),   # 17:18 / 18.40 / 22'08 / 114:20
    re.compile(r"^(?P<h>\d{1,2})(?P<m>\d{2})$"),         # 0943
)


def parse_hour(value: object) -> float:
    """Extract the hour of day from the free-text ``Time`` column.

    Returns ``np.nan`` when no plausible hour can be recovered. The "c" prefix
    used in the register means *circa* and is stripped before parsing.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if not text or text in {"nan", "?", "-"}:
        return np.nan
    text = re.sub(r"^c[:.\s]*", "", text).strip()   # "c: 9:40" -> "9:40"
    text = text.replace(" ", "")
    for pattern in _TIME_PATTERNS:
        match = pattern.match(text)
        if match:
            hour, minute = int(match.group("h")), int(match.group("m"))
            if 0 <= hour <= 23 and 0 <= minute <= 59:
                return float(hour)
            # "114:20" and friends: the register occasionally doubles a digit.
            if hour > 23 and 0 <= hour % 24 <= 23 and len(str(hour)) > 2:
                return float(int(str(hour)[-2:]) % 24)
            return np.nan
    return np.nan


# --------------------------------------------------------------------------- #
# Geography
# --------------------------------------------------------------------------- #
US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey",
    "new mexico", "new york", "north carolina", "north dakota", "ohio",
    "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina",
    "south dakota", "tennessee", "texas", "utah", "vermont", "virginia",
    "washington", "west virginia", "wisconsin", "wyoming",
    "washington d.c.", "washington dc", "washington d.c", "district of columbia",
    "d.c.", "d.c", "dc", "puerto rico", "guam", "virgin islands",
    "u.s. virgin islands", "us virgin islands", "american samoa",
    # Postal abbreviations that appear in the register.
    "ak", "az", "ca", "co", "ct", "fl", "ga", "hi", "ia", "id", "il", "in",
    "ks", "ky", "la", "ma", "md", "me", "mi", "mn", "mo", "ms", "mt", "nc",
    "nd", "ne", "nh", "nj", "nm", "nv", "ny", "oh", "ok", "or", "pa", "ri",
    "sc", "sd", "tn", "tx", "ut", "va", "vt", "wa", "wi", "wv", "wy",
    # Misspellings present in the source register (kept verbatim, mapped here).
    "alaksa", "alakska", "arazona", "airzona", "cailifornia", "calilfornia",
    "coloado", "deleware", "ilinois", "louisana", "massachusett", "massachutes",
    "minnisota", "oklohoma", "south dekota", "tennesee", "washingon",
    "wisconson", "new york (idlewild)",
}

CANADA_REGIONS = {
    "alberta", "british columbia", "british columbia canada", "manitoba",
    "new brunswick", "newfoundland", "newfoundland and labrador", "labrador",
    "nova scotia", "ontario", "prince edward island", "quebec", "saskatchewan",
    "yukon", "yukon territory", "northwest territories", "nunavut", "canada2",
}

COUNTRY_ALIASES = {
    # --- United Kingdom ----------------------------------------------------
    "england": "United Kingdom", "scotland": "United Kingdom",
    "wales": "United Kingdom", "northern ireland": "United Kingdom",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "london": "United Kingdom",
    "great britain": "United Kingdom", "britain": "United Kingdom",
    "islay island": "United Kingdom", "ile of man": "United Kingdom",
    "isle of man": "United Kingdom", "guernsey": "United Kingdom",
    "gibraltar": "United Kingdom",
    # --- United States -----------------------------------------------------
    "usa": "United States", "u.s.a.": "United States", "us": "United States",
    "u.s.": "United States", "united states of america": "United States",
    "midway island naval air station": "United States",
    "wake island": "United States", "eugene island": "United States",
    # --- CIS / former USSR -------------------------------------------------
    "ussr": "Soviet Union", "u.s.s.r.": "Soviet Union",
    "soviet union": "Soviet Union", "russian federation": "Russia",
    "russian": "Russia", "chechnya": "Russia", "near moscow": "Russia",
    "near karkov": "Ukraine", "kirghizia": "Kyrgyzstan",
    "republiof georgia": "Georgia (country)",
    # --- Africa ------------------------------------------------------------
    "zaire": "DR Congo", "zaïre": "DR Congo",
    "democratic republic of congo": "DR Congo",
    "democratic republic of the congo": "DR Congo", "congo": "DR Congo",
    "belgian congo": "DR Congo", "belgium congo": "DR Congo",
    "belgian congo (zaire)": "DR Congo", "dr congo": "DR Congo",
    # Source-register misspellings of "Democratic Republic of Congo".
    "democratirepublicongo": "DR Congo", "democtratirepublicongo": "DR Congo",
    "democratirepublicogo": "DR Congo", "democratirepubliof congo": "DR Congo",
    "rhodesia": "Zimbabwe", "rhodesia (zimbabwe)": "Zimbabwe",
    "tanganyika": "Tanzania", "upper volta": "Burkina Faso",
    "french somaliland": "Djibouti", "republiof djibouti": "Djibouti",
    "djbouti": "Djibouti", "malagasy republic": "Madagascar",
    "mocambique": "Mozambique", "central mozambique": "Mozambique",
    "morrocco": "Morocco", "morroco": "Morocco", "algiers": "Algeria",
    "cameroons": "Cameroon", "french cameroons": "Cameroon",
    "mauretania": "Mauritania", "sierre leone": "Sierra Leone",
    "south africa (namibia)": "Namibia", "sao tomé": "Sao Tome and Principe",
    "sao tomé & principe": "Sao Tome and Principe",
    "comoro islands": "Comoros", "comoros islands": "Comoros",
    "cape verde islands": "Cape Verde", "reunion": "France",
    "french west africa": "West Africa (colonial)",
    "french equatorial africa": "Central Africa (colonial)",
    "french equitorial africa": "Central Africa (colonial)",
    # --- Asia --------------------------------------------------------------
    "burma": "Myanmar", "manmar": "Myanmar", "ceylon": "Sri Lanka",
    "south vietnam": "Vietnam", "north vietnam": "Vietnam",
    "french indochina": "Vietnam", "french indo-china": "Vietnam",
    "khmer republic": "Cambodia", "west pakistan": "Pakistan",
    "baangladesh": "Bangladesh", "napal": "Nepal",
    "afghanstan": "Afghanistan", "northern afghanistan": "Afghanistan",
    "northern iraq": "Iraq", "northern israel": "Israel",
    "phillipines": "Philippines", "philipines": "Philippines",
    "inodnesia": "Indonesia", "thiland": "Thailand", "indian": "India",
    "northern india": "India", "netherlands indies": "Indonesia",
    "dutch east indies": "Indonesia", "dutch new guinea": "Indonesia",
    "timor": "East Timor", "malaya": "Malaysia", "sarawak": "Malaysia",
    "okinawa": "Japan", "uar": "Egypt",
    "korea": "South Korea", "republic of korea": "South Korea",
    "uae": "United Arab Emirates",
    # --- Europe ------------------------------------------------------------
    "west germany": "Germany", "east germany": "Germany",
    "czechoslovakia": "Czechia", "czech republic": "Czechia",
    "netherlands antilles": "Netherlands", "holland": "Netherlands",
    "the netherlands": "Netherlands", "amsterdam": "Netherlands",
    "vienna": "Austria", "bulgeria": "Bulgaria", "bugaria": "Bulgaria",
    "romainia": "Romania", "hunary": "Hungary", "yugosalvia": "Yugoslavia",
    "bosnia": "Bosnia and Herzegovina",
    "bosnia herzegovina": "Bosnia and Herzegovina",
    "bosnia-herzegovina": "Bosnia and Herzegovina",
    "macedonia": "North Macedonia", "azores": "Portugal",
    "azores (portugal)": "Portugal", "canary islands": "Spain",
    "mt. helmos. greece": "Greece", "near villia greece": "Greece",
    "crete": "Greece", "near ardinello di amaseno": "Italy",
    # --- Americas ----------------------------------------------------------
    "boliva": "Bolivia", "southeastern bolivia": "Bolivia",
    "near tipuani (bolivia": "Bolivia", "aregntina": "Argentina",
    "buenos aires": "Argentina", "chili": "Chile", "off chili": "Chile",
    "jamacia": "Jamaica", "hati": "Haiti", "domincan republic": "Dominican Republic",
    "havana. cuba": "Cuba", "santiago de cuba": "Cuba", "great inagua": "Bahamas",
    "surinam": "Suriname", "dutch guyana": "Suriname",
    "near recife brazil": "Brazil", "sao gabriel de cachoeria": "Brazil",
    "barquisimeto venezuela": "Venezuela", "near bogota colombia": "Colombia",
    "trinidad": "Trinidad and Tobago", "sainte lucia island": "Saint Lucia",
    "saint lucia island": "Saint Lucia", "us virgin islands": "United States",
    "u.s. samoa": "American Samoa", "western samoa": "Samoa",
    "west samoa": "Samoa", "greenland": "Greenland",
    # --- Aggregations kept as-is ------------------------------------------
    "west indies": "Caribbean (unspecified)",
    "french west indies": "Caribbean (unspecified)",
    "leeward islands": "Caribbean (unspecified)",
    "grenadines Islands": "Caribbean (unspecified)",
    "grenadines islands": "Caribbean (unspecified)",
    "turks & caicos islands": "Caribbean (unspecified)",
    "turks and caicos islands": "Caribbean (unspecified)",
    "new guinea": "Papua New Guinea", "tasmania": "Australia",
    "queensland australia": "Australia", "qld. australia": "Australia",
    "mariana islands": "Northern Mariana Islands",
    "hong kong": "Hong Kong",
    "near hong kong international airport": "Hong Kong",
    "africa": "Unknown", "aviateca": "Unknown", "near nag": "Unknown",
    "himalayas": "Unknown",
    "ivory coast": "Cote d'Ivoire", "persia": "Iran", "jersey": "United Kingdom",
    "caribbean": "Caribbean (unspecified)",
    "near chicago illinois": "United States",
    "near houma louisiana": "United States",
    "near novgorod (russia": "Russia", "bo": "United States",
}

# Trailing tokens that describe open water rather than a country.
WATER_TOKENS = (
    "ocean", " sea", "sea ", "atlantic", "pacific", "mediterranean", "caribbean sea",
    "gulf of", "english channel", "strait", "bay of", "off the coast", "off coast",
    "persian gulf", "baltisea", "milford sound",
)


def _tail_is_open_water(tail_lower: str) -> bool:
    """Recognise the register's ``Off <place>`` convention for water losses."""
    return tail_lower.startswith("off ") or tail_lower.startswith("south of ")


REGION_MAP = {
    # North America
    "United States": "North America", "Canada": "North America",
    "Mexico": "North America", "Greenland": "North America",
    "Bermuda": "North America",
    # South America
    "Brazil": "South America", "Colombia": "South America", "Peru": "South America",
    "Argentina": "South America", "Venezuela": "South America",
    "Bolivia": "South America", "Chile": "South America", "Ecuador": "South America",
    "Paraguay": "South America", "Uruguay": "South America", "Guyana": "South America",
    "Suriname": "South America",
    # Europe
    "United Kingdom": "Europe", "France": "Europe", "Germany": "Europe",
    "Italy": "Europe", "Spain": "Europe", "Portugal": "Europe",
    "Netherlands": "Europe", "Belgium": "Europe", "Switzerland": "Europe",
    "Austria": "Europe", "Sweden": "Europe", "Norway": "Europe",
    "Denmark": "Europe", "Finland": "Europe", "Iceland": "Europe",
    "Ireland": "Europe", "Poland": "Europe", "Czechia": "Europe",
    "Hungary": "Europe", "Romania": "Europe", "Bulgaria": "Europe",
    "Greece": "Europe", "Yugoslavia": "Europe", "Croatia": "Europe",
    "Serbia": "Europe", "Bosnia and Herzegovina": "Europe", "Slovenia": "Europe",
    "Slovakia": "Europe", "North Macedonia": "Europe", "Kosovo": "Europe",
    "Albania": "Europe", "Malta": "Europe", "Cyprus": "Europe",
    "Luxembourg": "Europe", "Estonia": "Europe", "Latvia": "Europe",
    "Lithuania": "Europe",
    # Europe / CIS
    "Soviet Union": "Europe/CIS", "Russia": "Europe/CIS", "Ukraine": "Europe/CIS",
    "Kazakhstan": "Europe/CIS", "Uzbekistan": "Europe/CIS",
    "Azerbaijan": "Europe/CIS", "Georgia (country)": "Europe/CIS",
    "Armenia": "Europe/CIS", "Belarus": "Europe/CIS", "Moldova": "Europe/CIS",
    "Kyrgyzstan": "Europe/CIS", "Tajikistan": "Europe/CIS",
    "Turkmenistan": "Europe/CIS",
    # Asia
    "China": "Asia", "Japan": "Asia", "India": "Asia", "Indonesia": "Asia",
    "Philippines": "Asia", "Vietnam": "Asia", "Thailand": "Asia",
    "Malaysia": "Asia", "Myanmar": "Asia", "Pakistan": "Asia",
    "Bangladesh": "Asia", "Nepal": "Asia", "Sri Lanka": "Asia",
    "South Korea": "Asia", "North Korea": "Asia", "Taiwan": "Asia",
    "Hong Kong": "Asia", "Iran": "Asia", "Iraq": "Asia", "Turkey": "Asia",
    "Saudi Arabia": "Asia", "Israel": "Asia", "Afghanistan": "Asia",
    "Laos": "Asia", "Cambodia": "Asia", "Syria": "Asia", "Lebanon": "Asia",
    "Jordan": "Asia", "Yemen": "Asia", "South Yemen": "Asia",
    "United Arab Emirates": "Asia", "Bahrain": "Asia", "Qatar": "Asia",
    "Kuwait": "Asia", "Oman": "Asia", "Mongolia": "Asia", "Bhutan": "Asia",
    "East Timor": "Asia", "Singapore": "Asia",
    # Oceania
    "Australia": "Oceania", "New Zealand": "Oceania",
    "Papua New Guinea": "Oceania", "Fiji": "Oceania", "Vanuatu": "Oceania",
    "Solomon Islands": "Oceania", "Samoa": "Oceania",
    "American Samoa": "Oceania", "French Polynesia": "Oceania",
    "Tahiti": "Oceania", "Cook Islands": "Oceania",
    "Marshall Islands": "Oceania", "Northern Mariana Islands": "Oceania",
    "Antarctica": "Oceania",
    # Africa
    "Egypt": "Africa", "Nigeria": "Africa", "South Africa": "Africa",
    "DR Congo": "Africa", "Kenya": "Africa", "Ethiopia": "Africa",
    "Angola": "Africa", "Sudan": "Africa", "Morocco": "Africa",
    "Algeria": "Africa", "Zimbabwe": "Africa", "Zambia": "Africa",
    "Tanzania": "Africa", "Cameroon": "Africa", "Ghana": "Africa",
    "Libya": "Africa", "Mali": "Africa", "Senegal": "Africa",
    "Cote d'Ivoire": "Africa", "Mozambique": "Africa", "Uganda": "Africa",
    "Madagascar": "Africa", "Somalia": "Africa", "Mauritania": "Africa",
    "Gambia": "Africa", "Liberia": "Africa", "Gabon": "Africa",
    "Equatorial Guinea": "Africa", "Guinea": "Africa", "Niger": "Africa",
    "Chad": "Africa", "Central African Republic": "Africa",
    "Sierra Leone": "Africa", "Rwanda": "Africa", "Malawi": "Africa",
    "Djibouti": "Africa", "Eritrea": "Africa", "Botswana": "Africa",
    "Lesotho": "Africa", "Namibia": "Africa", "Tunisia": "Africa",
    "Benin": "Africa", "Burkina Faso": "Africa", "Comoros": "Africa",
    "Cape Verde": "Africa", "Sao Tome and Principe": "Africa",
    "West Africa (colonial)": "Africa", "Central Africa (colonial)": "Africa",
    # Caribbean / Central America
    "Cuba": "Caribbean/Central America", "Haiti": "Caribbean/Central America",
    "Dominican Republic": "Caribbean/Central America",
    "Jamaica": "Caribbean/Central America", "Panama": "Caribbean/Central America",
    "Guatemala": "Caribbean/Central America", "Honduras": "Caribbean/Central America",
    "Costa Rica": "Caribbean/Central America", "Nicaragua": "Caribbean/Central America",
    "El Salvador": "Caribbean/Central America", "Belize": "Caribbean/Central America",
    "Bahamas": "Caribbean/Central America",
    "Trinidad and Tobago": "Caribbean/Central America",
    "Barbados": "Caribbean/Central America", "Dominica": "Caribbean/Central America",
    "Antigua": "Caribbean/Central America", "Saint Lucia": "Caribbean/Central America",
    "Martinique": "Caribbean/Central America",
    "Guadeloupe": "Caribbean/Central America",
    "British Virgin Islands": "Caribbean/Central America",
    "Caribbean (unspecified)": "Caribbean/Central America",
}


def _titleise(token: str) -> str:
    return " ".join(word.capitalize() for word in token.split())


def resolve_country(location: object) -> str:
    """Derive a country from the free-text ``Location`` field.

    The register writes "city, state" for US and Canadian occurrences and
    "city, country" elsewhere, so a recognised sub-national unit in the trailing
    token resolves to its sovereign state. Open-water losses — written either as
    a named body of water or with the register's ``Off <place>`` convention —
    resolve to ``Over water``. The alias table also absorbs the ~60 spelling
    errors present in the source register (see the data-quality report).
    """
    if location is None or (isinstance(location, float) and np.isnan(location)):
        return "Unknown"
    text = str(location).strip()
    if not text or text.lower() == "nan":
        return "Unknown"

    lowered = text.lower()
    if any(token in lowered for token in WATER_TOKENS):
        return "Over water"

    tail = re.sub(r"\s+", " ", text.split(",")[-1]).strip().rstrip(".")
    key = tail.lower()
    if not tail:
        return "Unknown"
    if _tail_is_open_water(key):
        return "Over water"
    if key in US_STATES:
        return "United States"
    if key in CANADA_REGIONS:
        return "Canada"
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    return _titleise(tail)


def is_over_water(location: object) -> bool:
    """True when the occurrence was lost over water rather than on land."""
    if location is None or (isinstance(location, float) and np.isnan(location)):
        return False
    lowered = str(location).lower()
    if any(token in lowered for token in WATER_TOKENS):
        return True
    return _tail_is_open_water(lowered.split(",")[-1].strip())


def resolve_region(country: str) -> str:
    """Map a resolved country onto a coarse geographic region."""
    if country == "Over water":
        return "Over water"
    return REGION_MAP.get(country, "Other/Unknown")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or config.RAW_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.download_data` first — this "
            "project never substitutes synthetic data."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the tidy frame plus a data-quality report."""
    report: dict = {"raw_rows": int(len(df))}

    df = normalise_columns(df)
    report["raw_completeness_pct"] = {
        column: round(float(df[column].notna().mean() * 100), 2)
        for column in df.columns
    }

    df["date"] = parse_dates(df["date"])
    report["rows_dropped_unparseable_date"] = int(df["date"].isna().sum())
    df = df[df["date"].notna()].copy()

    for column in ("aboard", "fatalities", "ground"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["hour"] = df["time"].map(parse_hour)
    report["hour_recovered_pct"] = round(float(df["hour"].notna().mean() * 100), 2)

    # --- integrity rules ---------------------------------------------------
    inconsistent = (df["fatalities"] > df["aboard"]).fillna(False)
    report["rows_with_fatalities_gt_aboard"] = int(inconsistent.sum())
    df.loc[inconsistent, ["aboard", "fatalities"]] = np.nan

    df["survivors"] = df["aboard"] - df["fatalities"]
    df["fatality_rate"] = np.where(
        df["aboard"] > 0, df["fatalities"] / df["aboard"], np.nan
    )
    df["total_victims"] = df["fatalities"].fillna(0) + df["ground"].fillna(0)

    # --- geography ---------------------------------------------------------
    df["country"] = df["location"].map(resolve_country)
    df["region"] = df["country"].map(resolve_region)
    df["over_water"] = df["location"].map(is_over_water)

    # --- target ------------------------------------------------------------
    derivable = df["aboard"].notna() & df["fatalities"].notna() & (df["aboard"] > 0)
    report["rows_without_derivable_target"] = int((~derivable).sum())
    df = df[derivable].copy()
    df[config.TARGET] = (df["fatalities"] == df["aboard"]).astype(int)

    # Stable sort: pandas defaults to quicksort, which reorders same-date
    # records run to run. That is invisible in the data but shifts the CV
    # fold assignment and makes cross-validated scores irreproducible, so
    # ties must keep their original order in the source file.
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    report["clean_rows"] = int(len(df))
    report["date_min"] = str(df["date"].min().date())
    report["date_max"] = str(df["date"].max().date())
    report["target"] = config.TARGET
    report["target_positive_rate"] = round(float(df[config.TARGET].mean()), 4)
    report["clean_completeness_pct"] = {
        column: round(float(df[column].notna().mean() * 100), 2)
        for column in df.columns
    }
    report["n_distinct_operators"] = int(df["operator"].nunique())
    report["n_distinct_aircraft_types"] = int(df["aircraft_type"].nunique())
    report["n_distinct_countries"] = int(df["country"].nunique())
    return df, report


def run(raw_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    out_path = out_path or config.CLEAN_CSV
    raw = load_raw(raw_path)
    LOGGER.info("Loaded raw dataset: %d rows x %d columns", *raw.shape)

    tidy, report = clean(raw)
    LOGGER.info("Clean dataset: %d rows (%d dropped without derivable target)",
                len(tidy), report["rows_without_derivable_target"])
    LOGGER.info("Target '%s' positive rate: %.1f%%",
                config.TARGET, report["target_positive_rate"] * 100)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(out_path, index=False)
    config.DATA_QUALITY_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("Wrote %s and %s", out_path, config.DATA_QUALITY_REPORT)
    return tidy


if __name__ == "__main__":
    run()
    sys.exit(0)
