"""Compare a fresh run with the published data and metrics.

Run the pipeline first, then this module. The reference is the version of
``data`` and ``reports/metrics`` recorded in the last commit, so nothing has to
be copied aside beforehand. Fit times are ignored; everything else must match.

The files are not compared byte for byte: NumPy picks its logarithm routine
according to the processor, which can change the sixteenth digit of
``log_aboard`` from one machine to the next.

Usage
-----
    make all
    python -m src.check_reproducibility
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

JSON_FILES = (
    config.DATA_QUALITY_REPORT,
    config.METRICS_DIR / "training_summary.json",
    config.METRICS_DIR / "evaluation_report.json",
)
DATA_FILES = (config.CLEAN_CSV, config.FEATURES_CSV, config.TRAIN_CSV, config.TEST_CSV)
IGNORED = {"fit_seconds"}
# Far below the four decimals that are published, but above the noise that a
# different processor can leave in the last digits of a float.
TOLERANCE = 1e-6
# The data files hold direct calculations, where that noise stays near 1e-15.
DATA_TOLERANCE = 1e-12


def published(path: Path) -> str:
    """The content of ``path`` as recorded in the last commit."""
    name = path.relative_to(config.PROJECT_ROOT).as_posix()
    result = subprocess.run(
        ["git", "show", f"HEAD:{name}"],
        cwd=config.PROJECT_ROOT, capture_output=True, check=True,
    )
    return result.stdout.decode("utf-8")


def differences(expected: object, actual: object, where: str = "") -> list[str]:
    """Every place where the two structures disagree, as readable lines."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        found = []
        for key in sorted((expected.keys() | actual.keys()) - IGNORED):
            if key not in expected or key not in actual:
                side = "published" if key in expected else "new"
                found.append(f"{where}/{key}: only in the {side} metrics")
            else:
                found += differences(expected[key], actual[key], f"{where}/{key}")
        return found
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{where}: {len(expected)} items published, {len(actual)} now"]
        return [line for i, pair in enumerate(zip(expected, actual, strict=True))
                for line in differences(*pair, f"{where}[{i}]")]
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        same = abs(expected - actual) <= TOLERANCE
    else:
        same = expected == actual
    return [] if same else [f"{where}: {expected!r} published, {actual!r} now"]


def data_differences(expected: pd.DataFrame, actual: pd.DataFrame, where: str) -> list[str]:
    """Every column where two versions of a data file disagree, row by row."""
    if list(expected.columns) != list(actual.columns):
        return [f"{where}: the columns are not the same"]
    if len(expected) != len(actual):
        return [f"{where}: {len(expected)} rows published, {len(actual)} now"]
    found = []
    for column in expected.columns:
        old, new = expected[column], actual[column]
        if pd.api.types.is_float_dtype(old) and pd.api.types.is_float_dtype(new):
            same = np.isclose(old, new, rtol=0, atol=DATA_TOLERANCE, equal_nan=True)
        else:
            same = ((old == new) | (old.isna() & new.isna())).to_numpy(dtype=bool)
        if not same.all():
            found.append(f"{where}/{column}: {int((~same).sum())} row(s) differ")
    return found


def main() -> int:
    found = []
    for path in DATA_FILES:
        found += data_differences(
            pd.read_csv(io.StringIO(published(path)), low_memory=False),
            pd.read_csv(path, low_memory=False),
            path.name,
        )
    for path in JSON_FILES:
        found += differences(
            json.loads(published(path)), json.loads(path.read_text(encoding="utf-8")), path.name)
    if found:
        print(f"{len(found)} difference(s) with the published data and metrics:")
        print("\n".join(f"  {line}" for line in found[:40]))
        return 1
    print("This run gives back the published data and every published metric.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
