"""Compare a fresh run with the published metrics.

Run the pipeline first, then this module. The reference is the version of
``reports/metrics`` recorded in the last commit, so nothing has to be copied
aside beforehand. Fit times are ignored; everything else must match.

Usage
-----
    make all
    python -m src.check_reproducibility
"""

from __future__ import annotations

import json
import subprocess
import sys

from src import config

FILES = ("training_summary.json", "evaluation_report.json")
IGNORED = {"fit_seconds"}
# Far below the four decimals that are published, but above the noise that a
# different processor can leave in the last digits of a float.
TOLERANCE = 1e-6


def published(name: str) -> dict:
    """The metrics file ``name`` as recorded in the last commit."""
    path = (config.METRICS_DIR / name).relative_to(config.PROJECT_ROOT).as_posix()
    result = subprocess.run(
        ["git", "show", f"HEAD:{path}"],
        cwd=config.PROJECT_ROOT, capture_output=True, check=True,
    )
    return json.loads(result.stdout.decode("utf-8"))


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


def main() -> int:
    found = [
        line for name in FILES
        for line in differences(
            published(name),
            json.loads((config.METRICS_DIR / name).read_text(encoding="utf-8")),
            name,
        )
    ]
    if found:
        print(f"{len(found)} difference(s) with the published metrics:")
        print("\n".join(f"  {line}" for line in found[:40]))
        return 1
    print("This run gives back every published metric.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
