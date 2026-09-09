"""Acquisition of the real historical crash dataset.

Contract: this project uses **real, historical data only**. Nothing here
generates, simulates or augments records. The script tries, in order:

1. the official Kaggle CLI (``kaggle datasets download``) when credentials are
   configured;
2. public verbatim mirrors of the exact same CSV, over HTTPS.

Whatever answers first is validated against the canonical Kaggle schema and row
count before being accepted, and a manifest with the SHA-256 digest is written
to ``data/metadata/`` so an auditor can reproduce the exact input.

Usage
-----
    python -m src.download_data [--force]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from src import config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
)
LOGGER = logging.getLogger("download_data")

USER_AGENT = "planes-crashes-pipeline/1.0 (+https://github.com/blakro/planes_crashes)"
HTTP_TIMEOUT = 120


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def sha256_of(path: Path) -> str:
    """Return the SHA-256 digest of a file, streamed so memory stays flat."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_header(name: str) -> str:
    return name.strip().lstrip("﻿").lower()


def validate_csv_bytes(payload: bytes) -> tuple[bool, str, int]:
    """Check that ``payload`` really is the Kaggle crash dataset.

    Returns ``(is_valid, reason, n_rows)``. Mirrors sometimes prepend an
    unnamed index column or lower-case the headers; both are tolerated, but the
    substantive columns and the volumetry must match.
    """
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = payload.decode("latin-1")
        except UnicodeDecodeError:  # pragma: no cover - defensive
            return False, "payload is not decodable text", 0

    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return False, "file is empty", 0

    present = {_normalise_header(c) for c in header}
    # Aliases used by the mirrors for the same underlying Kaggle columns.
    aliases = {
        "flight #": {"flight #", "flight_number", "flight#"},
        "cn/in": {"cn/in", "cn_in", "cnin"},
        "summary": {"summary", "description"},
    }
    missing = []
    for column in config.EXPECTED_RAW_COLUMNS:
        key = column.lower()
        accepted = aliases.get(key, {key})
        if not (present & accepted):
            missing.append(column)
    if missing:
        return False, f"missing expected column(s): {', '.join(missing)}", 0

    n_rows = sum(1 for _ in reader)
    if n_rows < config.MIN_EXPECTED_ROWS:
        return False, f"only {n_rows} rows, expected >= {config.MIN_EXPECTED_ROWS}", n_rows

    return True, "ok", n_rows


# --------------------------------------------------------------------------- #
# Source 1 — official Kaggle CLI
# --------------------------------------------------------------------------- #
def _kaggle_credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def try_kaggle_cli() -> tuple[bytes | None, str]:
    """Attempt the official download path. Returns ``(payload, provenance)``."""
    if shutil.which("kaggle") is None:
        return None, "kaggle CLI not installed"
    if not _kaggle_credentials_present():
        return None, "kaggle CLI present but no credentials configured"

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "kaggle", "datasets", "download", "-d", config.KAGGLE_DATASET_SLUG,
            "-p", tmp, "--force",
        ]
        LOGGER.info("Trying Kaggle CLI: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            return None, f"kaggle CLI failed: {exc}"

        for archive in Path(tmp).glob("*.zip"):
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".csv"):
                        return zf.read(member), f"kaggle CLI ({config.KAGGLE_DATASET_SLUG})"
        for csv_file in Path(tmp).glob("*.csv"):
            return csv_file.read_bytes(), f"kaggle CLI ({config.KAGGLE_DATASET_SLUG})"

    return None, "kaggle CLI produced no CSV"


# --------------------------------------------------------------------------- #
# Source 2 — public HTTPS mirrors of the same file
# --------------------------------------------------------------------------- #
def try_mirrors(urls: tuple[str, ...] = config.MIRROR_URLS) -> tuple[bytes | None, str]:
    for url in urls:
        LOGGER.info("Trying mirror: %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                payload = response.read()
        except Exception as exc:  # noqa: BLE001 - any transport error is a skip
            LOGGER.warning("  mirror unreachable (%s: %s)", type(exc).__name__, exc)
            continue

        valid, reason, n_rows = validate_csv_bytes(payload)
        if not valid:
            LOGGER.warning("  mirror rejected: %s", reason)
            continue

        LOGGER.info("  accepted (%d data rows)", n_rows)
        return payload, url

    return None, "all mirrors failed"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def download(force: bool = False, destination: Path | None = None) -> Path:
    """Fetch the dataset to ``destination`` and write the provenance manifest."""
    destination = destination or config.RAW_CSV

    if destination.exists() and not force:
        LOGGER.info("Raw dataset already present at %s (use --force to refetch)",
                    destination)
        return destination

    payload, provenance = try_kaggle_cli()
    if payload is not None:
        valid, reason, _ = validate_csv_bytes(payload)
        if not valid:
            LOGGER.warning("Kaggle CLI payload rejected: %s", reason)
            payload = None
    else:
        LOGGER.info("Kaggle CLI unavailable (%s); falling back to public mirrors",
                    provenance)

    if payload is None:
        payload, provenance = try_mirrors()

    if payload is None:
        raise RuntimeError(
            "Could not acquire the real dataset from Kaggle or any mirror. "
            "This project forbids synthetic substitutes, so the pipeline stops "
            "here. Configure Kaggle credentials (~/.kaggle/kaggle.json) or "
            "check outbound network access."
        )

    valid, reason, n_rows = validate_csv_bytes(payload)
    if not valid:  # pragma: no cover - defensive, mirrors are pre-validated
        raise RuntimeError(f"Acquired file failed validation: {reason}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)

    manifest = {
        "dataset": "Airplane Crashes and Fatalities Since 1908",
        "kaggle_slug": config.KAGGLE_DATASET_SLUG,
        "kaggle_page": config.KAGGLE_SOURCE_URL,
        "resolved_source": provenance,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": str(destination.relative_to(config.PROJECT_ROOT)),
        "bytes": destination.stat().st_size,
        "sha256": sha256_of(destination),
        "data_rows": n_rows,
        "synthetic_data_used": False,
    }
    config.DOWNLOAD_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    config.DOWNLOAD_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    LOGGER.info("Saved %s (%s bytes, %d rows)", destination, f"{manifest['bytes']:,}",
                n_rows)
    LOGGER.info("SHA-256: %s", manifest["sha256"])
    LOGGER.info("Manifest: %s", config.DOWNLOAD_MANIFEST)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="refetch even if the raw file already exists")
    args = parser.parse_args(argv)
    download(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
