"""Acquisition-layer tests: the data contract is enforced, not assumed."""

from __future__ import annotations

import json

import pytest

from src import config, download_data


def _csv_bytes(header: str, n_rows: int) -> bytes:
    body = "\n".join(
        "09/17/1908,17:18,X,Y,,Z,T,R,1,2,1,0,S" for _ in range(n_rows)
    )
    return (header + "\n" + body).encode()


CANONICAL_HEADER = (
    "Date,Time,Location,Operator,Flight #,Route,Type,Registration,cn/In,"
    "Aboard,Fatalities,Ground,Summary"
)


def test_accepts_canonical_kaggle_schema():
    valid, reason, n_rows = download_data.validate_csv_bytes(
        _csv_bytes(CANONICAL_HEADER, config.MIN_EXPECTED_ROWS)
    )
    assert valid, reason
    assert n_rows == config.MIN_EXPECTED_ROWS


def test_accepts_mirror_column_aliases():
    aliased = CANONICAL_HEADER.replace("Flight #", "flight_number") \
                              .replace("cn/In", "cn_In") \
                              .replace("Summary", "description")
    valid, reason, _ = download_data.validate_csv_bytes(
        _csv_bytes(aliased, config.MIN_EXPECTED_ROWS)
    )
    assert valid, reason


def test_rejects_wrong_schema():
    valid, reason, _ = download_data.validate_csv_bytes(
        _csv_bytes("a,b,c", config.MIN_EXPECTED_ROWS)
    )
    assert not valid
    assert "missing expected column" in reason


def test_rejects_truncated_file():
    """A short file is a broken mirror, never something to model on."""
    valid, reason, _ = download_data.validate_csv_bytes(_csv_bytes(CANONICAL_HEADER, 10))
    assert not valid
    assert "expected >=" in reason


def test_rejects_empty_file():
    valid, reason, _ = download_data.validate_csv_bytes(b"")
    assert not valid


def test_mirror_loop_returns_none_when_every_url_fails():
    payload, provenance = download_data.try_mirrors(
        ("https://127.0.0.1:1/definitely-not-there.csv",)
    )
    assert payload is None
    assert provenance == "all mirrors failed"


def test_sha256_is_stable(tmp_path):
    target = tmp_path / "f.csv"
    target.write_bytes(b"abc")
    assert download_data.sha256_of(target) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.skipif(not config.DOWNLOAD_MANIFEST.exists(),
                    reason="dataset not downloaded yet")
def test_manifest_records_real_provenance():
    manifest = json.loads(config.DOWNLOAD_MANIFEST.read_text())
    assert manifest["synthetic_data_used"] is False
    assert manifest["data_rows"] >= config.MIN_EXPECTED_ROWS
    assert len(manifest["sha256"]) == 64
    assert manifest["kaggle_slug"] == config.KAGGLE_DATASET_SLUG
