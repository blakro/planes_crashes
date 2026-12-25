"""The tables of the README and of both reports must match ``reports/metrics``.

The documents are written by hand, the figures they quote are not. Each table is
found by its header, and every number is compared with the metrics files at the
precision it is printed with.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.check_reproducibility import data_differences, differences

README = config.PROJECT_ROOT / "README.md"
REPORT = config.PROJECT_ROOT / "docs" / "EXECUTIVE_REPORT.md"
DOSSIER = config.PROJECT_ROOT / "docs" / "MODEL_VALIDATION_DOSSIER.md"

EVALUATION = json.loads(
    (config.METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
QUALITY = json.loads(config.DATA_QUALITY_REPORT.read_text(encoding="utf-8"))
INSIGHTS = EVALUATION["descriptive_insights"]
ERRORS = EVALUATION["error_analysis"]
CHAMPION, BENCHMARK = (
    EVALUATION["test_metrics"][EVALUATION[role]] for role in ("champion", "benchmark"))


# --------------------------------------------------------------------------- #
# Reading Markdown
# --------------------------------------------------------------------------- #
def table(path: Path, *header: str) -> list[list[str]]:
    """Rows of the only table of ``path`` whose header starts with ``header``."""
    found, rows, inside = [], [], False
    for line in [*path.read_text(encoding="utf-8").splitlines(), ""]:
        if line.startswith("|"):
            cells = [c.replace("*", "").strip() for c in line.strip().strip("|").split("|")]
            if inside:
                rows.append(cells)
            elif tuple(cells[:len(header)]) == header:
                inside = True
        elif inside:
            found.append(rows[1:])  # rows[0] is the |---|---| line
            rows, inside = [], False
    assert len(found) == 1, f"{len(found)} tables start with {header} in {path.name}"
    return found[0]


def check(cell: str, value: float, french: bool = False) -> None:
    """``cell`` is ``value``, rounded to the precision it is printed with."""
    text = cell.replace("−", "-").replace(" ", "").replace("\u202f", "")
    text = text.replace(",", ".") if french else text.replace(",", "")
    number = re.search(r"[-+]?\d+(?:\.(\d+))?", text)
    assert number, f"no number in {cell!r}"
    printed = float(number.group())
    if "%" in text:
        value *= 100
    decimals = len(number.group(1) or "")
    # Half a unit of the last printed digit, plus the rounding of the JSON.
    margin = 0.5 * 10 ** -decimals + (0.006 if "%" in text else 0.00006)
    assert abs(printed - value) <= margin, f"document says {cell!r}, metrics say {value}"


def check_rows(rows: list[list[str]], expected: list[tuple]) -> None:
    """One row per expected tuple, in order; ``None`` skips a cell."""
    assert len(rows) == len(expected)
    for cells, values in zip(rows, expected, strict=True):
        for cell, value in zip(cells, values, strict=False):
            if isinstance(value, str):
                assert value in cell, f"{value!r} expected in {cell!r}"
            elif value is not None:
                check(cell, value)


# --------------------------------------------------------------------------- #
# Validation dossier
# --------------------------------------------------------------------------- #
def test_dossier_leaderboard():
    check_rows(
        table(DOSSIER, "Model", "Tier", "CV ROC-AUC"),
        [(None, row["tier"], row["cv_roc_auc"], row["oof_pr_auc"], row["oof_youden_j"],
          None if row["tier"] == "baseline" else row["decision_threshold"])
         for row in EVALUATION["cv_leaderboard"]],
    )


def test_dossier_test_performance():
    keys = ("roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy",
            "balanced_accuracy", "brier_score")
    check_rows(
        table(DOSSIER, "Metric", "XGBoost (champion)"),
        [(None, CHAMPION[k], BENCHMARK[k], CHAMPION[k] - BENCHMARK[k]) for k in keys[:-1]]
        # A lower Brier score is better, so that row reads benchmark minus champion.
        + [(None, CHAMPION["brier_score"], BENCHMARK["brier_score"],
            BENCHMARK["brier_score"] - CHAMPION["brier_score"])],
    )


def test_dossier_confusion_matrices():
    check_rows(
        table(DOSSIER, "", "TN", "FP"),
        [(f"t={m['threshold']:.3f}", *(m["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp")))
         for m in (CHAMPION, BENCHMARK)],
    )


def test_dossier_operating_points():
    rejected = EVALUATION["test_metrics_at_f1_max_threshold"][EVALUATION["champion"]]
    for row, metrics in zip(table(DOSSIER, "Policy", "Threshold"), (rejected, CHAMPION),
                            strict=True):
        for cell, key in zip(row[1:6], ("threshold", "f1", "precision", "recall",
                                        "balanced_accuracy"), strict=True):
            check(cell, metrics[key])
        matrix = metrics["confusion_matrix"]
        assert row[6] == " / ".join(str(matrix[k]) for k in ("tn", "fp", "fn", "tp"))


def test_dossier_most_confident_misses():
    check_rows(
        table(DOSSIER, "Date", "Occurrence", "Aboard"),
        [(miss["date"], None, miss["aboard"], miss["fatalities"], miss["score"])
         for miss in ERRORS["most_confident_misses"]],
    )


def test_dossier_accuracy_by_aircraft_size():
    check_rows(
        table(DOSSIER, "Occupants", "n (test)"),
        [(band["aboard_band"].replace("-", "–"), band["n"], band["actual_rate"],
          band["predicted_rate"], band["accuracy"]) for band in ERRORS["by_aircraft_size"]],
    )


def test_dossier_expanding_window():
    split = EVALUATION["split"]
    check_rows(
        table(DOSSIER, "Train", "Test window"),
        [(str(w["train_before"]), w["test_window"].replace("-", "–"), w["n_train"], w["n_test"],
          w["roc_auc"], w["pr_auc"]) for w in EVALUATION["expanding_window_cv"]]
        + [(str(split["split_year"]), None, split["n_train"], split["n_test"],
            CHAMPION["roc_auc"], CHAMPION["pr_auc"])],
    )


def test_dossier_brier_scores():
    no_skill = CHAMPION["positive_rate"] * (1 - CHAMPION["positive_rate"])
    check_rows(
        table(DOSSIER, "Model", "Brier score"),
        [(None, m["brier_score"], m["brier_score"] - no_skill) for m in (CHAMPION, BENCHMARK)],
    )


def test_dossier_leakage_uplift():
    stress = EVALUATION["leakage_stress_test"]
    check_rows(
        table(DOSSIER, "Configuration", "Test ROC-AUC"),
        [(None, stress["production_test_roc_auc"]), (None, stress["with_narrative_test_roc_auc"]),
         (None, stress["uplift"])],
    )


def test_dossier_shap_ranking():
    rows = table(DOSSIER, "Rank", "Feature")
    check_rows(
        rows,
        [(rank, item["feature"], item["mean_abs_shap"]) for rank, item in
         enumerate(EVALUATION["explainability"]["global_top20"][:len(rows)], start=1)],
    )


def test_dossier_drift_baseline():
    drift = {row["feature"]: row for row in EVALUATION["drift_baseline"]["features"]}
    rows = table(DOSSIER, "Feature", "PSI")
    assert {row[0].strip("`") for row in rows} <= drift.keys()
    for name, psi, status in rows:
        expected = drift[name.strip("`")]
        check(psi, expected["psi_train_vs_test"])
        assert status.split(" — ")[0] in expected["status"]


# --------------------------------------------------------------------------- #
# Executive report
# --------------------------------------------------------------------------- #
def test_report_key_indicators():
    values = {row[0]: row[1] for row in table(REPORT, "Indicator", "Value")}
    coverage = INSIGHTS["coverage"]
    for label, value in (
        ("Occurrences in scope", coverage["occurrences"]),
        ("Total people aboard", coverage["total_aboard"]),
        ("On-board fatalities", coverage["total_onboard_fatalities"]),
        ("Ground fatalities", coverage["total_ground_fatalities"]),
        ("Overall occupant survival rate (given a crash)", coverage["overall_survival_rate"]),
        ("Occurrences with no survivors", coverage["no_survivor_share"]),
        ("Distinct operators", QUALITY["n_distinct_operators"]),
        ("Distinct aircraft types", QUALITY["n_distinct_aircraft_types"]),
    ):
        check(values[label], value)


def test_report_by_decade():
    rows = table(REPORT, "Decade", "Occurrences")
    decades = {f"{row['decade']}s": row for row in INSIGHTS["by_decade"]}
    check_rows(
        rows,
        [(name, d["crashes"], d["aboard"], d["fatalities"], d["survival_rate"],
          d["no_survivor_rate"], d["mean_aboard"])
         for name, d in ((row[0], decades[row[0]]) for row in rows)],
    )


def test_report_by_aircraft_size():
    check_rows(
        table(REPORT, "People aboard", "Occurrences"),
        [(band["aboard_band"].replace("-", "–"), band["occurrences"], band["no_survivor_rate"])
         for band in INSIGHTS["by_aircraft_size"]],
    )


def test_report_by_manufacturer():
    rows = table(REPORT, "Manufacturer", "Occurrences")
    known = {row["manufacturer"]: row for row in INSIGHTS["by_manufacturer"]}
    check_rows(
        rows,
        [(name, m["occurrences"], m["aboard"] / m["occurrences"], m["fatality_rate"],
          m["no_survivor_rate"]) for name, m in ((row[0], known[row[0]]) for row in rows)],
    )


def test_report_by_phase_of_flight():
    labels = {"Cruise": "cruise", "Climb": "climb", "Approach": "approach",
              "Take-off": "takeoff", "Landing": "landing", "Ground / taxi": "ground"}
    phases = {row["primary_phase"]: row for row in INSIGHTS["by_phase_of_flight"]}
    rows = table(REPORT, "Phase", "Occurrences")
    assert len(rows) == len(phases)
    check_rows(
        rows,
        [(None, p["occurrences"], p["fatality_rate"], p["no_survivor_rate"])
         for p in (phases[labels[row[0]]] for row in rows)],
    )


def test_report_by_cause():
    causes = {row["occurrences"]: row for row in INSIGHTS["by_cause"].values()}
    rows = table(REPORT, "Cause cue", "Occurrences")
    assert len(rows) == len(INSIGHTS["by_cause"])
    # Fire and mechanical failure have the same number of occurrences.
    twins = [INSIGHTS["by_cause"][name] for name in ("mechanical", "fire")]
    for label, occurrences, share, fatality, no_survivor in rows:
        count = int(occurrences.replace(",", ""))
        cause = twins["Fire" in label] if count == twins[0]["occurrences"] else causes[count]
        check(share, cause["share_of_documented_occurrences"])
        check(fatality, cause["fatality_rate"])
        check(no_survivor, cause["no_survivor_rate"])


def test_report_by_operator_category():
    rows = table(REPORT, "Operator category", "Occurrences")
    known = {row["operator_category"]: row for row in INSIGHTS["by_operator_category"]}
    check_rows(
        rows,
        [(name, o["occurrences"], o["aboard"], o["fatality_rate"], o["no_survivor_rate"])
         for name, o in ((row[0], known[row[0]]) for row in rows)],
    )


def test_report_deadliest_occurrences():
    worst = INSIGHTS["deadliest_occurrences"]
    check_rows(
        table(REPORT, "Date", "Operator", "Aircraft"),
        [(w["date"], None, None, None, w["aboard"], w["fatalities"]) for w in worst],
    )
    # A sentence that once contradicted the table right above it.
    words = {8: "Eight", 9: "Nine", 10: "All ten"}
    total_losses = sum(w["aboard"] == w["fatalities"] for w in worst)
    assert f"{words[total_losses]} of the ten killed everyone aboard" in REPORT.read_text(
        encoding="utf-8")


# --------------------------------------------------------------------------- #
# README (in French: decimal comma)
# --------------------------------------------------------------------------- #
def test_readme_model_comparison():
    rows = table(README, "", "XGBoost (avancé)")
    expected = [("roc_auc",), ("brier_score",), ("accuracy",), ("confusion_matrix", "fn")]
    for row, keys in zip(rows, expected, strict=True):
        for cell, value in zip(row[1:], (CHAMPION, BENCHMARK), strict=True):
            for key in keys:
                value = value[key]
            check(cell, value, french=True)


def test_readme_accuracy_by_aircraft_size():
    bands = {band["aboard_band"]: band for band in ERRORS["by_aircraft_size"]}
    large = [bands["100-199"], bands["200+"]]
    expected = {
        **{name.replace("-", " à "): bands[name]["accuracy"]
           for name in ("1-2", "3-9", "10-19", "20-49")},
        "100 et plus": (sum(b["n"] * b["accuracy"] for b in large)
                        / sum(b["n"] for b in large)),
    }
    rows = table(README, "Personnes à bord", "Justesse du modèle")
    assert [row[0] for row in rows] == list(expected)
    for name, accuracy in rows:
        check(accuracy, expected[name], french=True)


def test_readme_misses_and_leakage():
    for row, miss in zip(table(README, "Accident", "À bord"),
                         ERRORS["most_confident_misses"][:3], strict=True):
        for cell, key in zip(row[1:], ("aboard", "fatalities", "score"), strict=True):
            check(cell, miss[key], french=True)
    stress = EVALUATION["leakage_stress_test"]
    for row, key in zip(table(README, "Configuration", "ROC-AUC"),
                        ("production_test_roc_auc", "with_narrative_test_roc_auc", "uplift"),
                        strict=True):
        check(row[1], stress[key], french=True)


# --------------------------------------------------------------------------- #
# The checks themselves
# --------------------------------------------------------------------------- #
def test_check_refuses_a_wrong_number():
    check("0.713", 0.7132)
    check("0.7", 0.7132)
    check("−0.0364", -0.0364)
    check("1,619", 1619)
    check("31.0%", 0.3101)
    check("0,713", 0.7132, french=True)
    for cell, value in (("0.714", 0.7132), ("1,619", 1618), ("31.0%", 0.312)):
        with pytest.raises(AssertionError):
            check(cell, value)


def test_differences_ignores_fit_times_and_float_noise():
    before = {"auc": 0.7091, "fit_seconds": 3.1, "rows": [1, 2]}
    assert differences(before, {"auc": 0.7091 + 1e-9, "fit_seconds": 9.9, "rows": [1, 2]}) == []
    changed = differences(before, {"auc": 0.7076, "rows": [1], "extra": 0})
    assert [line.split(":")[0] for line in changed] == ["/auc", "/extra", "/rows"]


def test_data_differences_accepts_processor_noise_and_nothing_larger():
    before = pd.DataFrame({
        "aboard": [3, 9], "log_aboard": [1.3862943611198906, float("nan")], "phase": ["TO", None]})
    noise = before.assign(log_aboard=[1.3862943611198908, float("nan")])
    assert data_differences(before, noise, "f") == []
    changed = before.assign(aboard=[3, 8], log_aboard=[1.38629437, 0.0], phase=["TO", "LD"])
    assert data_differences(before, changed, "f") == [
        "f/aboard: 1 row(s) differ", "f/log_aboard: 2 row(s) differ", "f/phase: 1 row(s) differ"]
    assert data_differences(before, before.iloc[:1], "f") == ["f: 2 rows published, 1 now"]
    assert data_differences(before, before[["phase", "aboard", "log_aboard"]], "f") == [
        "f: the columns are not the same"]
