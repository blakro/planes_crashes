# Aviation Occurrence Severity — End-to-End Data Science Project

Predicting whether a civil aviation occurrence leaves **no survivors**, from the
real historical register of airplane crashes since 1908, with the model-risk
documentation an independent validation function would ask for.

---

## Data contract

**This project uses real historical data only.** No record is synthesised,
simulated or augmented anywhere in the pipeline.

| | |
|---|---|
| **Dataset** | Airplane Crashes and Fatalities Since 1908 |
| **Kaggle source** | [`saurograndi/airplane-crashes-since-1908`](https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908) |
| **Underlying register** | Aviation Safety Network / *PlaneCrashInfo* historical compilation |
| **Volumetry** | 5,268 raw occurrences → 5,244 modellable |
| **Period** | 17 September 1908 – 8 June 2009 |
| **Provenance record** | `data/metadata/download_manifest.json` (SHA-256, source URL, timestamp) |

`src/download_data.py` tries the official Kaggle CLI first and falls back to
public verbatim mirrors of the same CSV when credentials are not configured.
Whatever answers is validated against the canonical Kaggle schema and row count
before it is accepted — a truncated or mis-shaped file is rejected rather than
modelled on, and the pipeline stops rather than substituting anything generated.

---

## Question the model answers

> Given what is known about a flight **before its outcome** — when it flew, who
> operated it, what airframe, how many people were aboard, where it was — how
> likely is it that an occurrence involving it leaves **no survivors**?

**Target** `no_survivors` = 1 when `fatalities == aboard`.

This is a *conditional severity* model. It is fitted on occurrences only, so it
says nothing about the probability of a crash happening; it estimates
survivability given that one has. That scope is stated because it is the single
easiest thing to misread about the model, and Section 1 of the validation
dossier holds the model owner to it.

---

## Repository layout

```
data/
  raw/          Kaggle CSV exactly as downloaded (immutable)
  processed/    crashes_clean.csv, crashes_features.csv, train.csv, test.csv
  metadata/     download_manifest.json, data_quality_report.json
src/
  config.py            paths, target, split protocol, feature quarantine list
  download_data.py     acquisition + schema validation + SHA-256 manifest
  data_processing.py   parsing, geography resolution, integrity rules
  features.py          row-wise feature engineering + leakage assertions
  train.py             out-of-time split, stratified CV, benchmark vs advanced
  evaluate.py          test metrics, SHAP, leakage stress test, drift baseline
docs/
  EXECUTIVE_REPORT.md          board-level findings and recommendations
  MODEL_VALIDATION_DOSSIER.md  methodology, performance, monitoring plan
reports/
  figures/      ROC/PR, calibration, confusion, SHAP, historical trends
  metrics/      training_summary.json, evaluation_report.json, cv_leaderboard.csv
  models/       fitted pipelines (joblib) — not committed, see below
tests/          pytest suite, including dedicated leakage controls
```

---

## Running it

```bash
pip install -r requirements.txt

python -m src.download_data      # fetch + verify the real register
python -m src.data_processing    # clean, resolve geography, derive the target
python -m src.features           # engineer features
python -m src.train              # split, tune, cross-validate
python -m src.evaluate           # test metrics, SHAP, leakage audit, drift

pytest tests/ -v
```

Or `make all` for the full pipeline, `make test` for the suite.

Every stage is idempotent and writes its outputs to disk, so any stage can be
re-run on its own. `python -m src.download_data --force` refetches the raw file.

The fitted model binaries under `reports/models/` are **not committed** — `make
train` regenerates them, and the pipeline is bit-for-bit reproducible (identical
CV scores to 8 decimal places across runs). The metrics JSON and figures under
`reports/` are committed and are the evidence base every number in the
documentation is drawn from.

---

## How leakage is prevented

Leakage is the failure mode this dataset invites, because most of its columns
describe the aftermath rather than the flight. Four controls, each of which is
tested:

1. **Outcome columns are quarantined by name.** `fatalities`, `ground`,
   `survivors`, `fatality_rate` and the target itself are listed in
   `config.LEAKY_OUTCOME_COLUMNS`, and `features.assert_no_leakage()` raises if
   any reaches a feature matrix. It is called in `train.py` and `evaluate.py`.

2. **The investigator narrative is quarantined too.** The `Summary` field is
   written *after* the investigation and routinely states the death toll. Its
   derived features carry a `nar_` prefix and are excluded from the production
   set — then, in `evaluate.py`, deliberately reintroduced to *measure* the
   uplift they would have bought. The dossier reports that number as evidence.

3. **Nothing is fitted outside a fold.** Every function in `features.py` is
   row-wise; anything that must be fitted (one-hot vocabularies, imputation
   values, scaling) lives inside the scikit-learn pipeline, so it sees only the
   training fold.

4. **The split is out-of-time.** Train on everything before 1997, test on
   everything after, verified disjoint by `assert_temporal_integrity()`.

---

## Documentation

| Document | Audience |
|---|---|
| [`docs/EXECUTIVE_REPORT.md`](docs/EXECUTIVE_REPORT.md) | Executive committee — historical risk picture, KPIs, recommendations |
| [`docs/MODEL_VALIDATION_DOSSIER.md`](docs/MODEL_VALIDATION_DOSSIER.md) | Validation / audit — data lineage, methodology, performance, SHAP, monitoring |

---

## Known limitations

* **Survivorship of the register itself.** The dataset records occurrences, not
  flights. Without exposure denominators (departures, flight hours) no *rate*
  can be computed, so every "X is riskier than Y" statement in this repository
  is conditional on a crash having occurred. This is the most important caveat
  in the project and is restated wherever a comparison is made.
* **Coverage bias.** Early-century and military records are sparser and skew
  toward severe events; small general-aviation accidents are under-recorded
  throughout.
* **The register stops in 2009.** Any live deployment would need the model
  re-fitted on data through the present; the monitoring plan in the dossier
  specifies the trigger.
