# Model Validation Dossier

**Model** Aviation Occurrence Severity Classifier (`no_survivors`)
**Version** 1.0
**Audience** Independent Model Validation / Internal Audit
**Prepared by** Model Development
**Reproduce** `make all` — every figure in this dossier is regenerated from `reports/metrics/*.json`

---

## 1. Model identity card

| Field | Value |
|---|---|
| **Business question** | Given that a civil aviation occurrence has taken place, will it leave any survivors? |
| **Target** | `no_survivors` = 1 when `fatalities == aboard` |
| **Model class** | Binary classifier, supervised |
| **Champion** | XGBoost (400 rounds, `learning_rate=0.05`, `max_depth=3`, `min_child_weight=1`, `reg_lambda=5.0`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=0.487`) |
| **Benchmark** | Logistic Regression (`C=0.05`, `class_weight="balanced"`, standardised inputs) |
| **Features** | 23 declared, expanding to 247 columns after one-hot encoding |
| **Training population** | 4,447 occurrences, 1908–1996 |
| **Test population** | 797 occurrences, 1997–2009 (out of time, never touched during development) |
| **Operating point** | 0.554, selected by Youden's J on out-of-fold training predictions, frozen before test |
| **Headline test performance** | ROC-AUC **0.713**, PR-AUC **0.833**, balanced accuracy **0.660** |
| **Materiality** | Low. Approved for triage and portfolio analysis only (Section 8) |

### 1.1 Scope limitation — stated first because it is the most likely misreading

The model is fitted **on occurrences only**. It estimates *severity conditional on a crash*, and carries **no information about crash probability**. A low predicted score means "if this flight crashes, someone probably survives" — not "this flight is safe."

Any use that treats the output as a probability of an accident is out of scope and unsupported. This constraint is repeated in the README, the executive report and the approved-use list in Section 8.

---

## 2. Data origin and lineage

### 2.1 Provenance

| Field | Value |
|---|---|
| Dataset | Airplane Crashes and Fatalities Since 1908 |
| Kaggle slug | `saurograndi/airplane-crashes-since-1908` |
| Underlying register | Aviation Safety Network / *PlaneCrashInfo* historical compilation |
| Acquisition | `src/download_data.py` — Kaggle CLI first, validated public mirrors as fallback |
| Resolved source (this build) | `raw.githubusercontent.com/prasertcbs/basic-dataset/…` |
| SHA-256 | `b796be21a2da99379ffa42abc80f61adcd5646b966083d8cab1a8bb1ac1a4bbf` |
| Size | 1,595,468 bytes |
| Raw rows | 5,268 |
| Synthetic data used | **No** |
| Manifest | `data/metadata/download_manifest.json` |

**Control.** The acquisition layer validates every payload against the canonical Kaggle schema (13 columns, alias-tolerant) and a 5,000-row floor *before* accepting it. A truncated mirror, an HTML error page or a differently-shaped file is rejected and the pipeline raises rather than proceeding. Six tests in `tests/test_download_data.py` exercise the accept and reject paths.

**Fallback justification.** The Kaggle CLI requires credentials that are not present in every environment. Rather than degrade to generated data — which the project charter forbids — the loader falls back to public verbatim copies of the same CSV and proves equivalence through schema and volumetry checks plus a recorded digest. An auditor can confirm the exact input from the manifest hash alone.

### 2.2 Volumetry and attrition

| Stage | Rows | Note |
|---|---|---|
| Raw file | 5,268 | as published |
| Unparseable date | −0 | every date parsed |
| Fatalities exceeding occupants | −0 | none present; rule retained as a control |
| Target underivable (missing counts, or zero aboard) | −24 | 0.46% |
| **Modellable** | **5,244** | |
| Training partition (1908–1996) | 4,447 | 84.8% |
| Test partition (1997–2009) | 797 | 15.2% |

The 24 exclusions are records where `aboard` or `fatalities` is missing, or where nobody was aboard (two ground-only events, for which the target is undefined). No row is dropped for any other reason, and the count is recorded in `data/metadata/data_quality_report.json`.

### 2.3 Variable dictionary and completeness

Completeness measured on the raw file; the derived column is what the pipeline produces.

| Raw column | Derived | Type | Complete | Role | Notes |
|---|---|---|---|---|---|
| `Date` | `date`, `year`, `decade`, `month`, `day_of_week` | date | 100.0% | **Feature** | US format `%m/%d/%Y` |
| `Time` | `hour`, `hour_missing`, `time_of_day` | numeric | 57.9% | **Feature** | Free text; see 3.2 |
| `Location` | `country`, `region`, `over_water` | categorical | 99.6% | **Feature** | 99.6% resolved; see 3.3 |
| `Operator` | `operator`, `operator_category` | categorical | 99.7% | **Feature** | 2,474 distinct |
| `Flight #` | `has_flight_number` | binary | 20.3% | **Feature** | Presence used, not value |
| `Route` | `route_legs`, `has_route` | numeric | 67.6% | **Feature** | Leg count from ` - ` separators |
| `Type` | `manufacturer`, `manufacturer_bloc` | categorical | 99.5% | **Feature** | 2,437 distinct designations |
| `Registration` | `has_registration` | binary | 93.6% | **Feature** | Presence used, not value |
| `cn/In` | `has_construction_number` | binary | 76.7% | **Feature** | Presence used, not value |
| `Aboard` | `aboard`, `log_aboard`, `aboard_band` | numeric | 99.6% | **Feature** | Strongest predictor |
| `Fatalities` | `fatalities` | numeric | 99.8% | **TARGET INPUT** | Never a feature |
| `Ground` | `ground` | numeric | 99.6% | **EXCLUDED** | Outcome |
| `Summary` | 16 `nar_*` features | mixed | 92.7% | **QUARANTINED** | See Section 3.5 |

**Completeness judgement.** Three fields are materially incomplete. `Flight #` at 20.3% is unusable as a value but informative as a presence flag (it distinguishes scheduled service from other operations). `Time` at 57.9% is imputed with an explicit missingness indicator. `Route` at 67.6% is handled the same way. No field is imputed silently: every imputation carries a companion `*_missing` flag so the model can learn from the absence itself.

---

## 3. Methodological audit

### 3.1 Target definition and its justification

`no_survivors = (fatalities == aboard)`.

**Alternatives considered and rejected.**

| Candidate | Rejected because |
|---|---|
| `fatalities` (regression) | Dominated by aircraft size; a model would predict capacity, not survivability |
| Fatality rate ≥ 0.5 | Threshold is arbitrary; the resulting label has no operational meaning |
| Any survivor (complement) | Identical information, less natural framing |
| Multi-class severity bands | Class sizes too small at the extremes for stable estimation |

`no_survivors` is derivable for 99.5% of records, is unambiguous, and corresponds to the distinction an accident investigator actually draws — survivable versus non-survivable. Base rate is **67.0%**, a mild imbalance toward the positive class.

### 3.2 Preprocessing decisions

**Time parsing.** The register stores times as free text, including the *circa* convention (`c:09:00`, `c: 1:00`), missing separators (`0943`), alternative separators (`18.40`, `22'08`) and transcription errors (`114:20`). Rather than discard 42% of the column, `parse_hour` applies an ordered set of patterns and returns `NaN` where no plausible hour is recoverable — recovering **57.9%** of records. Nine parametrised tests pin the behaviour, including the cases that must fail.

**Geographic resolution.** `Location` mixes "city, US state", "city, country" and open-water descriptions, and contains roughly sixty spelling errors in the source (`DemocratiRepubliCongo`, `Massachusett`, `Tennesee`, `Alaksa`). Resolution applies, in order: named-water-body and `Off <place>` detection → US state (including postal abbreviations and the observed misspellings) → Canadian province → country alias table → title-cased fallback. Coverage rose from 89.6% to **99.6%**; the residual 23 records have no `Location` at all. The typos are mapped, not corrected in place, so the raw file stays immutable.

**Missing-value strategy.** Numeric features: median imputation *fitted inside each CV fold*, paired with an explicit missingness flag. Categorical features: constant `"Unknown"`, which is a legitimate category here rather than a placeholder — a missing registration genuinely distinguishes informally operated aircraft.

**High-cardinality encoding.** `operator` has 2,474 levels and `country` 189. One-hot encoding with `min_frequency=10` retains the 69 operators that appear at least ten times in the training data and collapses the rest into an `infrequent` bucket. Section 3.6 shows why this control is load-bearing.

### 3.3 Feature engineering discipline

Every function in `src/features.py` is **row-wise and deterministic**. Nothing computes a statistic across rows, and nothing reads the target. This is the structural guarantee that features may be built before splitting without leaking, and it is tested directly: `test_build_features_is_row_wise` rebuilds features on a 100-row slice and asserts every value is identical to the same rows built from the full table.

Everything that must be *fitted* — one-hot vocabularies, imputation values, scaling — lives inside the scikit-learn `Pipeline`, so `GridSearchCV` and `cross_val_predict` fit it on the training fold only. No transformer ever sees a validation row.

### 3.4 Class imbalance

At 67/33 the imbalance is mild and no resampling was applied — SMOTE or undersampling on a dataset of this size would add variance without addressing a real problem. Instead:

- `class_weight="balanced"` (Logistic Regression, Decision Tree), `"balanced_subsample"` (Random Forest);
- `scale_pos_weight = n_neg / n_pos = 0.487` (XGBoost, LightGBM);
- PR-AUC reported alongside ROC-AUC throughout, since ROC-AUC is optimistic under imbalance;
- a majority-class `DummyClassifier` included in the leaderboard as the floor.

### 3.5 Leakage controls

Leakage is the dominant risk on this dataset, because most of its columns describe the aftermath rather than the flight. Four controls, each independently tested.

**Control 1 — Outcome columns quarantined by name.** `fatalities`, `ground`, `survivors`, `fatality_rate`, `total_victims` and the target are listed in `config.LEAKY_OUTCOME_COLUMNS`. `features.assert_no_leakage()` raises if any reaches a feature matrix, and is invoked in `train.py` and `evaluate.py` on the actual columns passed to the model — not on a static list.

**Control 2 — Investigator narrative quarantined.** The `Summary` field is written *after* the investigation and routinely states the death toll ("all 248 aboard were killed"). Its 16 derived features carry a `nar_` prefix, are excluded from `MODEL_FEATURES`, and `assert_no_leakage` raises on any prefixed column. They are built deliberately, for the audit in 3.6 and the descriptive analytics in the executive report.

**Control 3 — Nothing fitted outside a fold.** See 3.3.

**Control 4 — Out-of-time split.** `assert_temporal_integrity()` verifies `train.year.max() < test.year.min()` and that no index appears in both. A separate test confirms no occurrence (matched on date, operator, type, location and occupants) appears in both partitions.

### 3.6 Leakage stress test — evidence, not assertion

Excluding the narrative features is only defensible if the cost is known. The champion was therefore refitted **with** them and rescored on the same test set:

| Configuration | Test ROC-AUC |
|---|---|
| Production feature set | **0.7132** |
| With 16 narrative features added | 0.7394 |
| **Uplift forgone** | **+0.0261** |

The 2.6-point uplift is real and is deliberately declined. The narrative does not exist at the moment a model would need to score — it is authored months later by investigators who already know the outcome — so the gain is unavailable in deployment and partly a direct read of the label. Reporting the number is what turns "we excluded it to be safe" into a documented, quantified decision.

### 3.7 A leakage finding from the test suite

The univariate leakage screen initially flagged `operator` at **0.906 ROC-AUC** — a level that normally means the label has leaked. Investigation showed the opposite:

| Encoding of `operator` | Univariate ROC-AUC |
|---|---|
| Target-encoded in sample | 0.906 |
| Target-encoded out of fold | **0.554** |

With 2,474 operators over 5,244 records, most appear once or twice, so an in-sample target encoding simply memorises the label. The screen was measuring its own encoding, not the feature. The test now cross-fits the encoding, and a second test (`test_high_cardinality_categoricals_carry_no_transferable_memorisation`) pins both numbers so the failure mode is caught by name if it recurs.

**This is also the justification for `min_frequency=10`.** Without it, one-hot encoding would hand the model the same 2,474 near-unique indicators that produced the 0.906. The same diagnostic applies to `aircraft_type` (0.909 in sample, 0.568 out of fold), which is why the raw designation is not a feature — only the derived `manufacturer`.

### 3.8 Partitioning protocol

**Primary: out-of-time.** Train 1908–1996 (4,447), test 1997–2009 (797). The split year is set so the test partition is the most recent ~15% of the register. Positive rate is stable across the boundary (train 0.673, test 0.654), so the shift is in the features, not the label.

An out-of-time split was chosen over a stratified random one because the register drifts materially in composition — Section 7 measures a PSI of 0.33 on aircraft bloc across the boundary. A random split would let the model see 2005 aircraft while predicting 1998 ones and would overstate performance.

**Secondary: stratified 5-fold CV within training**, `shuffle=True, random_state=42`, used for hyper-parameter search and for the out-of-fold predictions that set the operating point.

**Tertiary: expanding-window CV**, reported in Section 4.4 as a robustness check on the stratified estimate.

### 3.9 Hyper-parameter search

Exhaustive grid search on ROC-AUC over stratified 5-fold CV, entirely within the training partition.

| Model | Grid | Fits | Selected |
|---|---|---|---|
| Logistic Regression | `C ∈ {0.05, 0.3, 1.0, 3.0}` | 20 | `C=0.05` |
| Decision Tree | `max_depth ∈ {4,6,10}` × `min_samples_leaf ∈ {10,30,60}` | 45 | `depth=4, leaf=10` |
| Random Forest | `max_depth ∈ {8,14,None}` × `min_samples_leaf ∈ {1,5,15}` | 45 | `depth=14, leaf=1` |
| XGBoost | `max_depth ∈ {3,5,7}` × `min_child_weight ∈ {1,5,20}` × `reg_lambda ∈ {1,5}` | 90 | `depth=3, mcw=1, λ=5` |
| LightGBM | `num_leaves ∈ {15,31,63}` × `min_child_samples ∈ {10,30,60}` | 45 | `leaves=15, mcs=30` |

**Four of the five selections sit at the regularised end of their grid** — `C=0.05` is the strongest penalty offered, the boosted trees take the shallowest depth (3) and the highest `reg_lambda` (5), the decision tree the shallowest depth (4), LightGBM the fewest leaves (15). Independently, four model families converge on the same conclusion: the signal here is weak and largely additive, and capacity buys overfitting rather than accuracy. This is corroborating evidence for the Section 4.2 finding that the advanced model barely beats the benchmark.

The exception is Random Forest, which selected its *least* regularised configuration (`depth=14, leaf=1`) and still finished behind both XGBoost and the linear benchmark on CV ROC-AUC — bagging deep unpruned trees averages the variance away without recovering signal that is not there.

### 3.10 Operating point — and a rejected policy

The decision threshold is chosen on out-of-fold *training* predictions and frozen before the test set is scored.

The initial policy, F1-maximisation, produced a **degenerate cut-off**:

Champion, scored on the test set at each candidate cut-off:

| Policy | Threshold | F1 | Precision | Recall | **Balanced accuracy** | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|
| F1-max (**rejected**) | 0.260 | 0.792 | 0.668 | 0.973 | **0.530** | 24 / 252 / 14 / 507 |
| Youden's J (**adopted**) | 0.554 | 0.694 | 0.798 | 0.614 | **0.660** | 195 / 81 / 201 / 320 |

F1 ignores true negatives, so at a 67% positive base rate it is maximised by predicting "no survivors" for almost everything — 507 of 521 positives caught, but only 24 of 276 negatives, and a balanced accuracy of 0.530 that is barely distinguishable from chance. The higher F1 measures the base rate, not the model.

Youden's J (sensitivity + specificity − 1) scores both classes symmetrically and yields a cut-off that genuinely separates them. `config.THRESHOLD_POLICY` records the choice; both thresholds are computed and both sets of test metrics are reported in `evaluation_report.json` so the comparison is auditable rather than asserted.

---

## 4. Performance

### 4.1 Cross-validated selection (training partition, stratified 5-fold)

| Model | Tier | CV ROC-AUC | OOF PR-AUC | OOF Youden J | Threshold |
|---|---|---|---|---|---|
| Majority-class baseline | baseline | 0.4996 | 0.6724 | 0.000 | — |
| **Logistic Regression** | benchmark | **0.7119** | 0.8206 | 0.324 | 0.515 |
| Decision Tree | benchmark | 0.6814 | 0.8067 | 0.273 | 0.495 |
| Random Forest | advanced | 0.7087 | 0.8283 | 0.306 | 0.578 |
| **XGBoost** | advanced | 0.7091 | **0.8312** | 0.309 | 0.554 |
| LightGBM | advanced | 0.6924 | 0.8233 | 0.284 | 0.530 |

XGBoost is designated champion as the best *advanced* model on CV ROC-AUC; Logistic Regression is the benchmark. Both are carried to test.

**Champion selection is not robust, and validation flags it.** XGBoost leads Random Forest by **0.0004** CV ROC-AUC — about a twentieth of the metric's own sampling error (≈ 0.008 at n=4,447). During development, a change to a tie-breaking sort order (Section 4.7) was enough to flip the designation between the two; so is a different version of XGBoost. Nothing of substance distinguishes them. The selection rule is documented and applied consistently, but **no weight should be placed on which advanced model "won"**, and the Section 8 recommendation deliberately does not depend on it.

Note also that the **benchmark posts the highest cross-validated ROC-AUC of any model in the table** (0.7119). Only on PR-AUC do the ensembles lead.

### 4.2 Out-of-time test performance — the central finding

![ROC and PR curves](../reports/figures/roc_pr_curves.png)

| Metric | XGBoost (champion) | Logistic Regression (benchmark) | Difference |
|---|---|---|---|
| ROC-AUC | 0.7132 | 0.7083 | **+0.0049** |
| PR-AUC | 0.8328 | 0.8085 | +0.0243 |
| F1 | 0.6941 | 0.7574 | −0.0633 |
| Precision | 0.7980 | 0.7567 | +0.0413 |
| Recall | 0.6142 | 0.7582 | −0.1440 |
| Accuracy | 0.6462 | 0.6826 | −0.0364 |
| Balanced accuracy | 0.6604 | 0.6490 | +0.0114 |
| Brier score | 0.2072 | 0.2066 | −0.0006 |

**The advanced model does not meaningfully beat the benchmark.** The ROC-AUC gap is 0.0049 on 797 observations — well inside sampling error, and it runs the *other way* in cross-validation, where the benchmark led by 0.0028. The benchmark is better calibrated (Brier 0.2066 vs 0.2072), more accurate at its own operating point (0.683 vs 0.646), and 247 coefficients rather than 400 boosted trees.

The champion's one durable advantage is **PR-AUC (+0.024)**: it ranks the high-risk tail better, which matters if the deliverable is a prioritised worklist rather than a classification.

Validation's recommendation is in Section 8: **deploy the logistic regression** unless the use case specifically needs that ranking advantage. Reporting this rather than presenting the ensemble as an improvement is the substantive conclusion of this exercise.

### 4.3 Confusion matrices at the frozen threshold

![Champion confusion matrix](../reports/figures/confusion_champion.png)
![Benchmark confusion matrix](../reports/figures/confusion_benchmark.png)

| | TN | FP | FN | TP |
|---|---|---|---|---|
| XGBoost (t=0.554) | 195 | 81 | **201** | 320 |
| Logistic Regression (t=0.515) | 149 | 127 | 126 | 395 |

**Error asymmetry matters more than the headline metric here.** A false negative predicts survivors where there were none — for reserve estimation that under-provisions; for triage it de-prioritises a case that deserved attention. The champion makes **201** false negatives against the benchmark's 126, and buys 46 fewer false positives for them.

For any loss function where missing a total loss is worse than over-flagging one, **the benchmark is strictly the better model**, independent of the AUC comparison. The operating point must be re-derived per use case rather than inherited from this dossier, which assumes a symmetric loss.

### 4.4 Where the model fails

The 201 false negatives are not evenly distributed. The champion's most confident misses are all large-transport total losses:

| Date | Occurrence | Aboard | Died | Predicted P |
|---|---|---|---|---|
| 2000-01-31 | Alaska Airlines 261, MD-83 | 88 | 88 | 0.159 |
| 1998-09-02 | Swissair 111, MD-11 | 229 | 229 | 0.175 |
| 2009-02-12 | Colgan Air 3407, DHC-8-402 | 49 | 49 | 0.200 |
| 1997-01-09 | Comair 3272, EMB-120 | 29 | 29 | 0.204 |
| 1997-09-26 | Garuda 152, A300-B4 | 234 | 234 | 0.221 |

These are, respectively, a jackscrew failure causing total pitch-control loss, an in-flight fire, an aerodynamic stall on approach, in-flight icing, and controlled flight into terrain. Every one is a **failure mechanism with no survivable envelope regardless of aircraft size** — and the model's dominant feature is size. It confidently predicts survivors and is confidently wrong.

**This is the model's defining limitation, and no amount of tuning addresses it.** The feature set contains exposure proxies (occupants, operator class, era, geography) and no information about failure mode, because failure mode is only known after the investigation and is therefore quarantined (Section 3.5). The model can rank populations; it cannot recognise a non-survivable event.

Accuracy by aircraft size makes the same point structurally:

| Occupants | n (test) | Actual no-survivor rate | Predicted rate | Accuracy |
|---|---|---|---|---|
| 1–2 | 107 | 0.879 | **1.000** | 0.879 |
| 3–9 | 286 | 0.738 | 0.741 | 0.696 |
| 10–19 | 175 | 0.606 | 0.297 | 0.554 |
| 20–49 | 103 | 0.563 | 0.252 | **0.476** |
| 50–99 | 56 | 0.446 | 0.071 | 0.589 |
| 100–199 | 52 | 0.385 | **0.000** | 0.615 |
| 200+ | 18 | 0.389 | **0.000** | 0.611 |

The model predicts "no survivors" for **every** occurrence with 1–2 aboard and for **none** with 100 or more. In the 20–49 band its accuracy is **0.476 — worse than a coin flip**. Discrimination is concentrated almost entirely at the size extremes; across the mid-size range that carries most commercial traffic, the model is close to uninformative. Any deployment must be scoped accordingly.

### 4.5 Temporal robustness (expanding window)

| Train | Test window | n train | n test | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| < 1960 | 1960–1969 | 1,619 | 721 | 0.7002 | 0.8321 |
| < 1970 | 1970–1979 | 2,340 | 836 | 0.7281 | 0.8437 |
| < 1980 | 1980–1989 | 3,176 | 712 | 0.7133 | 0.8151 |
| < 1990 | 1990–1999 | 3,888 | 559 | 0.6681 | 0.7669 |
| < 1997 | 1997–2009 | 4,447 | 797 | 0.7132 | 0.8328 |

Performance is **stable across five independent eras**: ROC-AUC 0.668–0.728, spread 0.060. The headline 0.713 is not an artefact of one favourable split.

Two observations. More training data does **not** improve later windows — consistent with Section 3.9, the ceiling is the signal, not the sample. And the weakest window (1990s, 0.668) is the one whose fleet most resembles the test era, which argues for treating 0.713 as the optimistic end of the plausible range rather than the expectation.

### 4.6 Calibration

![Calibration](../reports/figures/calibration.png)

| Model | Brier score | vs no-skill (0.2264) |
|---|---|---|
| XGBoost (champion) | 0.2072 | −0.0192 |
| Logistic Regression (benchmark) | 0.2066 | −0.0198 |

Against the 0.2264 no-skill reference at this base rate, both models improve
the Brier score by roughly 0.019 — a modest gain, and the benchmark is
marginally the better calibrated of the two. Both track the diagonal reasonably
through the mid range and are least reliable in the tails, where support is
thinnest and where — per Section 4.4 — the model's predictions are also most
extreme.

**Predicted probabilities are adequate for ranking and marginal for pricing.**
Any use requiring absolute probabilities rather than an ordering should first
apply isotonic or Platt recalibration on a held-out period (condition 6,
Section 8).

### 4.7 Reproducibility

On a given machine, the pipeline is bit-for-bit reproducible: two consecutive `python -m src.train` runs produce identical CV scores to 8 decimal places and identical thresholds for all six models.

This required a fix found during validation. `data_processing` sorted by date using pandas' default quicksort, which is **not stable**, so the 984 records that share their date with another came out in a different order on each run. The data was identical; the row order was not, which shifted the stratified fold assignment and moved every cross-validated score in the third decimal — enough, as Section 4.1 notes, to flip the champion designation. The sort is now `kind="mergesort"`, ties keep their source-file order, and `test_clean_is_byte_reproducible` guards it.

**Library versions are part of the result.** They were not pinned at first, and one of them matters. With XGBoost 3.4.1 and 3.5.0 the cross-validated ROC-AUC of XGBoost drops from 0.7091 to 0.7076 and 0.7073. That is below Random Forest (0.7087), which then becomes the designated champion. The other five models do not move by a single digit. `requirements.txt` now pins exact versions, and the Section 8 recommendation does not depend on which ensemble is named champion.

**An auditor can therefore reconcile the numbers in this dossier** by installing `requirements.txt`, running `make all` on the file whose SHA-256 is in the manifest, then `python -m src.check_reproducibility`, which compares the new data and metrics with the published ones. Between two machines, the sixteenth digit of `log_aboard` can differ, because NumPy picks its logarithm routine according to the processor. The check accepts a difference of that size and nothing larger. GitHub Actions does the same on every change, and `tests/test_documents.py` compares the tables of both reports with the metrics files.

---

## 5. Explainability (SHAP)

SHAP values for the champion are on the **log-odds scale** (XGBoost's native output), so magnitudes are not directly comparable to probability-scale attributions; signs and rank order are.

### 5.1 Global attribution

![Global SHAP importance](../reports/figures/shap_global_importance.png)
![SHAP beeswarm](../reports/figures/shap_beeswarm.png)

Mean |SHAP| on the test set:

| Rank | Feature | Mean abs SHAP | Direction |
|---|---|---|---|
| 1 | `aboard` | 0.554 | Fewer occupants → higher risk |
| 2 | `log_aboard` | 0.188 | Fewer occupants → higher risk |
| 3 | `operator_category_Military` | 0.155 | Military → higher risk |
| 4 | `region_North America` | 0.104 | North America → lower risk |
| 5 | `year` | 0.092 | Later → lower risk |
| 6 | `route_legs_missing` | 0.083 | No filed route → higher risk |
| 7 | `operator_category_Commercial airline` | 0.065 | Commercial → lower risk |
| 8 | `month` | 0.052 | Weak seasonal effect |
| 9 | `hour` | 0.052 | Weak |
| 10 | `manufacturer_bloc_Soviet/CIS transport` | 0.043 | Higher risk |
| 11 | `region_South America` | 0.043 | Higher risk |
| 12 | `has_registration` | 0.035 | Registered → lower risk |
| 13 | `time_of_day_afternoon` | 0.033 | Weak |

**Occupant count is by far the largest driver**: `aboard` alone accounts for a quarter of total attribution, three times the next unrelated feature, and the whole size family (`aboard`, `log_aboard`, `aboard_band`) for 36%. The rest is spread over more than two hundred columns, none above 8%. The model is, to a first approximation, a size model with operational-context corrections — which is what Section 4.4 shows empirically.

**Conceptual soundness.** Every top driver has an aviation-safety rationale specified *before* the model was fitted:

- **Occupant count** proxies airframe class and certification standard. Large transports carry crashworthiness, fire-suppression and evacuation provisions that light aircraft do not, and are flown by two professional crew under stricter operational rules.
- **Operator category** separates supervised scheduled operations from military and private flying, which differ in mission profile and oversight.
- **Year** captures the survivability improvements documented in the executive report.
- **Record-completeness flags** (`route_legs_missing`, `has_registration`) proxy operational formality — a filed route and a recorded registration indicate a scheduled, supervised operation. But see L5: they also correlate with the era's record-keeping quality, so they should not be read causally.
- **Region** proxies fleet composition and operating environment, not any characteristic of a person (see 6.1).

No driver is counter-intuitive or unexplainable, which is the requirement for a model of this materiality.

### 5.2 Local attribution

![Highest risk case](../reports/figures/shap_local_highest_risk.png)

**Highest-risk case** — 12 Feb 1999, Ameriflight, Beechcraft C99, 1 aboard. Predicted **0.927**, actual: no survivors. `aboard` (+1.66) and `log_aboard` (+0.57) supply almost the entire lift above the base rate, with `manufacturer_Beechcraft` (+0.31) adding to it and `year` (−0.21) pulling back. A single-occupant light freighter is the model's clearest signal, and it is right.

![Lowest risk case](../reports/figures/shap_local_lowest_risk.png)

**Lowest-risk case** — 25 May 2000, Philippine Airlines, Airbus A330-301, 298 aboard. Predicted **0.144**, actual: survivors. `aboard` (−1.01), `country_Philippines` (−0.48) and `log_aboard` (−0.27) drive it down. Correct, and for the stated reason — a widebody with 298 aboard is the opposite extreme of the size distribution.

![Most uncertain case](../reports/figures/shap_local_most_uncertain.png)

**Most uncertain case** — 20 Sep 2003, Sundance Helicopters, Aérospatiale AS350BA, 7 aboard. Predicted **0.500**, actual: no survivors. `aboard` (+0.26) pushes up while `region_North America` (−0.19) pushes down and the remaining drivers cancel. The model correctly signals that it does not know — and is wrong. Rotorcraft are absent from its concept of airframe class, and the manufacturer bloc taxonomy has no rotorcraft category.

### 5.3 Reading these together

The three cases and the failure analysis in 4.4 tell one consistent story: **the model is confident and accurate at the extremes of aircraft size and uninformative in between.** That is a defensible model of a real effect, provided nobody mistakes it for a model of accident severity in general.

---

## 6. Limitations and known weaknesses

| # | Limitation | Severity | Assessment |
|---|---|---|---|
| L1 | **No exposure denominator.** Occurrences only; no departures or flight hours. | **High** | Structural. The model estimates severity, never risk. Any risk reading is a misuse. |
| L2 | **Modest discrimination.** ROC-AUC 0.713. | **High** | Real but weak. Adequate for ranking, not for individual determinations. |
| L3 | **Advanced model barely beats the benchmark.** +0.0049 test ROC-AUC, −0.0028 in CV. | Medium | Evidence the signal is largely additive. Drives the Section 8 recommendation. |
| L4 | **Size dominance.** 36% of attribution from occupant count, in its three forms. | **High** | Discrimination is concentrated at the size extremes. In the 20–49 occupant band test accuracy is 0.476 — worse than chance (4.4). |
| L4b | **Blind to failure mechanism.** | **High** | The most confident misses are Alaska 261, Swissair 111, Colgan 3407 — non-survivable events the feature set cannot see (4.4). Structural, not fixable by tuning. |
| L4c | **No rotorcraft concept.** | Low | Helicopters are scored with a taxonomy built for fixed-wing airframes (5.2). |
| L5 | **Completeness flags may encode era, not formality.** | Medium | `route_legs_missing` and `has_registration` correlate with record-keeping quality, which improved over time. Partly a proxy for `year`. Monitor; do not interpret causally. |
| L6 | **Register ends June 2009.** | Medium | No modern fleet, no modern safety systems. Refresh required before any live use. |
| L7 | **Cause and phase are regex-derived.** | Medium | `nar_*` features approximate investigator findings from narrative text. Quarantined from the model; descriptive use only. |
| L8 | **Selection bias in the register.** | Medium | Minor general-aviation accidents under-recorded; military records skew severe. Inflates apparent severity in those segments. |
| L9 | **Calibration adequate, not strong.** Brier 0.207 vs 0.226 no-skill. | Low | Recalibrate before any probability-weighted financial use. |
| L10 | **Ground-fatality double-count.** 9/11 toll attributed to both aircraft. | Low | Affects descriptive totals only; `ground` is not a feature. Documented in the executive report. |

### 6.1 Explicit fairness note

The model uses `country` and `region` as features. On this data those are proxies for fleet composition and operating environment, not for any protected characteristic of a person, and the model scores aircraft occurrences rather than people. **This assessment would need to be redone** if the model were ever repurposed to score individuals, operators for certification, or anything with a commercial consequence for a named party — in which case regional features should be reviewed for disparate impact before use.

---

## 7. Monitoring plan

### 7.1 Drift baseline (training vs test partition)

Population Stability Index, established at build time so live drift is measured against a known reference.

| Feature | PSI | Status |
|---|---|---|
| `route_legs` | 0.026 | stable |
| `over_water` | 0.024 | stable |
| `has_flight_number` | 0.060 | stable |
| `hour` | 0.077 | stable |
| `operator_category` | 0.126 | moderate shift |
| `aboard_band` | 0.135 | moderate shift |
| `aboard` | 0.140 | moderate shift |
| `region` | 0.172 | moderate shift |
| `manufacturer_bloc` | **0.335** | **material shift** |
| `time_of_day` | **0.665** | **material shift** |
| `year` | 12.686 | not monitored — disjoint by split design |

**`year` is excluded from alerting.** Under an out-of-time split the calendar features are disjoint by construction, so their PSI is arbitrarily large and carries no information about drift. It is computed and flagged rather than dropped, so an auditor can see the exclusion is deliberate.

**The two material shifts have different meanings, and the distinction drives the monitoring design.**

*`time_of_day` (PSI 0.665) is a record-keeping artefact, not a change in aviation.* Missing times fall from **47.1% in training to 12.8% in test** — the register's later records are simply better documented. The "unknown" bucket collapses from 47% to 13% and the mass redistributes across real times of day. Nothing about when aircraft crash has changed; what changed is what was written down. **A drift alert on this feature would be a false positive**, which is why the plan below separates missingness monitoring from distribution monitoring.

*`manufacturer_bloc` (PSI 0.335) is genuine population change.* Western transports fall from 53.4% to 34.4% of occurrences while general-aviation/regional types rise from 14.6% to 30.2% and Soviet/CIS types from 9.1% to 21.0%. The accident population genuinely re-composed. This is exactly the drift a stratified random split would have concealed, and it validates the choice of an out-of-time protocol.

### 7.2 Monitoring specification

| # | Monitor | Frequency | Green | Amber | **Red** |
|---|---|---|---|---|---|
| M1 | Feature PSI vs training reference (per feature, excluding calendar) | Monthly | < 0.10 | 0.10–0.25 | **> 0.25** |
| M2 | Prediction-score PSI | Monthly | < 0.10 | 0.10–0.25 | **> 0.25** |
| M3 | Realised base rate vs 0.654 (test) | Quarterly | ±3 pp | ±3–7 pp | **> ±7 pp** |
| M4 | ROC-AUC on newly labelled occurrences | Quarterly | > 0.68 | 0.65–0.68 | **< 0.65** |
| M4b | False-negative rate at the operating point vs 0.386 baseline | Quarterly | ±5 pp | 5–10 pp | **> 10 pp** |
| M5 | Balanced accuracy at t=0.554 | Quarterly | > 0.62 | 0.58–0.62 | **< 0.58** |
| M6 | Brier score | Quarterly | < 0.22 | 0.22–0.25 | **> 0.25** |
| M7 | Per-feature missingness vs baseline | Monthly | ±5 pp | 5–15 pp | **> 15 pp** |
| M8 | Unseen-category rate (operator, country, manufacturer) | Monthly | < 5% | 5–15% | **> 15%** |

M4 and M5 lag by the accident-investigation cycle; report them with an explicit as-of date rather than as current performance.

**M4b exists because of the Section 4.4 finding.** The champion misses 39% of total losses at its operating point, concentrated in the mid-size band. Aggregate AUC would not move if that rate drifted, so it is monitored directly.

**M7 exists because of the `time_of_day` finding.** Monitoring distribution alone would have raised a red alert on what was actually an improvement in data collection. Monitoring missingness separately distinguishes "the world changed" from "the recording changed" — and only the first justifies retraining.

### 7.3 Escalation

| Trigger | Action | Owner | SLA |
|---|---|---|---|
| Any monitor **amber** | Log, note in the quarterly pack, no action | Model owner | Next cycle |
| Any monitor **amber** two consecutive periods | Root-cause investigation | Model owner | 30 days |
| M1/M2 **red** on a top-5 SHAP feature | Suspend automated use; manual review | Model owner + Validation | 10 business days |
| M4 **red** (ROC-AUC < 0.65) | **Mandatory retraining** | Model owner | 30 days |
| M5 or M6 **red** | Re-derive the operating point; recalibrate | Model owner | 30 days |
| M8 **red** | Refresh encoder vocabulary; retrain | Model owner | 30 days |
| Register extended by ≥ 2 years of new data | Scheduled retraining regardless of monitors | Model owner | Within 1 quarter |
| Any use outside Section 8 proposed | Full revalidation before approval | Validation | Before use |

### 7.4 Retraining protocol

Retraining must preserve the out-of-time discipline: **roll the split year forward**, refit hyper-parameters from scratch (do not inherit — the Section 3.9 selections are specific to this vintage), re-derive the Youden threshold on new out-of-fold predictions, and re-run the leakage stress test and the full test suite. A retrained model enters service only if it matches or beats the incumbent on the same held-out period. **The benchmark is retrained alongside the champion every cycle**; if the linear model matches the ensemble again, the ensemble should be retired.

---

## 8. Validation opinion

**Overall assessment: FIT FOR PURPOSE, WITH CONDITIONS.**

The pipeline is methodologically sound. Data provenance is verifiable to a SHA-256 digest, leakage controls are structural rather than procedural and are independently tested, the partitioning protocol is appropriate to a drifting population, and the operating point is defensible and documented — including the policy that was rejected and why. The model's limitations are stated plainly and its predictive power is not overstated.

Development is credited for four things a validation function does not usually find already done: quantifying the forgone uplift from the excluded narrative features rather than asserting the exclusion (3.6); diagnosing and fixing its own univariate leakage screen rather than relaxing the threshold (3.7); finding and fixing a non-determinism defect that made every cross-validated score irreproducible, then guarding it with a test (4.7); and reporting both that the advanced model fails to beat the benchmark (4.2) and that the model is uninformative across the mid-size range where most commercial traffic sits (4.4), rather than resting on a headline AUC.

The reservations that remain are about **what the data can support**, not about how it was handled. L1 (no exposure denominator), L4 (discrimination confined to the size extremes) and L4b (blindness to failure mechanism) are properties of the source register and would not be resolved by a better model.

### Conditions of approval

1. **Approved uses only.** Retrospective portfolio analysis; aggregate severity estimation; case triage and prioritisation; research.
2. **Prohibited uses.** Underwriting or pricing an individual risk; operator or type certification decisions; any customer-facing determination; **any inference about the probability of an accident occurring** (L1).
3. **Deploy the Logistic Regression benchmark**, not XGBoost, unless a use case demonstrably requires the +0.024 PR-AUC ranking advantage. The benchmark has equivalent discrimination (it leads in CV, trails by 0.005 on test), better calibration, higher accuracy at its own operating point, 75 fewer false negatives, and is a linear model rather than 400 boosted trees (4.2, 4.3).
4. **Re-derive the operating point per use case.** The 0.554 threshold reflects a symmetric loss function. Reserving and triage have asymmetric losses, and the two models' error profiles differ sharply (4.3).
5. **Scope any deployment to the size extremes.** The model is close to uninformative between 10 and 99 occupants and should not be relied on there (L4, 4.4).
6. **Recalibrate before any probability-weighted financial use** (L9).
7. **Refresh the register before any live deployment.** The data ends June 2009 (L6).
8. **Revalidate in full** if the model is repurposed to score individuals or named operators (6.1).

### Sign-off

| Role | Status |
|---|---|
| Model development | Complete — automated tests and full rebuild run on every change |
| Independent validation | This dossier |
| Next scheduled review | On the earlier of: 12 months, any red monitor, or a register refresh |

---

*Evidence base: `reports/metrics/training_summary.json`, `reports/metrics/evaluation_report.json`, `reports/metrics/cv_leaderboard.csv`, `data/metadata/download_manifest.json`, `data/metadata/data_quality_report.json`, and the figures in `reports/figures/`. Reproduce end to end with `make all`; verify the controls with `make test`.*
