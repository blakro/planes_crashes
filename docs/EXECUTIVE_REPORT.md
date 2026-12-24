# Historical Aviation Risk — Executive Report

**Prepared for** the Executive Committee
**Subject** A century of civil aviation occurrences: what the historical record shows about survivability, and what it does not
**Data** Airplane Crashes and Fatalities Since 1908 (Kaggle: `saurograndi/airplane-crashes-since-1908`) — 5,244 modellable occurrences, 17 Sep 1908 to 8 Jun 2009
**Status** Real historical data throughout. No figure in this report is simulated, estimated or generated.

---

## 1. Executive summary

The register covers **5,244 occurrences**, **144,551 people aboard**, **105,358 on-board deaths** and **8,361 deaths on the ground**. Read together, three things stand out.

**Aviation accidents have become markedly more survivable.** When an aircraft crashed in the 1930s, roughly **one occupant in five** walked away. By the 1990s that was **one in three** — a **67% improvement in the survival rate** across sixty years, achieved while the average aircraft involved grew from 7 to 33 occupants. That is the clearest single signal in a century of data.

**But the improvement has stalled.** Occupant survival peaked at **34.5% in the 1990s** and slipped to **31.0%** in the 2000s. The share of crashes killing everyone aboard has sat in a narrow **63.9–69.1%** band since the 1940s and has not improved at all. Whatever drove the mid-century gains — crashworthiness, evacuation standards, fire suppression — is no longer producing them.

**Survivability is dominated by aircraft size, not by manufacturer.** Occurrences involving 1–2 people aboard kill everyone **90.2%** of the time; occurrences involving 200 or more do so **37.7%** of the time. This single factor overwhelms every other pattern in the data and, as Section 5 explains, it is the reason most manufacturer league tables built from this register are misleading.

A predictive model built on these records reaches **0.713 ROC-AUC** on unseen years. That is genuine but modest skill, and it is concentrated where the data is most lopsided: the model is accurate at the extremes of aircraft size and close to uninformative between 10 and 99 occupants — the range that carries most commercial traffic. It can rank a portfolio; it cannot support a decision about any individual flight. The accompanying validation dossier states the conditions under which it may and may not be used.

---

## 2. What this data can and cannot tell you

This is the most important section of the report, because every number below is conditional on it.

**The register records crashes, not flights.** There is no denominator — no departures, no flight hours, no fleet-years. Consequently:

| This report **can** say | This report **cannot** say |
|---|---|
| "Given that a crash occurred, X% of occupants died" | "Aircraft type X crashes more often than Y" |
| "Cruise-phase accidents are the least survivable" | "Cruise is the most dangerous phase of flight" |
| "Military occurrences have a 91% fatality rate" | "Military aviation is more dangerous than civil" |

Cruise accidents are rare and catastrophic when they happen; landing accidents are frequent and usually survivable. A report that confuses *conditional severity* with *risk* would recommend exactly the wrong things. **Every finding below is a statement about severity given a crash.**

Two further caveats:

- **Coverage is uneven.** Early-century and military records are sparse and skewed toward severe events. Minor general-aviation accidents are under-recorded throughout, which inflates apparent severity in the small-aircraft segment.
- **The record ends in June 2009.** Nothing here reflects what has changed in aviation safety since.

---

## 3. Key performance indicators

| Indicator | Value |
|---|---|
| Occurrences in scope | 5,244 |
| Period covered | Sep 1908 – Jun 2009 |
| Total people aboard | 144,551 |
| On-board fatalities | 105,358 |
| Ground fatalities | 8,361 |
| **Overall occupant survival rate (given a crash)** | **27.1%** |
| **Occurrences with no survivors** | **67.0%** |
| Countries / territories identified | 99.6% of occurrences resolved |
| Distinct operators | 2,474 |
| Distinct aircraft types | 2,437 |

> **Note on ground fatalities.** The 2000s figure (6,040) is dominated by 11 September 2001. The register attributes the full 2,750-death World Trade Center ground toll to *each* of the two aircraft, so roughly 2,750 of the century total of 8,361 — one third — are counted twice. This is a defect in the source register, documented rather than silently corrected.

---

## 4. Insight 1 — A century of improving, then stalling, survivability

![Historical trends](../reports/figures/historical_trends.png)

| Decade | Occurrences | Aboard | On-board deaths | **Survival rate** | No-survivor share | Mean aboard |
|---|---|---|---|---|---|---|
| 1920s | 178 | 761 | 633 | 16.8% | 79.2% | 4.3 |
| 1930s | 318 | 2,326 | 1,845 | 20.7% | 72.0% | 7.3 |
| 1940s | 501 | 9,634 | 7,920 | 17.8% | 66.9% | 19.2 |
| 1950s | 595 | 14,070 | 11,058 | 21.4% | 63.9% | 23.6 |
| 1960s | 721 | 21,045 | 16,619 | 21.0% | 69.1% | 29.2 |
| 1970s | 836 | 28,158 | 21,125 | 25.0% | 66.1% | 33.7 |
| 1980s | 712 | 26,361 | 17,841 | **32.3%** | 66.6% | 37.0 |
| 1990s | 774 | 25,769 | 16,882 | **34.5%** | 64.6% | 33.3 |
| 2000s | 582 | 16,006 | 11,042 | 31.0% | 65.1% | 27.5 |

Two patterns matter to the committee.

**The 1970s–80s step change was real.** Survival moved from 21% to 32% in twenty years. This coincides with the industry-wide introduction of fire-blocking cabin materials, floor-path lighting, evacuation-time certification and improved seat-restraint standards. The data cannot prove causation, but the timing is consistent and the magnitude is large.

**The no-survivor share never moved.** Across seventy years it stays between 63.9% and 69.1%, with no trend. Survivability improvements have made *survivable* accidents more survivable; they have not converted non-survivable accidents into survivable ones. Those are different engineering problems, and only the first has been solved.

---

## 5. Insight 2 — Size dominates everything else

| People aboard | Occurrences | **No-survivor rate** |
|---|---|---|
| 1–2 | 541 | **90.2%** |
| 3–9 | 1,570 | 75.7% |
| 10–19 | 1,140 | 65.8% |
| 20–49 | 1,228 | 59.3% |
| 50–99 | 458 | 49.8% |
| 100–199 | 246 | 43.1% |
| 200+ | 61 | **37.7%** |

The relationship is monotonic and steep: a crash involving 200+ people is **less than half** as likely to kill everyone aboard as one involving 1–2 people. The model's SHAP analysis (validation dossier, Section 5) confirms this is by far its strongest predictor.

Larger aircraft are built to more demanding certification standards, are flown by two professional crew under stricter operational rules, and carry crashworthiness features that small aircraft do not. The effect is real — but it is also **why manufacturer comparisons from this register mislead**.

| Manufacturer | Occurrences | Mean aboard | Fatality rate | No-survivor rate |
|---|---|---|---|---|
| McDonnell Douglas | 124 | 105 | **52.8%** | 47.6% |
| Convair | 86 | 30 | 61.3% | 44.2% |
| Boeing | 372 | 78 | 64.4% | 57.8% |
| Fokker | 132 | 30 | 68.0% | 53.0% |
| Douglas | 974 | 21 | 81.4% | 65.3% |
| Antonov | 247 | 29 | 86.0% | 69.2% |
| Cessna | 289 | 5 | 86.4% | 79.9% |
| Beechcraft | 163 | 7 | **91.7%** | 82.2% |
| Bell | 62 | 8 | 92.3% | 80.6% |

Read naively, this says Beechcraft aircraft are twice as lethal as McDonnell Douglas aircraft. Read correctly, it says **Beechcraft builds small aircraft and McDonnell Douglas built large ones** — mean occupants of 7 versus 105. The manufacturer column is largely a proxy for the size column. **Do not use this table for procurement or supplier assessment.**

---

## 6. Insight 3 — Phase of flight separates frequency from severity

![Phase of flight](../reports/figures/phase_of_flight.png)

Phase is inferred from the investigator narrative and is available for 2,752 occurrences (52%).

| Phase | Occurrences | **Fatality rate** | No-survivor rate |
|---|---|---|---|
| Cruise | 363 | **86.4%** | 85.4% |
| Climb | 62 | 83.9% | 61.3% |
| Approach | 771 | 83.0% | 66.5% |
| Take-off | 858 | 76.9% | 64.2% |
| **Landing** | **669** | **49.0%** | **34.8%** |
| Ground / taxi | 29 | 30.1% | 58.6% |

The pattern is the reverse of the popular intuition. **Take-off and approach produce the most accidents; cruise produces the least survivable ones.** A cruise-phase event means a structural failure, an in-flight fire, a bomb or a mid-air collision at altitude — outcomes with no survivable envelope. A landing accident happens at low speed near emergency services, and half the occupants live.

This is the clearest case in the report of severity and frequency pointing in opposite directions, and it should shape where mitigation spend goes: **take-off and approach for accident prevention; cruise-phase integrity for consequence reduction.**

---

## 7. Insight 4 — Cause and operating context

Causes are extracted from investigator narratives (4,861 occurrences carry one, 92.7%).

| Cause cue | Occurrences | Share of documented | **Fatality rate** | No-survivor rate |
|---|---|---|---|---|
| Controlled flight into terrain | 294 | 6.0% | **95.7%** | 84.4% |
| Hostile action (shoot-down, bomb, hijack) | 185 | 3.8% | 89.0% | 80.0% |
| Mid-air collision | 106 | 2.2% | 88.2% | 76.4% |
| Weather | 1,241 | 25.5% | 75.4% | 65.7% |
| Human error (explicitly cited) | 500 | 10.3% | 73.7% | 60.4% |
| Mechanical failure | 574 | 11.8% | 71.6% | 58.5% |
| Fire / explosion | 574 | 11.8% | 68.7% | 58.0% |
| Fuel exhaustion / starvation | 104 | 2.1% | **56.5%** | 44.2% |

**Terrain impact is the deadliest category in the register** — a CFIT event kills 96% of those aboard. It is also, of the major categories, the one most thoroughly addressed since: ground-proximity warning systems and terrain-awareness displays became mandatory on large transports over the period the data covers.

**Weather is the most frequent cited factor** at a quarter of documented occurrences, but is comparatively survivable (75% fatality rate against the 86% of cruise events).

**Fuel exhaustion is the least lethal cause** at 56.5%. It typically results in a controlled forced landing with the aircraft under command and no fire load — the most survivable way to arrive.

By operating context:

| Operator category | Occurrences | Aboard | **Fatality rate** | No-survivor rate |
|---|---|---|---|---|
| Commercial airline | 3,881 | 119,896 | **69.3%** | 63.3% |
| Charter | 70 | 1,325 | 80.1% | 67.1% |
| Cargo / mail | 85 | 480 | 81.9% | 82.4% |
| Air taxi | 378 | 1,640 | 85.8% | 77.8% |
| Private | 52 | 307 | 87.6% | 82.7% |
| Military | 760 | 20,734 | **91.4%** | 77.4% |

Scheduled commercial operations are the most survivable segment and military the least — but note the confound again: military occurrences in this register are heavily weighted toward combat losses and large-transport disasters. The gap is real; its magnitude is not reliably measurable from this source.

Two further contextual findings:

- **Over-water losses are less survivable**: 79.8% fatality rate against 72.7% on land, and an 82.2% no-survivor rate against 66.5%. Water impact, delayed rescue and cold exposure compound.
- **Regional gaps shrink once each accident counts the same.** Deaths over people aboard run from 63.2% (North America) to 86.8% (Oceania), but that ratio is driven by a few large aircraft. Averaged accident by accident, every named region sits between 80% and 87%.

---

## 8. Insight 5 — The ten deadliest occurrences

| Date | Operator | Aircraft | Location | Aboard | Died |
|---|---|---|---|---|---|
| 1977-03-27 | Pan Am / KLM | Boeing 747 ×2 | Tenerife, Canary Islands | 644 | 583 |
| 1985-08-12 | Japan Air Lines | Boeing 747-SR46 | Mt. Osutaka, Japan | 524 | 520 |
| 1996-11-12 | Saudi Arabian / Kazakhstan Airlines | Boeing 747 / Il-76 | Charkhi Dadri, India | 349 | 349 |
| 1974-03-03 | Turkish Airlines | McDonnell Douglas DC-10 | Ermenonville, France | 346 | 346 |
| 1985-06-23 | Air India | Boeing 747-237B | Atlantic Ocean, W of Ireland | 329 | 329 |
| 1980-08-19 | Saudi Arabian Airlines | Lockheed L-1011 TriStar | Riyadh, Saudi Arabia | 301 | 301 |
| 1988-07-03 | Iran Air | Airbus A300B2 | Persian Gulf | 290 | 290 |
| 2003-02-19 | Military — IRGC | Ilyushin Il-76MD | Shahdad, Iran | 275 | 275 |
| 1979-05-25 | American Airlines | McDonnell Douglas DC-10 | Chicago O'Hare, Illinois | 271 | 271 |
| 1983-09-01 | Korean Air Lines | Boeing 747-230B | Sakhalin Island | 269 | 269 |

Eight of the ten killed everyone aboard. The exceptions are Tenerife, where 61 of 644 survived — and it remains the deadliest occurrence in the register — and Japan Air Lines 123, where 4 of 524 did. Of the ten, **two were collisions between aircraft (one on the ground, one in the air), two were shoot-downs, and two were maintenance-induced structural failures.** The others are a cargo door that opened in flight (Turkish Airlines), a bomb (Air India), an impact with a mountain (Iran, 2003) and a fire on board (Riyadh). The largest-loss events are overwhelmingly *system* failures — of air traffic separation, of maintenance oversight, of airspace deconfliction — rather than airframe failures.

---

## 9. Recommendations

**R1 — Fund consequence reduction for cruise-phase events, not just prevention.**
Cruise accidents are the rarest and the least survivable (86.4% fatality rate, 85.4% leaving no survivors). Prevention programmes are correctly weighted toward take-off and approach, where accidents actually happen. Nothing in the current portfolio addresses the survivability of the events that kill the most people per occurrence. *Owner: Safety Engineering. Evidence: Section 6.*

**R2 — Treat the post-1990 survivability plateau as a live question.**
Occupant survival rose from 21% to 34% between 1960 and 1999, then fell to 31%. Commission a focused review of whether the crashworthiness gains of the 1970s–80s have reached their engineering limit, or whether the plateau reflects a change in accident mix. This distinction determines whether further cabin-safety investment has a return. *Owner: Chief Safety Officer. Evidence: Section 4.*

**R3 — Prohibit the use of this register for supplier or fleet assessment.**
The manufacturer table in Section 5 ranks airframers almost perfectly by the size of aircraft they build. Without exposure data it cannot support a procurement judgement, and its surface plausibility makes it actively dangerous. Issue explicit guidance to procurement and fleet planning. *Owner: Data Governance. Evidence: Section 5.*

**R4 — Acquire exposure data before commissioning any successor analysis.**
Every question the committee is likely to ask next — is type X riskier than Y, is region A riskier than B, is the fleet getting safer — requires departures or flight hours as a denominator. Sourcing ICAO or IATA exposure statistics converts this dataset from a severity register into a genuine risk model. This is the single highest-value next investment. *Owner: Data & Analytics. Evidence: Section 2.*

**R5 — Deploy the severity model for triage only, under the dossier's conditions.**
At 0.713 ROC-AUC it ranks occurrences by expected severity usefully but cannot support a decision about any individual flight. Two conditions matter to this committee. First, validation recommends deploying the **simple logistic regression** rather than the gradient-boosted ensemble: they perform equivalently, and the simpler model is better calibrated and easier to defend. Second, the model is **near-uninformative for aircraft carrying 10–99 people** and misses the very events that matter most — its most confident errors are Alaska 261, Swissair 111 and Colgan 3407, total losses it scored as survivable because it cannot see failure mechanism, only aircraft size.

Approved uses: retrospective portfolio analysis, reserve estimation, case prioritisation, research. Prohibited uses: underwriting a single risk, operator certification, any customer-facing determination, and any inference about the *probability* of an accident. *Owner: Model Risk. Evidence: `MODEL_VALIDATION_DOSSIER.md`, Sections 4, 6 and 8.*

**R6 — Correct the ground-fatality double-count before any external publication.**
The register attributes the full World Trade Center ground toll to both aircraft, so one third of the century total of ground deaths (2,750 of 8,361) is counted twice. Any externally published figure must be corrected or footnoted. *Owner: Data Governance. Evidence: Section 3.*

---

## 10. What we would need to go further

| Gap | Consequence | Remedy |
|---|---|---|
| No exposure denominator | Cannot compute risk, only severity | ICAO/IATA departures and flight-hour statistics |
| Record ends June 2009 | Everything since then is missing | Refresh from the Aviation Safety Network or NTSB feed |
| Cause is narrative-derived | Regex cues, not investigator findings | Join to NTSB/ICAO coded probable-cause fields |
| No fleet-age or maintenance data | Cannot separate airframe from operator effects | Registry join on tail number |
| 47% of times of day missing pre-1997 | Time-of-day analysis is unreliable historically | Accept; treat as a known coverage limitation |

---

*Sources: all figures computed from `data/processed/crashes_features.csv`, derived from the Kaggle register recorded in `data/metadata/download_manifest.json` (SHA-256 `b796be21…a4bbf`). Reproduce with `make all`. Methodology, model performance and limitations: `docs/MODEL_VALIDATION_DOSSIER.md`.*
