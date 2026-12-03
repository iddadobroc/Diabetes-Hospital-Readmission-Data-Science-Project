---
license: cc-by-4.0
library_name: sklearn
tags:
  - tabular-classification
  - xgboost
  - healthcare
  - readmission
  - calibration
metrics:
  - average_precision
  - roc_auc
  - brier_score
pipeline_tag: tabular-classification
---

# Diabetes readmission risk at discharge

A calibrated XGBoost pipeline that estimates, at the moment of hospital discharge, the
probability that a diabetic patient is readmitted as an inpatient within 30 days. Its
purpose is to **rank** discharges so that limited follow-up goes first to the patients
most likely to come back. NOVA IMS, Enterprise Data Science Bootcamp 2026.

Every claim below is a measured number; the decision log of the project
(`docs/decision_log.md` in the GitHub repository) records how each one was obtained.

## Intended use

- Prioritising post-discharge follow-up (calls, early visits) when the care team can
  reach only part of the discharges, with a clinician reviewing every list.
- Teaching and demonstration of an end-to-end, leakage-safe modelling workflow.

## Must not be used for

- Diagnosis, treatment, or any decision about a patient without human review.
- Denying, delaying or limiting care, or ranking patients for anything but extra help.
- Real patients' data: the model is trained on US encounters of 1999-2008.
- Causal claims: the model ranks an observed outcome; it does not show that follow-up
  prevents readmissions.

## Contents of this repository

| File | What |
|---|---|
| `model.joblib` | The pipeline: feature selection (19 of the 37 features), one-hot preprocessing, XGBoost (393 trees, depth 4), isotonic calibrator (scikit-learn 1.9.1, XGBoost 3.4.1 on one thread, trained on Windows by the GitHub pipeline, identical to the model measured in the project notebook; load with `joblib.load`, only from this trusted repository) |
| `config.json` | Features, input levels, typical values, ID mappings, capacity cut-offs, library versions |
| `metrics.json` | Test metrics, baselines, tiers and the quality-gate values of this version |
| `sample_discharges.csv` | 2,000 test discharges in the raw UCI format, for the demo worklist |

The raw columns are turned into features by `prepare_features()` (`src/features.py`)
and `prepare_discharges()` (`src/scoring.py`) of the GitHub repository; the app on
Hugging Face uses the same code.

## Data

UCI Diabetes 130-US hospitals, 1999-2008 (Strack et al. 2014; CC BY 4.0): 101,766
inpatient encounters of 71,518 diabetic patients. The 2,423 encounters that ended in
death or hospice are excluded (no readmission can be observed, and they are not a
follow-up target), leaving 99,343. Positive class: readmitted in under 30 days (11.4%).

Patients, not encounters, are split 70 / 15 / 15 into train, validation and test,
stratified on the outcome, so no patient is on two sides (decision log D-039). The model
of this repository is fitted on train + validation (84,441 encounters of 59,506
patients); its isotonic calibrator learns from grouped out-of-fold scores.

**Features.** Of the 37 prepared features, the model uses 19, chosen by a vote of four
feature-selection methods (filter, L1 logistic regression, recursive elimination,
random forest; at least 3 votes of 4) that runs again inside every fit (D-038):
`age_band_order`, `time_in_hospital`, `num_lab_procedures`, `num_procedures`,
`num_medications`, `number_diagnoses`, `number_emergency`, `number_inpatient`,
`n_visits_last_year`, `payer_code`, `medical_specialty`, `discharge_disposition_desc`,
`admission_source_desc`, `diag_1_group`, `diag_2_group`, `diag_3_group`, `diabetesMed`,
`metformin`, `insulin`. The other 18 (race, gender, `change`, admission type, the
glucose and HbA1c tests, outpatient visits, the counts of diabetes drugs prescribed and
changed, and the diabetes drugs other than metformin and insulin) are still accepted as
input, but the model gives them no weight (their contribution is 0); outpatient visits
still count in `n_visits_last_year`, the total of the previous year's visits, which is
used.

## Results on the test patients

Measured once, on 14,902 encounters of 10,484 patients never used for fitting or
choices (1,698 readmissions, 11.4%).

| Ranking method | PR-AUC | ROC-AUC | Readmissions reached with capacity for 10% of discharges |
|---|---:|---:|---:|
| **This model** | **0.253** | **0.687** | **442 of 1,698** |
| Logistic regression | 0.227 | 0.676 | 411 |
| LACE index (clinical score) | 0.145 | 0.580 | 281 |
| Random order | 0.114 | 0.500 | 170 |

- **Uncertainty** (1,000 resamples of whole test patients): PR-AUC 0.229 to 0.281,
  ROC-AUC 0.672 to 0.701; gain over LACE +0.107 PR-AUC (+0.089 to +0.128).
- **Calibration:** mean estimated risk 11.5% against 11.4% observed (+0.07 pp); slope
  1.06; every risk decile within 1.6 pp of its observed rate; Brier score 0.095.
- **Tiers** (set by capacity, not by a fixed threshold): High = the 10% of discharges
  with the highest risk (on test 10.6% of the encounters, observed rate 29.0%, 27% of all
  readmissions); Medium = the next 20%; High + Medium hold 30.0% of the encounters and
  53% of the readmissions. Precision and recall in the top 10%: 0.296 and 0.260.
- **Quality gate** (fixed before the test set was opened): PR-AUC at least 0.20, at
  least 0.01 above LACE, High-tier recall at least 0.20, calibration gap at most 1 pp.
  Passed on all four lines (0.253; +0.107; 0.269; 0.07 pp).
- **Validation** (before the test): PR-AUC 0.241 ± 0.001 over 5 seeds.
- **All 37 features** (reported for information, nothing chosen after the test): the
  same recipe without the feature selection scores PR-AUC 0.249 on the same patients.

## Fairness

Share of each group's readmissions reached by the High tier on test (groups with at
least 500 encounters): Caucasian 27%, African American 29%; age under 50 41%, 50-59 26%,
60-69 30%, 70-79 24%, 80 and over 18%; female 25%, male 29% (all: 27%). The estimated
risk is within 0.7 pp of the observed rate in each of these groups. The intervals by
patient no longer overlap at the two ends of the age range (under 50: 31-50%, 80 and
over: 13-22%), and the gap has the same sign on validation (30% under 50, 19% at 80 and
over) and in the earlier model: older patients' readmissions reach the High tier less
often, a disparity to report and watch. Groups under 500 encounters
(Asian, Hispanic, Other, Unknown race) are too small to assess; gender Unknown/Invalid
(3 encounters) is not reported.

## Monitoring (plan for a deployed version)

The quality gate checks this version once, on past patients; it does not notice if the
patients, the coding or the practice change. A deployment would log every scored
discharge (encounter, model version, risk, tier), join the outcome when it is known
(30 days after discharge plus the recording delay), and review one page per month with
a named clinical owner (decision log D-035):

| What | Known | Signal | Action |
|---|---|---|---|
| Inputs: previous stays, discharge destination, admission source, age band, missing specialty and payer | At once | Population stability index above 0.2 | Check the data feed and the coding |
| Scores: share of discharges in the High tier | At once | Outside 7-13% (10% expected) for two months | Recompute the capacity cut-offs on recent scores |
| Calibration: observed rate against mean estimated risk, overall and by group | After the outcomes | Gap above 1 pp for two months (2 pp in one group) | Recalibrate on recent outcomes; review the group |
| Ranking: readmissions reached by the High tier, PR-AUC | After the outcomes, per quarter | Below 0.20 (the gate lines) | Retrain through the same pipeline and gate, new version tag |

Not implemented in this prototype, and not testable on this dataset, which has no dates.

## Limitations

- **Ranking, not certainty:** in the High tier 71% of the patients are not readmitted.
  The model tells the team where to look first, not who will come back.
- **Very high risks are uncertain:** the highest step of the isotonic calibration is
  62%, and above 50% it rests on a few dozen test patients (47, of whom 64% were
  readmitted; 7 above 60%). The app shows risks above 60% as "over 60%".
- **Labels:** readmissions to hospitals outside the network are recorded as "no", so
  some negatives are unobserved positives.
- **Era and population:** US hospitals, 1999-2008; practice and coding have changed.
- **Features:** 3 diagnosis codes per encounter, no lab values beyond HbA1c and glucose
  flags, no dates (`encounter_id` order is only approximately chronological).
- **Test set:** this test set (70/15/15 split, D-039) was opened once, for a recipe
  frozen beforehand. The earlier split's test set had been opened twice (D-031, D-032:
  PR-AUC 0.238 for the v1 model on all 37 features), and the team's choices (cleaning,
  features, search spaces, gate) were written with those results; part of those patients
  are in the new test set. The estimate is honest for the recipe, but not perfectly
  blind, and with 14,902 encounters its interval is wide (PR-AUC 0.23 to 0.28).
- **Explanations** (TreeSHAP contributions shown by the app) describe associations in
  the data, not causes.
- **Serialization:** `model.joblib` is a pickle; load it only from this repository.

## Authors

Group EDSB26_G19, NOVA IMS Enterprise Data Science Bootcamp 2026: Davide Corbo
(20251702), Luis Alcaide (20251865), Carlota Camarate (20251901), Libi Goren (20250932).

## Citation

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., &
Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates:
analysis of 70,000 clinical database patient records. *BioMed Research International*.
