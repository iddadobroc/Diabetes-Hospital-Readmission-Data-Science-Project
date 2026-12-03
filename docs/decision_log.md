# Decision log

This file records every methodological decision of the project: what was decided, why, which alternatives were considered and what impact the decision has on the data.

## How to use this log

- **One entry per decision**, numbered `D-001`, `D-002`, … Reference the ID in the code that implements it (e.g. `# see D-004`).
- **Status** is one of:
  - *Accepted*: agreed by the team and implemented, or ready to be implemented.
  - *Proposed*: drafted, waiting for team agreement.
  - *Open*: alternatives identified, no proposal agreed yet.
  - *Superseded by D-xxx*: replaced by a later decision.
- **Never delete or rewrite past entries.** If a decision changes, add a new entry and mark the old one as *Superseded*.
- **Always state the impact in numbers** (rows, columns, `<30` rate), so that every entry can be verified.
- **Update the log in the same commit** as the code that implements the decision.

Updates added after an entry was written are marked **Update** or **Evidence**, with their date; the original text is never rewritten.

All figures below refer to the raw `diabetic_data.csv` (101,766 encounters, 71,518 patients, `<30` rate 11.16%) loaded with `load_raw()`.

## Summary

| ID | Decision | Status |
|---|---|---|
| D-001 | Missing-value markers: `"?"` is missing, `"None"` is a category | Accepted |
| D-002 | ID columns cast to category | Accepted |
| D-003 | Decode ID columns with the lookup table | Accepted |
| D-004 | Remove expired encounters | Accepted |
| D-005 | Remove hospice encounters | Accepted |
| D-006 | Drop constant columns and `weight` | Accepted |
| D-007 | Drop rare medications | Accepted |
| D-008 | Explicit "Unknown" / "Missing" levels for missing categorical values | Accepted |
| D-009 | Group `medical_specialty` into top-N levels inside the model pipeline | Accepted |
| D-010 | Train/test split strategy | Accepted (option A); the 60/20/20 cut superseded by D-039 (70/15/15) for the deployed model |
| D-011 | Binary target definition | Accepted |
| D-012 | Identifiers are never used as features | Accepted |
| D-013 | Cleaning and split as shared, tested code in `src/` | Accepted |
| D-014 | Every learned step lives inside a scikit-learn `Pipeline` | Accepted |
| D-015 | Model selection protocol | Accepted |
| D-016 | Evaluation metrics and class imbalance | Accepted |
| D-017 | No random internal splits (early stopping, Keras, stacking) | Accepted |
| D-018 | XGBoost AFT on interval-censored times | Accepted |
| D-019 | Choice of the model | Accepted |
| D-020 | Statistical comparison of models with patient-level uncertainty | Open |
| D-021 | Nested grouped cross-validation | Open |
| D-022 | Calibration, decision curve and capacity tiers | Accepted (calibration and tiers); Open (decision curve) |
| D-023 | Ranking objectives aligned with the follow-up capacity | Open |
| D-024 | Clinically grounded features and a LACE baseline | Accepted (LACE baseline); Open (features) |
| D-025 | Using the three-level outcome | Open |
| D-026 | Patient-history features from earlier encounters | Open |
| D-027 | Conformal prediction for risk with guarantees | Open |
| D-028 | Fairness audit | Accepted (baseline audit); Open (intersections, conformal) |
| D-029 | Explainability, robustness and data limits | Open |
| D-030 | Audit against scikit-learn's "Common pitfalls and recommended practices" | Accepted |
| D-031 | The shared test set was scored once by the LA stream (2026-10-14) | Accepted |
| D-032 | Final recipe, calibration rule and quality gate, fixed before the test is opened | Accepted; the v1 recipe superseded by D-039 (the rules are kept) |
| D-033 | Deployment: GitHub Actions, Hugging Face model repository and Gradio Space | Accepted |
| D-034 | One XGBoost thread, so that every machine builds the same model | Accepted |
| D-035 | Monitoring plan for a deployed version | Proposed |
| D-036 | A fine-tuned language model as a challenger, recipe fixed before validation | Proposed |
| D-037 | TabPFN, a tabular foundation model, as challenger of the deployed XGBoost | Proposed (XGBoost stays deployed; gain proven on validation) |
| D-038 | Feature selection by the consensus of four methods, inside the pipeline | Accepted (through D-039: not inferior on validation, 19 of 37 variables) |
| D-039 | A new 70/15/15 split and a blind re-run of the model selection, with and without the feature selection | Accepted (test PR-AUC 0.253, gate passed) |
| D-040 | Comparison with the study that published the dataset (Strack et al. 2014) | Accepted (information only; HbA1c dry run: +0.0004 PR-AUC, within noise) |

---

## D-001 — Missing-value markers
- **Date:** 2026-10-05 · **Status:** Accepted · **Implemented in:** `src/data_prep.py` (`load_raw()`)
- **Decision:** Load the data with `keep_default_na=False, na_values=["?"]`.
- **Rationale:** The dataset uses `"?"` as its missing-value marker, which pandas does not recognise by default. Pandas does, however, turn the string `"None"` into NaN, while in `max_glu_serum` and `A1Cresult` `"None"` means "test not performed" (course brief), which is informative and not missing.
- **Alternatives considered:** Default `pd.read_csv()` — rejected, it produced misleading profiling alerts (`max_glu_serum` 94.7% and `A1Cresult` 83.3% "missing"; `weight` reported as imbalanced instead of 96.9% missing).
- **Impact:** No rows removed. Real missing values now visible: `weight` 98,569 (96.9%), `medical_specialty` 49,949 (49.1%), `payer_code` 40,256 (39.6%), `race` 2,273 (2.2%), `diag_3` 1,423, `diag_2` 358, `diag_1` 21.

## D-002 — ID columns cast to category
- **Date:** 2026-10-05 · **Status:** Accepted · **Implemented in:** `src/data_prep.py` (`load_raw()`)
- **Decision:** Cast `admission_type_id`, `discharge_disposition_id` and `admission_source_id` to `category`.
- **Rationale:** They are codes, not quantities: their numeric order and distances have no meaning.
- **Impact:** No rows or columns removed; the columns are profiled and later encoded as categorical.

## D-003 — Decode ID columns with the lookup table
- **Date:** 2026-10-05 · **Status:** Accepted · **Implemented in:** `src/data_prep.py` (`load_mappings()`, `add_mapping_descriptions()`)
- **Decision:** Parse `IDS_mapping.csv` into one dictionary per ID column and add `*_desc` columns next to the original IDs. Merge the descriptions without information (`NULL`, `Not Mapped`, `Not Available`, `Unknown/Invalid`) into a single `Unknown` level.
- **Rationale:** The file contains 3 lookup tables stacked on top of each other, so it is not a dataset and must not be profiled or joined as one table. Keeping the IDs makes filters reproducible; the descriptions make the data readable.
- **Impact:** +3 columns. Only one of `*_id` / `*_desc` will be used as a feature, since they are perfectly associated.
- **Known issue:** descriptions 19, 20 and 21 are quoted and contain a comma, so the current parser keeps the quotes. To be fixed with `csv.reader` (README, Step 0). Filters must always use the IDs, not the descriptions.
- **Update (2026-10-05):** known issue resolved: `load_mappings()` now parses the file with `csv.reader` (README, Step 0), so descriptions 19, 20 and 21 no longer keep their quotes.

## D-004 — Remove expired encounters
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Drop encounters with `discharge_disposition_id` in {11, 19, 20} (21 is defined in the lookup table but does not occur in the data).
- **Rationale:** Based on the descriptions in `IDS_mapping.csv` ("Expired", "Expired at home…", "Expired in a medical facility…"), these patients died during the encounter, so a readmission cannot be observed. All 1,652 rows are labelled `NO` by construction; keeping them would teach the model that very severe profiles carry a low risk. The prototype also has no follow-up decision to support for these patients.
- **Alternatives considered:** None viable.
- **Impact:** −1,652 rows (101,766 → 100,114; 70,439 patients); `<30` rate 11.16% → 11.34%.
- **Limitations:** The dataset has no date-of-death field: deaths after discharge cannot be identified and remain labelled `NO`. 14 encounters have an `encounter_id` greater than an expired encounter of the same patient, so either `encounter_id` is not strictly chronological or the source contains inconsistencies.
- **Update (2026-10-19):** implemented in `clean()` (`src/features.py`, constant `EXPIRED`), codes checked against the lookup table with an `assert` in the notebooks. No alternative to test.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-005 — Remove hospice encounters
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Drop encounters with `discharge_disposition_id` in {13, 14} ("Hospice / home", "Hospice / medical facility").
- **Rationale:** Hospice is end-of-life care: for these patients a readmission is not a prevention target and follow-up has a different meaning (palliative care). Consistent with Strack et al. (2014) and with the project plan.
- **Alternatives considered:** Keep them with a `hospice` flag. These patients can be readmitted: 43 of 771 are `<30` and 43 are `>30`.
- **Impact (after D-004):** −771 rows (100,114 → 99,343; 69,990 patients); `<30` rate 11.34% → 11.39%.
- **Evidence (2026-10-19):** `DC_Models/01_cleaning_variants.ipynb`: the alternative against the proposals (variant P), same 5 patient-grouped folds on the development patients (test patients excluded), logistic regression (LR) and gradient boosting (GB), scored on the same encounters. Reference P: PR-AUC 0.2129 (LR), 0.2256 (GB). Decision rule: better/worse only with at least 4 folds of 5; a difference matters from 0.005. Alternative A1 (keep the hospice encounters with a `hospice` flag): LR −0.0011 PR-AUC (worse, 4 folds lost), GB −0.0004 (tie). Both models already score the hospice encounters lower (mean score 0.30–0.32 against 0.46; their `<30` rate is 5.6%). **Recommendation: accept the proposal** (no gain, and hospice is not a prevention target). Implemented as the default of `clean(hospice="drop")`.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-006 — Drop constant columns and `weight`
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Drop `examide`, `citoglipton` and `weight`.
- **Rationale:** `examide` and `citoglipton` are always "No" (no information). `weight` is 96.9% missing, and the brief asks not to cast its bands to numeric values. Already planned in the project plan.
- **Alternatives considered:** Keep a `weight_recorded` flag (recorded vs. missing) — can be reconsidered if the EDA shows a relationship with the target.
- **Impact:** −3 columns.
- **Evidence (2026-10-19):** `DC_Models/01_cleaning_variants.ipynb`: the alternative against the proposals (variant P), same 5 patient-grouped folds on the development patients (test patients excluded), logistic regression (LR) and gradient boosting (GB), scored on the same encounters. Reference P: PR-AUC 0.2129 (LR), 0.2256 (GB). Decision rule: better/worse only with at least 4 folds of 5; a difference matters from 0.005. Alternative A4 (`weight_recorded` flag): LR 0.0000, GB +0.0002 (ties); the `<30` rate is 11.3% with and without a recorded weight. **Recommendation: accept the proposal.** Implemented as the default of `clean(weight_flag=False)`.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-007 — Drop rare medications
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Drop medication columns with fewer than 100 non-"No" rows, after computing the medication summary features (Step 2), so that their information is still counted there.
- **Rationale:** With so few non-"No" values these columns cannot be learned reliably and make the association measures unstable (source of the spurious "high correlation" profiling alerts).
- **Columns (non-"No" rows):** `acetohexamide` (1), `glimepiride-pioglitazone` (1), `metformin-pioglitazone` (1), `metformin-rosiglitazone` (2), `troglitazone` (3), `glipizide-metformin` (13), `tolbutamide` (23), `miglitol` (38), `tolazamide` (39), `chlorpropamide` (86).
- **Alternatives considered:** Group them into a single `other_meds` feature.
- **Impact:** −10 columns. The next least used drug is `acarbose` (308 rows), which is kept.
- **Evidence (2026-10-19):** `DC_Models/01_cleaning_variants.ipynb`: the alternative against the proposals (variant P), same 5 patient-grouped folds on the development patients (test patients excluded), logistic regression (LR) and gradient boosting (GB), scored on the same encounters. Reference P: PR-AUC 0.2129 (LR), 0.2256 (GB). Decision rule: better/worse only with at least 4 folds of 5; a difference matters from 0.005. Alternative A2 (`other_meds` feature): LR 0.0000 (tie), GB identical predictions (the feature is never used: only about 200 encounters take a rare drug). **Recommendation: accept the proposal** (simpler). Implemented as the default of `clean(rare_meds="drop")`; the medication counts are computed before the drop.
- **Update (2026-10-20):** The list was chosen by counting non-"No" rows on **all** encounters, test patients included. The count does not use the target, and A2 shows that these drugs carry no signal, so the effect on the scores is negligible; but strictly it is a choice learned from data that include the test set (D-030). The list is now a fixed constant (`RARE_MEDICATIONS` in `src/features.py`) and is not recomputed. The strict alternative would be to count on the training rows only, inside the pipeline.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-008 — Explicit levels for missing categorical values
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Replace missing values with `"Unknown"` in `race`, `payer_code` and `medical_specialty`, and with `"Missing"` in `diag_1`, `diag_2` and `diag_3`. Keep the 3 `gender == "Unknown/Invalid"` encounters as they are.
- **Rationale:** Missingness itself can be informative (e.g. a missing specialty reflects how the encounter was recorded). The project plan asks for an explicit "Unknown" level; the brief asks not to infer gender.
- **Alternatives considered:** Imputation with the mode — rejected, it would invent values.
- **Impact:** No rows removed.
- **Update (2026-10-19):** implemented in `clean()`. The missing diagnoses become `"Missing"` in the `diag_*_group` features; the raw `diag_1/2/3` strings stay as reference columns (never features), so they keep their NaN.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-009 — Group `medical_specialty`
- **Date:** 2026-10-05 · **Status:** Proposed
- **Decision:** Keep the top-N most frequent levels (~10) and merge the rest into `"Other"`, as a step of the model pipeline fitted on the training set only.
- **Rationale:** 72 levels, many very rare; the top 10 cover ~86% of the non-missing values. Choosing the levels on the full dataset would leak information from the test set.
- **Alternatives considered:** Manual grouping by clinical area (e.g. surgery, internal medicine).
- **Impact:** To be measured on the training set.
- **Update (2026-10-19), implementation:** the rule is applied to **every** categorical feature, not only `medical_specialty`: at most the 10 most frequent levels with at least 100 training rows are kept (`OneHotEncoder`/`OrdinalEncoder` with `min_frequency=100`, `max_categories=11`, `src/preprocessing.py`), fitted inside the pipeline. The rest, and any level unseen in training, go to one infrequent level, not to `"Other"`, which is already a real value of `race`. `gender` keeps all its levels (project brief).
- **Evidence (2026-10-19):** `DC_Models/01_cleaning_variants.ipynb`: the alternative against the proposals (variant P), same 5 patient-grouped folds on the development patients (test patients excluded), logistic regression (LR) and gradient boosting (GB), scored on the same encounters. Reference P: PR-AUC 0.2129 (LR), 0.2256 (GB). Decision rule: better/worse only with at least 4 folds of 5; a difference matters from 0.005. Alternative A3 (fixed grouping by clinical area, `SPECIALTY_GROUPS` in `src/features.py`, 15 areas): LR +0.0012 (better, 5 of 5 folds), GB −0.0010 (worse, 4 folds lost); on first encounters +0.0012 / +0.0006. Mixed and below 0.005: a tie. **Recommendation: keep the proposal by default**; A3 is a defensible option for a linear final model (readable groups, and it keeps Oncology/Hematology, about 20% `<30`, that the top-10 rule merges). Caveat: the mapping was written from the level names after seeing a table of rates by specialty on all the data; target rates are looked at on training rows only from now on.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.

## D-010 — Train/test split strategy
- **Date:** 2026-10-05 · **Status:** Proposed (option A; was Open)
- **Problem:** `patient_nbr` repeats (71,518 patients for 101,766 encounters). A random split by encounter would put the same patient in both train and test and inflate the metrics.
- **Options:**
  - **A — All encounters + grouped split on `patient_nbr`** (`GroupShuffleSplit` for the test holdout, `GroupKFold` for cross-validation). Keeps all the data and matches the real use case (every discharge is scored).
  - **B — First encounter per patient only** (Strack et al.). Simpler and with independent rows, but loses ~30% of the encounters; `<30` rate 8.8% on the raw data. It also assumes that `encounter_id` gives the chronological order (see the limitation in D-004).
- **Proposal:** A.
- **Impact:** To be filled once decided.
- **Evidence (2026-10-19):** `DC_Models/01_cleaning_variants.ipynb`: the alternative against the proposals (variant P), same 5 patient-grouped folds on the development patients (test patients excluded), logistic regression (LR) and gradient boosting (GB), scored on the same encounters. Reference P: PR-AUC 0.2129 (LR), 0.2256 (GB). Decision rule: better/worse only with at least 4 folds of 5; a difference matters from 0.005. Alternative A5 (train on the first encounter per patient only): GB **−0.0111** PR-AUC on all encounters (0 folds won of 5) and −0.0049 even when scored on first encounters only, the population of option B; LR −0.0008. The later encounters are useful training data. **Recommendation: option A.**
- **Update (2026-10-19), implementation:** `split_by_patient()` (`src/features.py`): two `GroupShuffleSplit` cuts on `patient_nbr`, 60/20/20 train/validation/test of the patients, `random_state=42`; 59,814 / 19,727 / 19,802 encounters, `<30` rate 0.114 / 0.114 / 0.112. Both modelling streams (`LA_Models/`, `DC_Models/`) use the same split, so their final test scores are measured on the same patients.
- **Update (2026-11-26), impact:** the "Impact" line above was never filled. Option A removes no encounter: 99,343 encounters of 69,990 patients in train / validation / test = 59,814 / 19,727 / 19,802 encounters. The fingerprints of the three sets (`fingerprint()` and `SPLIT_FINGERPRINTS` in `src/features.py`, moved there from `02_data_cleaning`) are train `1e2fece0c48e`, validation `920e3a74bf6e`, test `fe3f135ba61d`. The test `<30` rate (0.112) was printed here and in the README before the test was meant to be opened: a share of the outcome, not used for any choice.
- **Update (2026-11-26), status Accepted:** agreed by the team (Davide Corbo, Luís Alcaide) as implemented in `clean()` and `src/preprocessing.py`; the evidence is above, and the final model (D-032) is built on it.
- **Update (2026-12-03):** option A (all encounters, grouped on the patient) stays. The 60/20/20 cut is superseded for the deployed model by the stratified 70/15/15 cut of D-039 (`split_stratified_by_patient`, seed 2026); `split_by_patient` and its fingerprints remain for the notebooks that document the v1 model.

## D-011 — Binary target definition
- **Date:** 2026-10-05 · **Status:** Accepted
- **Decision:** `readmitted_30 = 1` if `readmitted == "<30"`, else `0` (`>30` and `NO` are both negative). The raw `readmitted` column is never used as a feature.
- **Rationale:** Defined by the course brief: the task is early readmission in less than 30 days.
- **Impact:** Positive class 11.16% on the raw data (11.39% after D-004 and D-005), so the classes are imbalanced: handled with class weights and evaluated with PR-AUC and top-K metrics (project plan).

## D-012 — Identifiers are never features
- **Date:** 2026-10-05 · **Status:** Accepted
- **Decision:** `encounter_id` is used only as the row key and `patient_nbr` only to group the split; neither is used as a feature.
- **Rationale:** They are identifiers assigned over time (their "high correlation" profiling alert is an artefact) and carry no clinical meaning.
- **Impact:** −2 columns from the feature set.

## D-013 — Cleaning and split as shared, tested code in `src/`
- **Date:** 2026-10-19 · **Status:** Accepted · **Implemented in:** `src/features.py`, `tests/test_src.py`
- **Decision:** The row-by-row cleaning (`clean()`), the feature lists and the patient-grouped split (`split_by_patient()`, `first_encounter_only()`) live in `src/features.py`; every notebook imports them. The alternatives of Step 1 are options of `clean()`, whose defaults are the proposals.
- **Rationale:** Project rule (shared code lives in `src/`, notebooks import it), course structure (`src/features.py`, `tests/`) and project plan. One implementation means both work streams clean the data identically.
- **Impact:** 99,343 encounters of 69,990 patients, `<30` rate 11.39% with the defaults. 17 unit tests (`python -m unittest`) check the rules, including the leakage ones (no patient in two sets, no identifier or target among the features).
- **Update (2026-11-26):** 23 tests by 2026-10-20 (not 17), 27 after this update. Steps 3-7 of `clean()` moved into `prepare_features()`, so that the app and `train.py` derive the features of a new discharge with the same code; the output and the step log of `clean()` were checked identical to the previous version, for the default options and for all the alternatives together.

## D-014 — Every learned step lives inside a scikit-learn `Pipeline`
- **Date:** 2026-10-19 · **Status:** Accepted · **Implemented in:** `src/preprocessing.py`
- **Decision:** Rare-level grouping, encoding and scaling are scikit-learn transformers (`make_preprocessor`), combined with the model in one `Pipeline` (`make_pipeline`). Three variants: `linear` (scaled numbers, one-hot), `onehot` (raw numbers, one-hot), `ordinal` (integer codes for native categorical support); CatBoost and EBM read the categories natively.
- **Rationale:** Cloned and refitted automatically on the fitting rows of every split, cross-validation fold and hyperparameter search, so nothing learned can come from the rows being scored. One serialisable object, as the project plan asks (`pipeline.joblib`).
- **Impact:** Checked against an independent hand-written preprocessing: identical validation scores (PR-AUC 0.210 logistic regression, 0.224 gradient boosting).

## D-015 — Model selection protocol
- **Date:** 2026-10-19 · **Status:** Proposed · **Implemented in:** `DC_Models/02_model_exploration.ipynb`
- **Decision:** (1) Hyperparameters tuned by random search on `StratifiedGroupKFold(5)` of the **training** rows, with `groups=patient_nbr`. (2) Tuned candidates compared on the validation set. (3) The best 3 plus the logistic regression baseline re-scored fold by fold on train + validation; a model beats a simpler one only if it wins at least 4 of 5 folds, otherwise the simpler is preferred. (4) The chosen pipeline refitted on train + validation and scored **once** on test (locked behind `OPEN_TEST`).
- **Rationale:** Validation is never used for tuning, so its scores are not optimised directly; the paired fold-by-fold rule separates real gains from the luck of one sample of patients.
- **Alternatives considered:** Nested cross-validation (D-021), more rigorous and about five times slower.
- **Limitations:** The shortlist is chosen on validation and step (3) includes validation, so the step-(3) scores are slightly optimistic; the single test evaluation measures by how much.
- **Update (2026-10-20):** (3b) The shortlist is also refitted with 5 seeds on train and scored on validation, so that a gap is not mistaken for the luck of one seed (D-030). (4) The test set scores the chosen model with **both** calibration options of D-022; the primary option is declared (`PRIMARY`) from the rehearsal on validation **before** the test is opened, and the notebook refuses to open it otherwise. Both rows are logged; nothing is chosen after.
- **Update (2026-11-26), status Accepted:** applied end to end. Steps (1)-(3) in `02_model_exploration`; the calibration rehearsal, the declaration of `PRIMARY` and the single test evaluation in `03_final_model` (D-032). One change: the test scores only the `PRIMARY` option, not both, because the rule picking it was written before the rehearsal.

## D-016 — Evaluation metrics and class imbalance
- **Date:** 2026-10-19 · **Status:** Accepted · **Implemented in:** `src/evaluation.py`
- **Decision:** Main metric PR-AUC (average precision); also ROC-AUC and precision/recall on the 10% highest-risk encounters (the follow-up capacity); threshold metrics, log loss and Brier score are logged for reference. Imbalance handled with balanced class weights (or `scale_pos_weight`), never with resampling.
- **Rationale:** Project plan (PR-AUC, top-K, class weights rather than naive oversampling). With 11% positives, accuracy rewards the model that flags nobody (0.886).
- **Impact:** A random ranking scores PR-AUC ≈ 0.114 (the validation `<30` rate); results are also shown as lift over that rate.

## D-017 — No random internal splits (early stopping, Keras, stacking)
- **Date:** 2026-10-19 · **Status:** Accepted · **Implemented in:** `DC_Models/02_model_exploration.ipynb`, `src/models.py`
- **Decision:** Early stopping is off in every boosting library and network: the number of trees or epochs is a hyperparameter tuned by the grouped search. The Keras wrapper trains for a fixed number of epochs (no `validation_split`). Stacking (`StackingClassifier`) is not used; ensembles are soft-voting averages.
- **Rationale:** Each of these holds out rows **by encounter** (a random 10%, the last rows of the array, or non-grouped internal folds), which puts encounters of the same patient on both sides: patient-level leakage inside the training set, and an optimistic stopping point or meta-model.
- **Alternatives considered:** An early-stopping set cut with `GroupShuffleSplit` from the fitting rows of each fold; a stacking meta-model trained on grouped out-of-fold predictions. Both possible, not needed so far.

## D-018 — XGBoost AFT on interval-censored times
- **Date:** 2026-10-19 · **Status:** Accepted · **Implemented in:** `src/models.py` (`XGBAFTClassifier`)
- **Decision:** The accelerated-failure-time model is trained on interval-censored times built from the binary target: T in [0, 30] days if `<30`, T in [30, +∞) otherwise (`>30` and `NO` alike). It returns P(T ≤ 30) = F((log 30 − f(x)) / σ); the distribution (normal, logistic, extreme) and σ are tuned. Boosting starts at 30 days (`base_score`), with `max_delta_step=0.7`.
- **Rationale:** The dataset has no readmission dates, so with this information the AFT is a binary classifier with another link function; its time interpretation can still be useful in the report. With XGBoost's default start (0.5 days) and σ < 1 the training **diverged** (every predicted log-time ≈ −3000, PR-AUC 0.114 = random); a unit test now guards against it.
- **Impact:** Tuned AFT: validation PR-AUC 0.223, the best top-10% recall of all models (0.239).

## D-019 — Choice of the model
- **Date:** 2026-10-19 · **Status:** Proposed
- **Decision:** Tuned **XGBoost** as the production model; the soft-voting ensemble (XGBoost + AFT + Keras) reported as the challenger; **EBM** as the interpretable alternative for clinicians.
- **Rationale:** `DC_Models/02_model_exploration.ipynb`, validation PR-AUC: ensemble 0.229, XGBoost 0.226, scikit-learn gradient boosting 0.224, AFT 0.223, CatBoost / LightGBM / Keras 0.222, EBM 0.221, logistic regression 0.210, random forest 0.208, extra trees 0.202 (random: 0.114). Fold by fold on train + validation: ensemble 0.230 ± 0.003, XGBoost 0.228 ± 0.004, gradient boosting baseline 0.226 ± 0.005, logistic regression 0.213 ± 0.002. The ensemble wins 5 of 5 folds against XGBoost, but by 0.0024 on average, below the 0.005 that matters, for three models to calibrate, explain and serve. Boosting beats the logistic regression in every fold (+0.013).
- **Alternatives considered:** The ensemble as production model; EBM (0.005 behind XGBoost on validation, fully readable); the logistic regression (simplest, clearly weaker).
- **Next:** Calibration and capacity tiers on validation (D-022) before the single test evaluation. To be compared with the final model of `LA_Models/` on the same test patients.
- **Update (2026-11-26):** the LA final model had already been scored on the test set on 2026-10-14 (D-031): the comparison with it is reported, it is not a selection step. **Reproducibility:** the exact hyperparameters were recovered from the search (`FINAL_PARAMS` in `src/final_model.py`, `ParameterSampler` with the same seed). Refitted on train today the model scores validation PR-AUC 0.2278 (log of 2026-10-19: 0.2263). Data and split are identical (same fingerprints); XGBoost was reinstalled on 2026-10-20 (now 3.4.1), after the logged run, which explains the gap.
- **Update (2026-11-26), status Accepted:** tuned XGBoost is the deployed model; it passed the quality gate on the test set (D-032). The ensemble stays the challenger (+0.002 on validation, three models to serve); EBM is not deployed.
- **Update (2026-11-29), what would change our mind:** a challenger (another model family, a pretrained tabular model or an LLM) that beats tuned XGBoost on validation by at least 0.005 PR-AUC, the difference used throughout (well above the seed noise of ± 0.0012, D-034), and wins at least 4 of 5 grouped folds on train + validation, with calibration and per-patient reasons of comparable quality. The test set is already opened (D-031, D-032), so such a model could be reported as a challenger but published only as a new version measured on new, untouched data. A request from the clinicians for a fully readable model would make EBM (0.005 behind on validation) the candidate.

## D-030 — Audit against scikit-learn's "Common pitfalls and recommended practices"
- **Date:** 2026-10-20 · **Status:** Accepted · **Implemented in:** `src/calibration.py`, `src/models.py` (`with_seed`), `DC_Models/02_model_exploration.ipynb`
- **Decision:** The code was checked against chapter 12 of the scikit-learn user guide (inconsistent preprocessing, data leakage, controlling randomness). What holds, and what was fixed:
  - **12.1 Inconsistent preprocessing:** holds. Every learned step is inside the pipeline (D-014), refitted with the model. **Fixed:** the calibration planned in Stage 6 did not reach the test (Stage 7 scored an uncalibrated refit), and a calibrator learned for the train-only model would not match a model refitted on train + validation: two consistent options, D-022.
  - **12.2 Data leakage:** holds for every split, fold and search (grouped by patient, D-010, D-014, D-017); the test set is still closed. Three looks at data that include the test patients, all small: (a) the rare-medication list was counted on all encounters (D-007, update); (b) `LA_Models/01_preprocessing_and_models.ipynb`, cell 10, shows the `<30` rate by ID code on all encounters, test patients included (a descriptive table of the decoded codes, used to argue that they are categories, not numbers; no rule or threshold is taken from it); (c) the clinical-area mapping of A3 was written after seeing rates by specialty on all the data (already stated in `01_cleaning_variants`). From now on target rates are looked at on training rows only.
  - **12.3 Controlling randomness:** splitters receive an integer seed (same folds for every model and search, so fold-by-fold comparisons are valid); estimators receive the integer `SEED` (reproducible runs). **Fixed:** the elastic-net logistic regression (`saga`, which shuffles the rows) had no `random_state`, so its score changed from run to run. **Added:** the scikit-learn guide warns that with one integer seed a model may look good because of that seed; the shortlist of 5.12 is now refitted with 5 seeds. Results: RESULTS_PLACEHOLDER
- **Alternatives considered:** Passing a `RandomState` instance to the estimators, as the guide suggests for robust cross-validation. Not adopted: `clone` deep-copies the instance (scikit-learn 1.9), so every fold would start from the same state anyway, and XGBoost, CatBoost and Keras take integer seeds only. The multi-seed check gives the same information explicitly.
- **Update (2026-11-26):** two corrections. (1) "The test set is still closed" (12.2) was wrong when written: the LA stream had scored it on 2026-10-14 (D-031). (2) The 5-seed check (cell 48 of `02_model_exploration`) never ran and the RESULTS_PLACEHOLDER above was never filled; the check is done for the chosen model in `DC_Models/03_final_model`, results in D-032.
- **Known limits:** `KerasMLPClassifier` calls `keras.utils.set_random_seed`, which also sets NumPy's global seed; harmless as long as every other estimator gets an explicit `random_state`. TensorFlow on a multi-threaded CPU is not bit-for-bit deterministic, so the Keras model and the ensemble can move in the fourth decimal between runs.

## D-031 — The shared test set was scored once by the LA stream
- **Date:** 2026-11-26 · **Status:** Accepted
- **Fact:** On 2026-10-14 (commit `9df5030`), `LA_Models/01_preprocessing_and_models.ipynb`, cell 77, refitted its gradient boosting on train + validation and scored it on the shared test set (same split, seed 42): PR-AUC 0.232, ROC-AUC 0.676, precision / recall in the top 10% 0.279 / 0.249 (`reports/experiments-readmission.csv`). The README ("the test set is never opened during model selection") and D-030 ("the test set is still closed") were wrong from that date.
- **Decision:** keep the split of D-010 and document the opening.
- **Rationale:** No step of the DC selection read that score: tuning on the grouped CV of the training rows, comparison on validation (D-015, D-019). The final recipe, the calibration rule and the quality gate are fixed in `src/final_model.py` and in D-032 **before** the DC test evaluation, which is run once.
- **Alternatives considered:** A new split with another seed. Rejected: every search, comparison and number of D-004 to D-030 would have to be redone, for a test set that one similar model, not the chosen one, has seen once.
- **Limitations:** The team knew one result on these test patients (0.232 for a similar boosting model). The final test score is still an honest estimate of the chosen recipe, but not a perfectly blind one; this is stated in the model card and in the presentation.

## D-032 — Final recipe, calibration rule and quality gate, fixed before the test is opened
- **Date:** 2026-11-26 · **Status:** Accepted · **Implemented in:** `src/final_model.py`, `DC_Models/03_final_model.ipynb`, `check_quality.py`
- **Model:** the tuned XGBoost of D-019 with one-hot preprocessing (`build_pipeline()`, `FINAL_PARAMS`).
- **Calibration rule (D-022):** options A and B are both fitted on the training rows only and scored on validation. `PRIMARY` = the option with the lower validation Brier score; if the two differ by less than 0.001, **B** (the deployed model is then fitted on every row). Isotonic calibration; capacity cut-offs on the raw score.
- **Capacity (D-022):** High = the 10% of discharges with the highest risk, Medium = the next 20%, Low = the rest. The shares are a capacity, not a target: the hospital sets them.
- **Baselines reported with the model:** random order (expected value at the `<30` rate), the LACE index (D-024), the logistic regression baseline of `02_model_exploration`.
- **Quality gate**, on the test patients: PR-AUC at least 0.20; at least 0.01 above the LACE baseline; recall in the top 10% at least 0.20; calibration-in-the-large |mean risk − observed rate| at most 1 pp. If one line fails, `check_quality.py` stops the pipeline and the model is not published; the model is not changed after the test to pass it.
- **Final fit:** the `PRIMARY` option on train + validation (79,541 encounters), scored once on test (19,802 encounters). The same recipe is what `train.py` rebuilds in the GitHub pipeline and publishes to Hugging Face.
- **Results:** added below as Evidence, rehearsal first, test once.
- **Evidence (2026-11-26), rehearsal on validation, before the test** (`DC_Models/03_final_model`, Stages 2-6; both options fitted on train only):
  - 5 seeds: validation PR-AUC 0.2283 ± 0.0011 (0.2268..0.2294), so gaps between models below ~0.002 are seed noise.
  - Calibration: A Brier 0.0968, mean risk 10.9% against 11.4% observed (−0.47 pp), slope 0.88, High tier 9.4% of encounters; **B** Brier 0.0963, 11.5% against 11.4% (+0.10 pp), slope 0.99, High tier 9.98%. Brier A − B = +0.00047 → **`PRIMARY = "B"`** (lower Brier, and the tie rule gives B as well). Declared in `src/final_model.py`.
  - Tiers with B: High = 10.0% of encounters, `<30` rate 27.3%, 23.9% of the readmissions; High + Medium = 30.2%, 19.5%, 51.6%.
  - Drivers (TreeSHAP, 5 grouped folds of train): the rankings correlate at least 0.958 between folds; 11 of the 12 largest features are the same in every fold; `number_inpatient` and the discharge destination lead.
  - Baselines: LACE PR-AUC 0.139, logistic regression 0.210, random 0.114.
- **Clarification (2026-11-26), before the test:** the isotonic risks have ties that lower PR-AUC (0.220 instead of 0.228 on validation for the same order). The worklist ranks by the raw score, so the ranking metrics of the gate (PR-AUC, recall in the top 10%) are computed on the raw score and the calibration line on the calibrated risk (`evaluate()` in `src/final_model.py`). The thresholds are unchanged.
- **Evidence (2026-11-26), the test set, opened once** (`DC_Models/03_final_model`, Stage 7; numbers in `reports/final_test_metrics.json` and in the experiment log). Model: option B fitted on train + validation; 19,802 test encounters of 13,998 patients, 2,216 readmissions (11.2%).
  - Ranking (raw score): PR-AUC **0.239**, ROC-AUC 0.675, precision / recall in the top 10% 0.287 / 0.256. Baselines on the same patients: logistic regression 0.218 / 0.667, LACE 0.140 / 0.571, random 0.112.
  - With capacity for 10% of the discharges (1,981 calls): **568 readmissions reached**, against 523 (logistic regression), 336 (LACE) and 222 expected at random: +232 over LACE.
  - Calibration: mean risk 11.5% against 11.2% observed (+0.35 pp), slope 0.98, intercept −0.08, Brier 0.094; every risk decile within 1.3 pp of its observed rate.
  - Tiers (cut-offs from the out-of-fold reference): High 9.8% of encounters, observed rate 28.8% (mean risk 28.3%), 25.3% of the readmissions; High + Medium 30.4%, 19.4%, 52.6%.
  - **Quality gate: passed on all four lines** (PR-AUC 0.239 ≥ 0.20; +0.099 over LACE ≥ 0.01; High-tier recall 0.253 ≥ 0.20; calibration gap 0.35 pp ≤ 1 pp).
  - The test PR-AUC (0.239) is above validation (0.228) and above the LA score on the same patients (0.232, D-031): the 5-seed spread (± 0.001) is smaller than this gap, so it reflects these patients, not the model; the honest summary is "about 0.23".

## D-033 — Deployment: GitHub Actions, Hugging Face model repository and Gradio Space
- **Date:** 2026-11-26 · **Status:** Accepted · **Implemented in:** `.github/workflows/ml-pipeline.yml`, `train.py`, `check_quality.py`, `scripts/fetch_data.py`, `space/`, `docs/model_card.md`
- **Decision:** Follow the pipeline of the course (W8-W10) instead of the FastAPI + Streamlit + Docker stack of the project plan: on every push, data tests, `train.py`, model tests and the quality gate (D-032); on a `v*` tag, a GitHub release, the model on the Hugging Face Hub with the same tag, and the Gradio Space updated to load exactly that tag ("one tag, one version everywhere"). The dashboard of the plan is a tab of the Space (Evidence); the patient track of the plan (LLM guidance) is left out (team decision, 2026-11-26).
- **Data in the pipeline:** the CSV files stay out of the public repository; `scripts/fetch_data.py` downloads the UCI zip and checks the SHA-256 of both files against the copies used for every number (identical on 2026-11-26). `tests/test_data.py` also asserts the split fingerprints, and `tests/test_model.py` that `train.py` reproduces the test metrics of `03_final_model` to six decimals.
- **Serialization:** `joblib`, as in the course labs; the pipeline holds only scikit-learn and XGBoost objects, and the shared code the app needs (`features.py`, `data_prep.py`, `scoring.py`, `ibcs.py`) is copied next to `app.py` by the workflow. Library versions are pinned in `requirements-pipeline.txt` and `space/requirements.txt` to those that trained the model. Checked: the model trained under Python 3.13 loads and scores identically in Python 3.12 (the Space runtime of the course), with Gradio 6.32.0, and the app answers through `gradio_client`.
- **Display rule:** risks above 60% are shown as "over 60%". On test, 39 patients are above 60% (64% readmitted) and the last isotonic step gives 100% to 3 patients, of whom 1 was readmitted: a near-certainty the data cannot support.
- **Alternatives considered:** skops instead of joblib (safer loading, W5): possible, not needed while the model is loaded only from the team's own repository. ZeroGPU hardware (course lab): not needed for a tree model; CPU basic avoids its quota and account rules.
- **Update (2026-11-26):** the Space account offers only ZeroGPU on the free tier, so the Space runs on ZeroGPU. The app declares one `@spaces.GPU` function that is never called (the runtime requires one); the predictions run on CPU and use none of the daily GPU quota, so the live demo cannot run out of it. Space: `davidecorbo/diabetes-readmission-app`; model repository: `davidecorbo/diabetes-readmission-model`.
- **Update (2026-11-29), what would change our mind:** real patients' data would rule out a public Space: access control, an accountable owner, logging, skops serialization and a data-protection assessment would come first. A change of the ZeroGPU rules would move the Space to CPU basic, which the model already runs on. **Also:** the GitHub actions are now pinned to the full commit SHA of their release and the runner to `windows-2025`, so that no moving tag (`@v7`, `windows-latest`) can change the pipeline without a commit (course, W10).

## D-034 — One XGBoost thread, so that every machine builds the same model
- **Date:** 2026-11-26 · **Status:** Accepted · **Implemented in:** `src/final_model.py` (`build_pipeline`, `n_jobs=1`)
- **Problem:** The first GitHub pipeline run rebuilt the final model with a test PR-AUC of 0.2379, against 0.2390 in `03_final_model` on a 22-thread laptop, and `tests/test_model.py` stopped the pipeline. Same data, split, code and library versions: XGBoost's `hist` method adds its histogram sums in parallel, in an order that depends on the number of threads and on the CPU. On the laptop: 22 threads 0.23905, 4 threads 0.23898, 1 thread 0.23772; GitHub runner, 4 threads: 0.23786. The spread (about 0.001) is the size of the seed noise of D-032 (± 0.0011), so no conclusion changes, but two numbers for one recipe break the rule that every number presented is traced to one published model (course, W9).
- **Decision:** XGBoost runs on one thread in the final recipe, the only setting whose summation order does not depend on the machine. Nothing else changes: hyperparameters, calibration option B, capacity, baselines and gate thresholds are those of D-032.
- **Consequence:** `03_final_model` is re-run with the one-thread recipe; this scores the test set again with a model that differs only in the order of floating-point sums, and no choice depends on the new numbers (the gate is unchanged and was passed with a margin far larger than the gap). The results of the re-run replace those of the 22-thread run in the README, the model card, the app and the figures; the earlier Evidence entries are kept as written.
- **Alternatives considered:** Comparing the CI model with the notebook within a tolerance: rejected, the presented numbers would then not be those of the published model. Fixing 4 threads: rejected, it still depends on the CPU (laptop 0.23898 against runner 0.23786).
- **Evidence (2026-11-26), re-run with one thread** (`03_final_model`; `train.py` reproduces it to the last digit, `tests/test_model.py`):
  - Validation, 5 seeds: PR-AUC 0.2285 ± 0.0012. Rehearsal: A Brier 0.0967, slope 0.88; B Brier 0.0965, slope 0.99, High tier 9.95%; Brier A − B = +0.0002 → **B** (unchanged). Drivers: rankings correlate at least 0.951 between folds, 11 of 12 shared.
  - Test: PR-AUC **0.238**, ROC-AUC 0.674, precision / recall in the top 10% 0.285 / 0.255; **565 readmissions reached** with capacity for 10% (LACE 336, logistic regression 523, random 222): +229 over LACE. Calibration: 11.5% estimated against 11.2% observed (+0.35 pp), slope 0.99, every decile within 1.8 pp. Tiers: High 9.8% of encounters, 28.8% readmitted, 25.2% of readmissions; High + Medium 30.3%, 19.3%, 52.1%.
  - Quality gate: passed on all four lines (0.238; +0.098 over LACE; 0.252; 0.35 pp).
  - Fairness (High-tier recall, groups ≥ 500): Caucasian 26%, AfricanAmerican 21%; age <50 34%, 50-59 27%, 60-69 22%, 70-79 25%, 80+ 21%; female 27%, male 23%; mean risk within 0.9 pp of the observed rate in each group.
  - Above 60% risk: 43 test patients, 58% readmitted; the top isotonic step (100%) holds 1 patient, not readmitted: the display rule of D-033 stands.
  - These numbers are the ones of the published model and replace the 22-thread ones in the README, the model card, the app and the figures.
- **Update (2026-11-26), the cause is also the operating system:** with one thread the GitHub runner (Ubuntu) still gave a test PR-AUC of 0.23786204461417076, the same to the last digit as its earlier 4-thread run, against 0.23772240323663524 in the notebook. On Linux the thread count changes nothing; the gap comes from the Linux and Windows builds of XGBoost 3.4.1, which do not train bit-identical models from the same data and seed (the C++ standard libraries differ, e.g. in the random sampling behind `subsample` and `colsample_bytree`). One thread is still needed on Windows, where the thread count does change the model. **Change:** the pipeline runs on `windows-latest`, the operating system of the computer that ran `03_final_model`, so the published model is the one whose numbers are presented; the notebook is not re-run and the test set is not scored again. The statement "the same model on every machine" above holds for Windows machines only. The Space loads the published model on Linux for prediction only: scoring a fitted model gives the same risks up to the last decimals.

## D-035 — Monitoring plan for a deployed version
- **Date:** 2026-11-29 · **Status:** Proposed (plan, not implemented) · **Documented in:** `docs/model_card.md` (Monitoring)
- **Problem:** The quality gate (D-032) checks the model once, on past data. Once discharges are scored, nothing notices if the patients, the coding or the practice change (course, W9-W10: monitoring is a separate task).
- **Decision:** Each scored discharge is logged with its `encounter_id`, the model version (the tag of D-033), the risk and the tier; the outcome is joined when it is known (30 days after discharge, plus the recording delay). Every month, on the discharges of the month:
  - **Inputs** (known at once): population stability index (PSI) against the fitting rows for `number_inpatient`, discharge destination, admission source, age band and the share of missing values of `medical_specialty` and `payer_code`. PSI above 0.2 on any of them → check the data feed and the coding before trusting the scores.
  - **Scores** (known at once): share of discharges above the High and Medium cut-offs. Outside 7-13% for High (10% expected) for two months → the population moved; recompute the capacity cut-offs on recent scores.
  - **Calibration** (after the outcomes): observed `<30` rate (AC) against the mean estimated risk (FC), in pp, overall and for the fairness groups of D-028 with at least 500 discharges. Gap above 1 pp overall for two consecutive months (the gate line) → recalibrate the isotonic step on recent outcomes; above 2 pp in one group → review with the clinical owner.
  - **Ranking** (after the outcomes, per quarter): share of readmissions reached by the High tier and PR-AUC on the raw score. Below 0.20 (the gate lines) → retrain with recent data through the same pipeline and gate, and publish a new tag.
- **Owner:** a named clinical owner reviews the monthly page with the data team; the decision to recalibrate or retrain is theirs.
- **Presentation:** one IBCS page per month, periods on the horizontal axis, AC solid against FC hatched, the variance in pp.
- **Limits:** the dataset has no dates, so the plan cannot be back-tested on it (a pseudo-temporal split by `encounter_id` is only approximately chronological, D-026); thresholds other than the gate lines are conventions (PSI 0.2) to be set with the owner.

## D-036 — A fine-tuned language model as a challenger, recipe fixed before validation
- **Date:** 2026-11-28 · **Status:** Proposed · **Implemented in:** `src/llm.py`, `LA_Models/02_nemotron_finetuning.ipynb`, `LA_Models/Llama-Nemotron-4B-readmission/`
- **Decision:** Test `nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1` (4-bit, MLX, Apple M1 Pro), as published and with LoRA fine-tuning. Each discharge is the text of its `FEATURES`; the score is P("Yes") against P("No"). Scores are computed in float32 (in bfloat16 they come in coarse steps).
- **Data:** the training patients are cut by patient into fit / calibration (about 85 / 15%). The weights learn from fit (all readmissions plus as many other rows, because the trainer has no class weights); calibration fits the isotonic calibrator and the capacity cut-offs.
- **Recipe:** one configuration, not searched: LoRA on 16 layers, learning rate 1e-5, batch 4, one epoch, no early stopping (D-017). Three configurations were estimated at about 33 hours on this computer against about 20 for one.
- **Evaluation:** validation, after the calibrators are saved, against XGBoost, logistic regression and LACE, plus an XGBoost fitted on the same rows; random order and lift, 5-seed noise and fairness as in `03_final_model`, and a paired bootstrap by patient. Part of this reporting was added after the first look, on the same saved scores. The test set is not used (opened in D-032).
- **Limitations:** no hyperparameter of the language model was tuned, while XGBoost was, so a better configuration may exist; the pretrained weights may have seen this public dataset, which cannot be ruled out; XGBoost was chosen with the help of validation (D-019), which may favour it slightly. One training run, no k-fold: not tested with the 4-of-5 folds rule of D-015.
- **Results (validation, 19,727 rows, `<30` rate 0.114):** PR-AUC: XGBoost 0.226, logistic regression 0.210, XGBoost on the Nemotron rows 0.210, Nemotron fine-tuned 0.178, LACE 0.139, random 0.114, Nemotron original 0.111. Fine-tuned minus (95%, patient bootstrap): XGBoost -0.064 to -0.034; logistic regression -0.048 to -0.018; XGBoost on the same rows -0.044 to -0.019; LACE +0.029 to +0.049; original +0.056 to +0.078. XGBoost over 5 seeds: 0.2278 ± 0.0010. Calling 10% of the discharges reaches 390 readmissions against 539 with XGBoost.
- **Fairness (groups of at least 500 discharges):** the High tier of the fine-tuned model reaches fewer readmissions than that of XGBoost in every group, as it does overall, with the largest gap under 50 years (0.126 against 0.344).
- **Conclusion:** fine-tuning works, but XGBoost stays. The language model is not published to Hugging Face and not added to the app: it ranks worse, and the full model is several GB and needs a GPU to serve.
- **Distribution:** only the fine-tuned part (29 MB), its calibrator and the licences of the base model are committed to GitHub. The pipeline publishes `models/` and `space/` only, so it never publishes that folder.

## D-037 — TabPFN, a tabular foundation model, as challenger of the deployed XGBoost
- **Date:** 2026-12-01 · **Status:** Proposed (XGBoost stays deployed; TabPFN recorded as challenger) · **Notebook:** `DC_Models/04_tabpfn_colab` (run on Google Colab, NVIDIA L4 GPU)
- **Problem:** Could a pretrained tabular foundation model rank the discharges better than tuned XGBoost (D-019)? `02_model_exploration` had left TabPFN out (row limit, GPU, licence) as a possible last experiment. The second pretrained challenger after the language model of D-036: unlike it, TabPFN reads the table as numbers, not as text.
- **Experiment:** TabPFN-3.5 (Prior Labs, weights `tabpfn-v3.5-20260909`) on an L4 GPU (24 GB). Same cleaning and frozen split (fingerprints checked), ordinal preprocessing fitted on the context rows inside the `Pipeline` (D-014), categorical columns declared to TabPFN. The context is a sample of **training patients** (whole patients, `GroupShuffleSplit`) or the whole train; scored on validation only. The test patients are never read, so the reported test numbers do not change (D-015, D-032).
- **Evidence (validation, 19,727 discharges, 2,252 readmissions):**

  | Model | PR-AUC | ROC-AUC | Recall top 10% |
  |---|---:|---:|---:|
  | XGBoost, 9,876 training rows | 0.1833 | 0.6158 | 0.1905 |
  | TabPFN, the same 9,876 rows | 0.2178 | 0.6650 | 0.2247 |
  | TabPFN, 6 contexts of 10,000 rows, averaged | 0.2242 | 0.6756 | 0.2322 |
  | TabPFN, 19,865 rows | 0.2234 | 0.6711 | 0.2331 |
  | TabPFN, 39,907 rows | 0.2412 | 0.6789 | 0.2411 |
  | **TabPFN, whole train (59,814 rows)** | **0.2443** | **0.6839** | 0.2469 |
  | Blend of ranks, XGBoost + TabPFN whole train | 0.2379 | 0.6806 | **0.2496** |
  | Tuned XGBoost, whole train (5 seeds, Linux build) | 0.2271 ± 0.0008 | 0.6705 | 0.2367 |

  - With the same rows TabPFN beats XGBoost by 0.035 PR-AUC; the size of one context matters more than averaging several small ones.
  - With the whole train as context: +0.017 PR-AUC, +0.013 ROC-AUC, +0.010 recall in the top 10% (about 23 more of the 2,252 readmissions in the High tier). Its Brier score (0.095, uncalibrated) is below the base-rate constant (0.101).
  - **Uncertainty.** A patient bootstrap of the XGBoost validation predictions (1,000 resamples of 13,998 patients) gives a standard error of 0.012 for PR-AUC, 0.007 for ROC-AUC and 0.010 for the recall in the top 10% (D-020, option a). The paired difference has a smaller error, but needs both models' predictions, which were not kept from this run: the gain is between one and three standard errors depending on the correlation of the two models. Eight variants were compared on the same validation set, so the best one is optimistic.
  - **Cost.** Scoring validation with the whole train as context took 57 minutes on the L4 (about 0.17 s per discharge); TabPFN does not run at this size on a CPU. The 20,000- and 40,000-row contexts took 3 and 29 minutes.
- **Decision (proposed):** Tuned XGBoost stays the deployed model; TabPFN-3.5 with the whole train as context is the **challenger**, reported in the slides. Reasons: (1) the test set was opened once for the final model (D-031, D-032): a swap would need its own calibration, capacity cut-offs and explanations rehearsed on validation, and a rule written before a second look at the test; (2) serving: the 2,000-row worklist of the app would take about 6 minutes on a GPU, against under a second for XGBoost on a CPU; (3) the app's per-patient reasons are exact TreeSHAP values (D-029), which TabPFN does not have; (4) the weights are free for non-commercial use only and need a Prior Labs key, and the pipeline of D-033 runs on a CPU runner.
- **What would change our mind:** a paired patient bootstrap whose 95% interval for the PR-AUC gain excludes 0, confirmed by a second run with another context seed; then the calibration rehearsal of D-022 on TabPFN, and a deployment that can afford a GPU per scoring run.
- **Next steps:** keep `tabpfn_validation_predictions.csv` of the next run and compute the paired bootstrap; try more estimators in TabPFN's internal ensemble.
- **Update (2026-12-01), paired bootstrap:** a second run on Colab (L4) saved the validation predictions (`DC_Models/tabpfn_validation_predictions.csv`) and reproduced every number above. Paired patient bootstrap, method of D-036 (1,000 resamples of the 13,998 patients, same draws for every model, 95% percentile interval), in `04_tabpfn_colab` (Stage 7):

  | Difference on validation | PR-AUC | ROC-AUC | Recall top 10% |
  |---|---:|---:|---:|
  | TabPFN (whole train) minus XGBoost | +0.018 (+0.010 to +0.025) | +0.013 (+0.008 to +0.019) | +0.010 (-0.003 to +0.019) |
  | Blend minus XGBoost | +0.012 (+0.008 to +0.015) | +0.010 (+0.008 to +0.013) | +0.013 (+0.004 to +0.020) |
  | TabPFN minus blend | +0.006 (+0.002 to +0.011) | +0.003 (+0.001 to +0.006) | -0.003 (-0.011 to +0.004) |
  | TabPFN minus XGBoost, same 9,876 rows | +0.035 (+0.023 to +0.047) | +0.049 (+0.041 to +0.059) | +0.034 (+0.019 to +0.051) |

  The ranking gain of TabPFN is real on validation (every resample positive in PR-AUC and ROC-AUC); in the High tier it reaches 556 of the 2,252 readmissions against 533, a gain whose interval still includes 0, while the blend reaches 562 with an interval above 0. The paired error of the PR-AUC difference is 0.004, against 0.011 for one model. The interval of the best of the eight variants compared on this set remains optimistic. The condition of "what would change our mind" on the gain is met; the deployment reasons (GPU cost per prediction, no exact per-patient reasons, non-commercial weights, a second look at the test) are not. **XGBoost stays deployed; TabPFN is a challenger with a proven gain on validation**, and the next step would be the calibration rehearsal (D-022) and a pre-registered rule for the test.

## D-038 — Feature selection by the consensus of four methods, inside the pipeline
- **Date:** 2026-12-01 · **Status:** Proposed · **Implemented in:** `src/selection.py`, `notebooks/04_feature_selection`, `src/final_model.py` (`USE_FEATURE_SELECTION`), `train.py`, `.github/workflows/ml-pipeline.yml`
- **Question:** which of the 37 features are irrelevant? Until now no feature was selected with the target: only fixed rules (D-006, D-007) and rare-level grouping (D-009).
- **Method (course slides, 09 Feature Selection), thresholds written before any result was seen:** four methods vote for each variable: effect size against the target (filter, at least 0.02), L1 logistic regression (embedded, C = 0.01, weight not 0), recursive elimination (wrapper, the 20 survivors) and random forest importance (embedded, the 20 most important). 4 votes include, 3 votes are tested, 2 or fewer exclude; of two variables with |Spearman| or Cramér's V of at least 0.8 the weaker goes (none reaches it). Left out: Pearson, Kendall, p-values, Forward, Stepwise, Exhaustive, Ridge (reasons in the notebook).
- **Leakage rules:** the notebook uses the training rows only (validation and test deleted after the fingerprints are checked); every method is run again inside each fold of a grouped CV and scored on the patients left out; `SelectedPreprocessor` makes the same vote inside every fit of the pipeline (D-014), so the selection of a fold never sees its scored rows.
- **Evidence (2026-12-01, grouped CV of the 59,814 training rows, 5 folds; all 37 features PR-AUC 0.2239):** each method alone is within noise (fold spread 0.010, seed noise 0.001): filter 21 features 0.2243, L1 22 features 0.2250, RFE 20 features 0.2219 (the only one lower, it drops `number_emergency`, `time_in_hospital` and `num_lab_procedures`), forest 20 features 0.2259. Consensus: 12 variables with 4 votes (0.2235), 20 with 3 or more (0.2241, +0.0002 in 2 of 5 folds), 17 with 2 or fewer. Ten variables are dropped by all four methods: `race`, `change` and the eight rare diabetes drugs.
- **Decision (proposed):** the model keeps the variables with at least 3 votes (20 of 37). The rule written beforehand (a 3-vote variable stays only with +0.002 PR-AUC in 4 of 5 folds) would have kept only the 12; the 20 are a judgement: dropping the 8 as well costs 0.007 ROC-AUC for no PR-AUC. Dropped: `race`, `gender`, `change`, `admission_type_desc`, `max_glu_serum`, `number_outpatient`, `n_meds_active`, `n_meds_changed` and nine diabetes drugs other than `insulin` and `metformin`.
- **In the code:** one switch, `USE_FEATURE_SELECTION` in `src/final_model.py`; `False` builds the model exactly as before. The app and `train.py` keep taking the 37 columns. The pickled model now needs `selection.py` and `preprocessing.py` next to `app.py`: the workflow copies them. `contributions()` gives 0 to a variable the model does not use. `models/config.json` gains `model_features`.
- **Not done, on purpose:** `train.py`, `03_final_model` and the test set were not run for this decision; the validation set was not opened. The XGBoost parameters, tuned with 37 variables, are not tuned again.
- **To do before this model is published (on a Windows machine, like D-034):** (1) run `DC_Models/03_final_model` (Run All): Stage 2 gives the 5-seed validation PR-AUC to compare with 0.2285 ± 0.0012 (D-034); **adopt only if it is not more than 0.005 lower** (proposed rule); Stage 7 scores the test set again with the new model, as D-034 did, with this rule written first. The notebook takes about 25 minutes longer, because the selection is repeated in every fit. (2) Commit the new `reports/final_test_metrics.json`, figures and experiment log: `tests/test_model.py::test_same_numbers_as_the_notebook` fails until then. (3) Run the workflow by hand on this branch (`workflow_dispatch`: it trains, tests and checks the gate, and publishes nothing without a `v*` tag). (4) Update the numbers in the README, the model card and the data dictionary (the 17 variables become "not used by the model"). (5) Tag only then. If the model is worse or the gate fails, set `USE_FEATURE_SELECTION = False`.
- **Limits:** the CV scores each variant as a set, not each variable alone; five variables are chosen in only some folds (`num_procedures` 1 of 5, `n_meds_changed`, `admission_type_desc`, `metformin` 2, `n_meds_active` 3); the 20-variable model has a slightly lower recall in the top 10% (0.233 against 0.239) and ROC-AUC (0.666 against 0.668) in the CV. XGBoost already ignores useless features, so the expected gain is a simpler model and a fit about 30% faster, not a better score.

## D-039 — A new 70/15/15 split and a blind re-run of the model selection, with and without the feature selection
- **Date:** 2026-12-03 · **Status:** Proposed (protocol fixed before any result on the new split) · **Implemented in:** `src/features.py` (`split_stratified_by_patient`, `SPLIT_V2_*`), `src/search.py`, `src/selection.py` (`kind="none"`, ordinal categories by dtype, `cache`), `src/evaluation.py` (`grouped_cv_scores`, `paired_patient_bootstrap`), `DC_Models/05_feature_selection_v2`, `06_model_exploration_v2`, `07_final_model_v2`
- **Problem:** the test set of D-010 was opened twice (D-031, D-032). Measuring the feature selection of D-038 on it would be a third look, with a decision (switch on or off) taken on the test. The team also wants the split the course recommends when data is plentiful: 70% train, 15% validation, 15% test, stratified on the target (slides "08 Evaluation", pp. 41-42).
- **Decision:** a new split, and the whole model selection run again on it as if no test had ever been opened: the feature selection, the choice of the model family, the hyperparameters, the calibration option and the capacity cut-offs are learned again from the new training and validation rows. The new test set is opened once, at the end, for a recipe frozen in a commit beforehand.
- **Split:** `split_stratified_by_patient(df, seed=2026)`: `StratifiedGroupKFold(20, shuffle=True)` on `patient_nbr` with the target as label; 3 blocks to test, 3 to validation, 14 to train. Grouped (no patient in two sets, asserted) and stratified, which `GroupShuffleSplit` is not. 69,537 / 14,904 / 14,902 encounters of 48,966 / 10,540 / 10,484 patients; `<30` rate of the training rows 11.39%. Fingerprints `c777804ad82c` / `c29157a6a96a` / `30cfe90f8af5` (`SPLIT_V2_FINGERPRINTS`, checked in `tests/test_data.py`). The seed was fixed before any model was fitted on this split. The 60/20/20 split stays in `split_by_patient` for the notebooks that document it (01-04).
- **What stays fixed** (domain rules or decisions not learned from the target of these rows): the cleaning (D-001 to D-009), the target (D-011), the metrics (D-016, PR-AUC first), the no-random-internal-split rule (D-017), the calibration rule of D-032 (lower validation Brier, B on a tie under 0.001), the capacity shares (10% / 30%) and the four lines of the quality gate.
- **Protocol, in order (each step reads only the rows named):**
  1. `05_feature_selection_v2`, **training rows only** (validation and test deleted after the fingerprints): the voting table of D-038 on the new training rows and its stability across the 5 grouped folds. Descriptive: it decides nothing.
  2. `06_model_exploration_v2`, **Phase A, all 37 features:** every family of `02_model_exploration` (logistic regression baseline, gradient boosting baseline and tuned, elastic net, EBM, random forest, extra trees, XGBoost, LightGBM, CatBoost, XGBoost AFT, Keras MLP, soft-voting ensemble of the best model of the three best families), with the same first versions, search spaces and numbers of combinations (`src/search.py`), tuned by `RandomizedSearchCV(scoring="average_precision")` on `StratifiedGroupKFold(5, shuffle=True, random_state=42)` of the training rows with `groups=patient_nbr`, refitted on the training rows and scored on validation.
  3. **Choice of the family.** The 3 best models on validation, tuned XGBoost (the deployed family) and the logistic regression baseline are scored fold by fold on train + validation (5 grouped folds, the test closed). Tuned XGBoost stays the family unless another model beats it in at least 4 of the 5 folds **and** by at least 0.005 mean PR-AUC (the rule of D-015 and D-019); if several do, the one with the highest mean. The 5-seed check of 02 is repeated for the same models.
  4. **Phase B, with the feature selection:** the chosen family, and the other single models of the shortlist, are searched again with `SelectedPreprocessor` as the `prep` step and `min_votes` in {3, 4} added to the search space, same number of combinations (2 for an untuned family). An ensemble's selection arm is the ensemble of its members' selection arms.
  5. **Choice of the features** (rule agreed by the team before any result): for the chosen family, both arms are refitted on the training rows with 5 seeds and scored on validation, and a paired patient bootstrap (1,000 resamples of whole patients, seed 42, `paired_patient_bootstrap`) compares their seed-42 predictions. **The selection is adopted if it is not inferior:** the 95% interval of PR-AUC(selection) − PR-AUC(all 37) has its lower end above −0.005 **and** the 5-seed mean difference is above −0.005. Same performance with fewer variables is a gain (a simpler model, slides "08", pp. 48-49). Otherwise all 37 features stay.
  6. `07_final_model_v2`, **validation, test closed:** 5 seeds, LACE and logistic regression baselines, calibration rehearsal A against B with the rule of D-032, capacity tiers. The recipe (family, parameters, `USE_FEATURE_SELECTION`, `MIN_VOTES`, `PRIMARY`, split) is written in `src/final_model.py` and committed; that commit is recorded here before the test is opened, and the notebook refuses to open the test otherwise.
  7. **The test set, once:** the frozen recipe is fitted on train + validation (84,441 encounters) and scored on the 14,902 test encounters, with the LACE and logistic regression baselines and the other feature arm, reported for information only: nothing is chosen after the test. The quality gate of D-032 decides whether it is published; if it fails, the model is not tuned to pass it and the deployed v1 model stays.
- **Not compared:** the deployed model of D-032 on the new test set. It was fitted on train + validation of the old split, which hold about 85% of the new test patients, so its score would be inflated. The two recipes are compared, both refitted from scratch on the new rows. TabPFN (D-037) and the language model (D-036) need a GPU and are not part of this run; they can be scored on the new validation set later, as challengers.
- **Leakage controls:** the steps 1-2 delete the test set right after the fingerprints are checked; every search, CV and selection is refitted inside each grouped fold (D-014); the memoised votes are keyed on the rows themselves, so a fold never reads another fold's vote; no target of the test set is read before step 7 (the validation target is used only to score the comparisons of steps 2-6).
- **Limits:** the team has seen the old validation and test results, and the cleaning, the feature engineering, the search spaces and the gate thresholds were written with them; those rows are now partly in the new test set. The new estimate is honest for the recipe, but not perfectly blind (as D-031 said of the old split). The new test set is smaller (14,902 encounters against 19,802), so its interval is wider; it is reported with a patient bootstrap.
- **Evidence (2026-12-03), step 1** (`05_feature_selection_v2`, training rows only): the vote on the 69,537 training rows gives 11 variables with 4 votes, 18 with 3 or more, 19 with 2 or fewer. Across the 5 grouped folds the 4-vote set has 10 to 13 variables and the 3-vote set 18 or 19; seven variables are kept in some folds only (`age_band_order`, `num_procedures`, `n_visits_last_year`, `race`, `admission_source_desc`, `A1Cresult`, `metformin`). One vote takes about 75 seconds.
- **Evidence (2026-12-03), steps 2-5** (`06_model_exploration_v2`, protocol and notebook committed before the run, `0f88c02` and `ed0aef7`; log `reports/experiments-readmission-dc-v2.csv`, recipe `reports/model_selection_v2.json`):
  - **Phase A, validation PR-AUC** (base rate 0.114): ensemble (XGBoost AFT + CatBoost + Keras) 0.2388, XGBoost AFT 0.2385, CatBoost 0.2382, XGBoost 0.2366, gradient boosting baseline 0.2358, tuned 0.2353, LightGBM 0.2339, Keras 0.2269, random forest 0.2248, elastic net 0.2180, extra trees 0.2179, EBM 0.2178, logistic regression 0.2174. The XGBoost search drew the same combinations as in 02 (same space and seed) and its best is again the combination of `FINAL_PARAMS_V1`.
  - **Choice of the family:** fold by fold on train + validation, XGBoost 0.230 ± 0.009; the ensemble beats it in 3 of 5 folds by +0.0003, CatBoost in 2 (−0.0009), AFT in 1 (−0.0023), the logistic regression in none (−0.0187). No model meets the rule: **XGBoost stays.** Over 5 seeds on validation, XGBoost 0.2371 ± 0.0004, ensemble 0.2374, AFT 0.2372, CatBoost 0.2351.
  - **Phase B, with the selection** (`min_votes` searched): XGBoost 0.2414 on validation (`min_votes` 3, 18 variables), CatBoost 0.2345 and AFT 0.2318 (both `min_votes` 4, 11 variables).
  - **Choice of the features (XGBoost):** 5 seeds, selection 0.2419 ± 0.0009 against all 37 features 0.2371 ± 0.0004, mean difference +0.0048. Paired patient bootstrap: PR-AUC +0.0048 (−0.0024 to +0.0137), ROC-AUC +0.0026 (−0.0021 to +0.0076), recall in the top 10% +0.0118 (−0.0018 to +0.0216). Lower end −0.0024 > −0.005 and mean > −0.005: **the selection is adopted**: XGBoost on 18 of the 37 variables, voted again inside every fit. The intervals include 0, so the selection is not shown to be better, only not worse. The two arms also differ in their hyperparameters (each was searched on its own: the selection arm has shallower trees, `max_depth` 4, and `scale_pos_weight` 1.42 instead of 4.52), so the difference is that of the two recipes, not of the variables alone.
  - **Recipe frozen** in `src/final_model.py` (`FINAL_PARAMS`, `USE_FEATURE_SELECTION = True`, `MIN_VOTES = 3`, `split()`; the v1 values kept as `FINAL_PARAMS_V1`), commit `1d76e5d`, with `PRIMARY` still undeclared.
- **Evidence (2026-12-03), step 6, rehearsal on validation, test closed** (`07_final_model_v2`, Stages 2-6, run with `PRIMARY = None`, so Stage 7 stopped at its guard):
  - The frozen recipe on one thread (D-034), 5 seeds: validation PR-AUC 0.2412 ± 0.0008 (0.2401..0.2421), ROC-AUC 0.681, recall in the top 10% 0.250; 18 of 37 variables on the training rows. Baselines on validation: XGBoost on all 37 features 0.2383, logistic regression 0.2174, LACE 0.1455, random 0.1139.
  - Calibration: A Brier 0.0957, mean risk 11.28% against 11.39% observed, slope 1.01, High tier 9.9%; **B** Brier 0.0955, 11.31%, slope 1.07, High tier 9.6%. A − B = +0.00023 → **`PRIMARY = "B"`** (lower Brier; under 0.001, so B by the tie rule as well).
  - Drivers (TreeSHAP, 5 grouped folds of train): `number_inpatient` and the discharge destination lead in every fold; 9 of the 12 largest are the same in every fold; rank correlation between folds at least 0.81 (lower than v1's 0.96, because `age_band_order` is dropped by the vote in 2 of the 5 folds).
  - Fairness on validation: High-tier recall 0.23 (Caucasian) and 0.30 (African American); by age from 0.19 (80+) to 0.33 (50-59); 0.26 women, 0.23 men; mean risk within 0.5 pp of the observed rate for every group of at least 2,000 encounters.
  - `PRIMARY = "B"` declared in `src/final_model.py`; the commit that declares it is the last one before the test is opened.
- **Evidence (2026-12-03), step 7, the test set, opened once** (`07_final_model_v2`, Stage 7, run on commit `9361787`; numbers in `reports/final_test_metrics.json` and in the v2 experiment log). Model: option B fitted on train + validation (84,441 encounters); the vote kept 19 of 37 variables on these rows (`num_procedures` joins the 18 of the training rows). 14,902 test encounters of 10,484 patients, 1,698 readmissions (11.4%).
  - Ranking (raw score): PR-AUC **0.253** (95% patient bootstrap 0.229..0.281), ROC-AUC 0.687 (0.672..0.701), precision / recall in the top 10% 0.296 / 0.260 (0.240..0.281). Baselines on the same patients: logistic regression 0.227 / 0.676, LACE 0.145 / 0.580, random 0.114. Paired against LACE: +0.107 PR-AUC (+0.089..+0.128).
  - With capacity for 10% of the discharges (1,491 calls): **442 readmissions reached**, against 411 (logistic regression), 281 (LACE) and 170 expected at random: +161 over LACE.
  - Calibration: mean risk 11.47% against 11.39% observed (+0.07 pp), slope 1.06, Brier 0.095. Tiers (cut-offs from the out-of-fold reference): High 10.6% of encounters, observed rate 29.0% (mean risk 28.0%), 26.9% of the readmissions; High + Medium 30.0%, 53.4% of the readmissions.
  - **Quality gate: passed on all four lines** (PR-AUC 0.253 ≥ 0.20; +0.107 over LACE ≥ 0.01; High-tier recall 0.269 ≥ 0.20; calibration gap 0.07 pp ≤ 1 pp).
  - For information only (decided before, nothing chosen after): XGBoost on all 37 features, same rows, PR-AUC 0.249; paired difference of the final model +0.004 (−0.002..+0.009), ROC-AUC +0.001 (−0.003..+0.005), recall in the top 10% +0.007 (−0.005..+0.018). The test agrees with validation: the selection costs nothing and uses half the variables.
  - Fairness on test: High-tier recall 0.27 (Caucasian), 0.29 (African American); by age from 0.18 (80+) to 0.41 (under 50); 0.25 women, 0.29 men; mean risk within 0.7 pp of the observed rate for every group of at least 2,000 encounters. The 80+ group is reached least, as in v1.
  - The v1 numbers (test PR-AUC 0.238, D-032) were measured on other patients and other rows, so the two are not a like-for-like comparison; the honest summary of v2 is "about 0.25, interval 0.23 to 0.28".
- **Evidence (2026-12-03), after the decision, information only: repeated grouped CV of the v1 and v2 recipes** (`DC_Models/08_repeated_cv_v1_vs_v2`, notebook committed before the run, `cb419db`; folds in `reports/repeated_cv_v1_vs_v2.csv`). The test set showed v2 ahead of the v1 recipe refitted on the same rows by 12 readmissions (442 against 430), one sample of patients. To see whether that holds, both frozen recipes (v1: `FINAL_PARAMS_V1` on all 37 features; v2: `build_pipeline()`), each on one thread, were scored on train + validation only (84,441 encounters, the test deleted) with 5 repetitions of a grouped, stratified 5-fold CV: 25 paired comparisons. Interval: corrected repeated k-fold t-test (Nadeau and Bengio 2003).

  | v2 − v1 | Mean difference | Folds v2 ahead (of 25) | Corrected 95% interval |
  |---|---:|---:|---|
  | PR-AUC | +0.0013 | 17 | −0.0015 to +0.0040 |
  | ROC-AUC | +0.0018 | 21 | −0.0005 to +0.0041 |
  | Recall in the top 10% | +0.0002 | 11 (2 tied) | −0.0049 to +0.0053 |
  | Readmissions reached, scaled to the test set (1,491 calls) | +0.4 | 11 (2 tied) | −8 to +9 |

  Means: v1 PR-AUC 0.2283 ± 0.0080, v2 0.2295 ± 0.0083. **The two recipes are equivalent**: the +12 of the test set was mostly the luck of that sample. This confirms the reading of step 5 (not inferior, not shown better): what v2 gains is a model on 19 variables instead of 37 with the same ranking. No decision changes.
- **Update (2026-12-03), status Accepted:** the recipe passed the gate on a test set opened once; it replaces the v1 model of D-032 in `train.py` and the pipeline of D-033. D-038 is accepted through this entry.

## D-040 — Comparison with the study that published the dataset (Strack et al. 2014)
- **Date:** 2026-12-03 · **Status:** Accepted (information only: no recipe, split or test result changes) · **Reference:** `docs/BioMed Research International - 2014 - Strack - Impact of HbA1c Measurement on Hospital Readmission Rates  Analysis of 70.pdf`
- **Question:** the authors of the dataset made several choices that differ from ours (they removed `payer_code`, kept one encounter per patient, built their study around HbA1c, which our feature selection leaves out). Are our choices still right, and are their results better or worse than ours?
- **What the study does:** an *explanatory* question, "is measuring HbA1c associated with fewer readmissions, after adjusting for the other variables?". Population: the first encounter of each patient, with death and hospice discharges removed: 69,984 encounters, 9.2% readmitted in under 30 days. Method: one multivariable logistic regression, built in four steps (core model, + HbA1c, + pairwise interactions), judged by p-values at 0.01, in R. HbA1c is one variable of 4 levels that combines the test with the change of medication (not measured; normal; above 8% with a change; above 8% without one).
- **Its results:** HbA1c was measured in 18.4% of the encounters; measured patients were readmitted less often (8.7% against 9.4%, P = 0.007); in the final model the association depends on the primary diagnosis (HbA1c × diagnosis interaction): it holds for a primary diagnosis of diabetes, not for circulatory diseases (3-degree-of-freedom test P < 0.001). **The study reports no PR-AUC, ROC-AUC, accuracy or any score on held-out patients**: it has no train/test split, because it does not predict.
- **Its results cannot be scored against ours.** Even with a score, the populations differ (9.2% first-encounter rate against our 11.4% on all encounters), and PR-AUC depends on the base rate. Accuracy would be meaningless on both (flagging nobody gives 90.8% on theirs, 88.6% on our test set). The closest like-for-like point is the method: on our test set, a logistic regression scores PR-AUC 0.227 and ROC-AUC 0.676; our XGBoost scores 0.253 and 0.687 (D-039).
- **Choices compared:**

  | Topic | Strack et al. 2014 | This project | Why ours differs |
  |---|---|---|---|
  | Question | Association of HbA1c testing with readmission | Ranking of discharges for follow-up at a capacity | Explanatory study against a prediction tool (course brief) |
  | Encounters | First per patient (69,984) | All encounters (99,343), split by patient (D-010, D-039) | Independence is needed for p-values; for prediction, grouped splits remove the leakage and keep 42% more rows (first encounters only cost 0.011 PR-AUC, D-010) |
  | Death and hospice | Removed | Removed (D-004, D-005) | Same choice |
  | `weight` | Removed (97% missing) | Removed (D-006) | Same choice |
  | `payer_code` | Removed: many missing values, judged not relevant | Kept, missing = "Unknown" (D-008) | Gets 4 of 4 votes in the feature selection (D-039); the missing value itself carries information (training rows: 11.7% readmitted when unknown, 11.2% when recorded) |
  | `medical_specialty` | Kept, missing = "missing" | Kept, missing = "Unknown", rare levels grouped in the pipeline (D-008, D-009) | Same idea |
  | Imputation | None | None: no KNN, MICE or model-based imputation; the 8 count columns have no missing values | An invented specialty or payer would erase the information that it was not recorded |
  | Age | 3 bands (under 30, 30-60, over 60) | The 10 bands as an order, 0 to 9 | Boosting finds its own cut points |
  | Diagnoses | 9 ICD-9 groups for the primary diagnosis | The same groups for all three diagnoses (`diag_*_group`) | Same grouping |
  | Variable choice | Clinical experts, then p-values | Vote of four methods inside every fit (D-038) | Chosen on held-out ranking, not on significance |

  The study's text and its Table 1 disagree on two numbers (`payer_code` 40% or 52% missing; `medical_specialty` 47% or 53%) and on the number of hospitals (130 or 54); our counts on the raw file are 39.6% and 49.1% (D-001), in line with its text.
- **Why HbA1c is not in the model.** In the vote of D-039 `A1Cresult` gets 2 of 4 votes on the training rows: effect size 0.0173 against the 0.02 threshold (in the v1 vote of D-038 it was 0.0243, with 3 votes), L1 weight 0.053 (yes), kept by the recursive elimination (yes), forest importance 0.008, outside the 20 most important (no); it is kept with 3 or more votes in 1 of the 5 grouped folds. The study's finding is reproduced on our training rows: with a primary diagnosis of diabetes, 15.3% of the untested and 9.9% of the tested encounters are readmitted; for respiratory diseases 10.6% and 7.4%; for circulatory diseases 11.6% and 11.3%. The association is real, but it concerns mostly the patients admitted for diabetes (8.9% of the training encounters; HbA1c measured in 17.0%), so it adds little to the ranking of all discharges: a variable can be significant in a model of 70,000 rows and still not change the order of the patients.
- **Evidence (2026-12-03), dry run on validation, test closed** (information only, script not committed): the frozen v2 recipe, the same recipe with `A1Cresult` always kept after the vote, and the same with Strack's interaction added as one categorical column (HbA1c tested yes/no × `diag_1_group`), each fitted on the 69,537 training rows with the seeds of `07_final_model_v2` (42, 0, 1, 2, 3) and scored on the 14,904 validation rows:

  | Variant | Variables | Validation PR-AUC (5 seeds) | ROC-AUC | Recall top 10% |
  |---|---:|---:|---:|---:|
  | v2 recipe (as deployed) | 18 | 0.2412 ± 0.0008 | 0.6806 | 0.2502 |
  | + `A1Cresult` | 19 | 0.2415 ± 0.0008 | 0.6809 | 0.2530 |
  | + `A1Cresult` + HbA1c × primary diagnosis | 20 | 0.2403 ± 0.0011 | 0.6810 | 0.2524 |

  The first row reproduces step 6 of D-039 exactly. Adding HbA1c: +0.0004 mean PR-AUC (3 seeds up, 1 down, 1 equal), within the seed noise (± 0.0008); paired patient bootstrap of the seed-42 predictions 0.0000 (−0.0021 to +0.0021). Adding the interaction: −0.0009 (4 of 5 seeds down; bootstrap −0.0017, −0.0044 to +0.0010). **The vote was right to leave HbA1c out**, in line with the test (all 37 features, HbA1c included: PR-AUC 0.249; 19 features: 0.253). The recipe does not change: the test set has been opened, and nothing is chosen after it.
- **What we take from the study:** the dataset's definitions (D-001, D-011), the removal of death and hospice discharges, the diagnosis groups, and a reminder that our drivers (TreeSHAP) are associations, as its coefficients are. Its HbA1c × diagnosis interaction stays a research direction (D-024 (d)), now with a negative first result.

## Research directions

The entries below are **Open**: ideas to make the work more rigorous or to go beyond the project plan, ordered by expected value. Each one states how it would be done without leakage.

## D-020 — Statistical comparison of models with patient-level uncertainty
- **Date:** 2026-10-19 · **Status:** Open
- **Problem:** Differences of 0.002–0.005 PR-AUC between models are within the noise of one sample of patients, and the encounters of one patient are not independent.
- **Options:** (a) **Cluster bootstrap by patient** on the validation (and, once, the test) predictions: resample patients with replacement, recompute every metric and the **paired difference** between two models, report 95% intervals. (b) **Repeated grouped cross-validation** (e.g. 5 × 5 `StratifiedGroupKFold` with different seeds) with the **corrected resampled t-test** of Nadeau & Bengio (2003), which accounts for the overlap of the training sets. (c) For ROC-AUC, DeLong's test only with a cluster correction (Obuchowski 1997).
- **Expected impact:** Turns "the ensemble wins by 0.0024" into a statement with an interval; likely shows that most boosting libraries are statistically tied.

## D-021 — Nested grouped cross-validation
- **Date:** 2026-10-19 · **Status:** Open
- **Problem:** Selecting the model on the same data used to score it is optimistic (D-015, limitations).
- **Options:** An outer `StratifiedGroupKFold` on train + validation; inside each outer fold, the whole search and choice (D-015, steps 1–3) on the inner folds; the outer fold scores the *procedure*, not one model (Varma & Simon 2006; Cawley & Talbot 2010). Bayesian optimisation (e.g. Optuna, TPE) instead of random search, with the same grouped folds, to keep the cost acceptable.
- **Expected impact:** An unbiased estimate of the performance of the whole selection procedure, to compare with the single test score.

## D-022 — Calibration, decision curve and capacity tiers
- **Date:** 2026-10-19 · **Status:** Open (planned, Phase 2 of the project plan)
- **Options:** Calibrate the chosen pipeline on validation (`CalibratedClassifierCV(FrozenEstimator(...))`: isotonic, Platt/sigmoid; or Venn–Abers predictors, which give calibrated intervals). Assess with the calibration hierarchy of Van Calster et al. (2019): calibration-in-the-large, calibration slope and intercept, flexible reliability curves, plus the Brier score and its decomposition. **Decision curve analysis** (Vickers & Elkin 2006): net benefit against the threshold probability, compared with "follow up everyone" and "nobody". High / Medium / Low tiers set by capacity (top 10%, next 20%), with expected readmissions caught per tier and its patient-bootstrap interval.
- **Leakage rule:** Calibration and cut-offs learned on validation (or out-of-fold predictions), never on test.
- **Update (2026-10-20), status Proposed for calibration and tiers:** The calibrator and the cut-offs must also be learned **for the model that is scored**: the plan of `02` calibrated the train-only model on validation, while Stage 7 refitted an uncalibrated pipeline on train + validation (D-030). Two consistent options, implemented in `src/calibration.py` and Stage 6 of `DC_Models/02_model_exploration.ipynb`: **A, holdout**: model fitted on train, calibrator and cut-offs from its predictions on validation (`CalibratedClassifierCV(FrozenEstimator(...))`); **B, out of fold**: model refitted on train + validation, calibrator and cut-offs from its grouped out-of-fold predictions (`CalibratedClassifierCV(ensemble=False)`, folds cut by patient). Both are rehearsed with validation in the role of the test (A: 75 / 25 of the training patients; B: out of fold on train), then both are scored once on test (D-015). Isotonic calibration, tiers High = top 10%, High + Medium = top 30%. Rehearsal results: RESULTS_PLACEHOLDER
- **Update (2026-11-26):** the placeholder above was never filled: Stage 6 of `02_model_exploration` was not run. The rehearsal is done in `DC_Models/03_final_model` (results in D-032). **Fix before it ran:** isotonic calibration is a step function, so many encounters share one calibrated risk and a cut-off on the risk can flag much more than 10%. The cut-offs are now taken on the **raw score** of the model (same order, almost no ties): `return_raw=True`, `raw_scores()` and `tier_report(..., score=)` in `src/calibration.py`, with a unit test on tied risks. The risk shown to the user is still the calibrated one.
- **Update (2026-11-26), status Accepted for calibration and tiers:** option B, isotonic, tiers High = top 10% and Medium = next 20% (D-032, results there). The decision curve is still open.
- **Update (2026-11-29), what would change our mind:** for calibration, a gap above 1 pp between the mean estimated risk and the observed rate on new discharges for two consecutive months (D-035) means recalibrating on recent outcomes; for the tiers, a different follow-up capacity of the hospital changes the shares (10% / 20% are a capacity, `CAPACITY` in `src/final_model.py`), not the model.

## D-023 — Ranking objectives aligned with the follow-up capacity
- **Date:** 2026-10-19 · **Status:** Open
- **Problem:** The hospital uses the **order** of the patients at a fixed capacity, while the models minimise a log loss over all patients.
- **Options:** (a) Tune on the metric of use: `scoring` = precision or recall in the top 10% instead of PR-AUC. (b) Learning-to-rank objectives (XGBoost `rank:pairwise` / `rank:ndcg`, LightGBM `lambdarank`), with one query group per cross-validation fold or per admission period. (c) Cost-sensitive losses (focal loss for the network).
- **Expected impact:** Possibly a better top-10% precision at the same PR-AUC; scores then need calibration (D-022) to be read as risks.

## D-024 — Clinically grounded features and a LACE baseline
- **Date:** 2026-10-19 · **Status:** Open
- **Options:** (a) **LACE index** (van Walraven et al. 2010: Length of stay, Acuity of admission, Comorbidity, Emergency visits), a validated readmission score, computable row by row from `time_in_hospital`, `admission_type_id`, the diagnoses and `number_emergency`: a **clinical baseline** that every model must beat, and an argument for the report. (b) **Charlson / Elixhauser comorbidity** flags from the ICD-9 codes (coding algorithms of Quan et al. 2005), richer than the 9 Strack groups, limited by the 3 recorded diagnoses. (c) **HCUP CCS** categories as a finer, standard grouping of the diagnoses. (d) The interaction found by Strack et al. (2014): HbA1c measured × primary diagnosis.
- **Leakage rule:** All row-by-row, fixed mappings: safe in `clean()` before the split (decision log entry each).
- **Update (2026-11-26), option (a) implemented as a baseline, not as a feature:** `lace_score()` in `src/final_model.py`. L from `time_in_hospital`; A = 3 if the admission type is Emergency or the source is the Emergency Room; C from the Charlson index of the 3 diagnosis codes (Quan et al. 2005 conditions, coarsened to 3-digit ICD-9; complicated diabetes 250.4-250.7); E = `number_emergency` capped at 4 (the data counts the previous **year**, LACE asks for 6 months). `make_lace_model()` turns the score into a probability with a one-variable logistic regression fitted on the fitting rows, so the ranking is the LACE ranking. Validation: PR-AUC 0.139, ROC-AUC 0.567, recall in the top 10% 0.147 (tuned XGBoost: 0.228, 0.671, 0.239).

## D-025 — Using the three-level outcome
- **Date:** 2026-10-19 · **Status:** Open
- **Idea:** `>30` is a later readmission, closer to `<30` than `NO`. An **ordinal** model (cumulative link, or an ordinal boosting objective) or a **multi-task** network (P(<30) and P(any readmission)) could use it as an auxiliary signal; the score stays P(<30).
- **Leakage rule:** The raw `readmitted` column becomes an auxiliary *target* of the training rows only, never a feature (D-011).

## D-026 — Patient-history features from earlier encounters
- **Date:** 2026-10-19 · **Status:** Open (likely to be rejected)
- **Idea:** Number of the patient's earlier encounters in the dataset, earlier `<30` outcomes, time since the previous encounter.
- **Why it is risky:** `encounter_id` is not reliably chronological (D-004, limitations) and there are no dates; an earlier `<30` label is only known 30 days after that discharge, and it is often the current encounter itself. Computed on the whole file, these features read the future. The history known at discharge is already in `number_inpatient`, `number_emergency`, `number_outpatient`.
- **Only acceptable with:** features computed from strictly earlier encounters, and a pseudo-temporal validation (train on lower `encounter_id`, test on higher) as a robustness check.

## D-027 — Conformal prediction for risk with guarantees
- **Date:** 2026-10-19 · **Status:** Open
- **Idea:** Split conformal prediction on a calibration set of **patients** (grouped, so that exchangeability holds between patients) gives prediction sets with guaranteed coverage; **Mondrian** (group-conditional) conformal gives the guarantee within each `race` or `age` group. Conformal risk control could bound the share of readmissions missed by the High tier.
- **Expected impact:** A statement of uncertainty per patient ("this risk is uncertain"), useful for the clinicians' worklist and for the fairness audit.

## D-028 — Fairness audit
- **Date:** 2026-10-19 · **Status:** Open (planned, Phase 5 of the project plan)
- **Options:** By `race`, `age` band and `gender` (without the 3 `Unknown/Invalid` encounters, project brief), with patient-bootstrap intervals: PR-AUC; **calibration within groups**; **equal opportunity at the capacity cut-off** (share of each group's readmissions that reach the top 10%); share of each group in the High tier. Intersections (race × age) where the counts allow. State the trade-offs: calibration within groups and equal error rates cannot all hold when base rates differ (Kleinberg et al. 2016; Chouldechova 2017).
- **Leakage rule:** Group metrics on validation during development, on test once at the end.
- **Evidence (2026-11-26), baseline audit** (`03_final_model`, Stages 6-7; intervals by patient): calibration within groups holds: for every race, age and gender group with at least 500 test encounters the mean risk is within 1 pp of the observed rate (largest gap +0.8 pp, AfricanAmerican). Share of each group's readmissions reached by the High tier on test: Caucasian 26%, AfricanAmerican 22%; age <50 32%, 50-59 28%, 60-69 23%, 70-79 25%, 80+ 21%; female 27%, male 23% (all: 25%). The gap by age has the same sign on validation (34% under 50, 21% at 80+): older patients' readmissions are spread over more ordinary-looking risk profiles. On test alone the intervals overlap (under 50: 21..44%, 80+: 17..25%), so the age gap is a direction to watch, not a proven disparity. Groups under 500 encounters (Asian, Hispanic, Other, Unknown race) are too small to interpret. Not done: intersections, Mondrian conformal (D-027).

## D-029 — Explainability, robustness and data limits
- **Date:** 2026-10-19 · **Status:** Open
- **Evidence (2026-11-26), option (a):** TreeSHAP contributions computed natively by XGBoost (`contributions()` in `src/final_model.py`, checked to sum to the log-odds). On the 5 grouped folds of train the feature rankings correlate at least 0.958 and 11 of the 12 largest features are the same; `number_inpatient` and the discharge destination lead (29% of the total effect on test). The app shows the per-patient contributions as reasons; they are associations, not causes.
- **Options:** (a) **SHAP** values of the chosen model (global importance, per-patient reasons for the worklist, interaction values), checked for **stability across folds**, and compared with the shape functions of EBM: features that both rank high are the robust findings. (b) **Subgroup and shift robustness:** performance by admission source, admission type and payer, and on a pseudo-temporal split by `encounter_id`. (c) **Learning curves** (score against the number of training patients): if the curve is flat, more data of the same kind will not help, and the ceiling (~0.68 ROC-AUC) comes from the features. (d) **Label limits:** readmissions to hospitals outside the network are recorded as `NO`, so the negatives contain unobserved positives (a positive-unlabelled setting); and the model is correlational (project brief): it ranks risk, it does not say that follow-up prevents readmission.
