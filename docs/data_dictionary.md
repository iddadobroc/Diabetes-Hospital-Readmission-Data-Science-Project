# Data dictionary

Every column of `diabetic_data.csv` (UCI Diabetes 130-US hospitals, 1999-2008), what it
means, the values it can take, and what the project does with it. It extends the
dictionary of the course brief with the counts of the actual file and the decisions of
the [decision log](decision_log.md).

**How the counts were made.** On the raw file loaded with `load_raw()`
(`src/data_prep.py`): 101,766 encounters, 71,518 patients, 50 columns. `?` is read as
missing; `None` in `max_glu_serum` and `A1Cresult` is kept as a value ("test not
performed", D-001). The counts describe the inputs only: rates of readmission by value
are not given here, because outcome rates are looked at on the training rows only
(D-030); see `notebooks/03_eda_target`.

**One row = one encounter** (a hospital stay), not one patient: a patient can have
several rows. Every field describes the completed encounter, so it is known at
discharge, the moment the model is used.

**What the project does with each column** (column *Use* below):

| Use | Meaning |
|---|---|
| Feature | Given to the model as it is (after the cleaning of `clean()` / `prepare_features()`, `src/features.py`) |
| Feature, decoded | An ID code: the model reads its description (`*_desc` column), not the number (D-002, D-003) |
| Feature, grouped | The model reads a derived version (see [Derived features](#derived-features)) |
| Used in a derived feature | Not a feature itself, but counted in one |
| Dropped | Removed by the cleaning; the decision is cited |
| Identifier | Never a feature (D-012) |
| Target | The outcome to predict (D-011) |

Categorical features with many levels keep at most their 10 most frequent levels with at
least 100 training rows; the other levels, and levels never seen in training, go to one
"infrequent" level, learned inside the model pipeline (D-009, D-014). `gender` keeps all
its levels.

## Identifiers

| Column | Meaning | Values | Use |
|---|---|---|---|
| `encounter_id` | Unique ID of the encounter | 101,766 distinct integers | Identifier: the row key, shown in the worklist |
| `patient_nbr` | Unique ID of the patient; repeats when a patient has several encounters | 71,518 distinct integers | Identifier: groups the train / validation / test split and every cross-validation, so no patient is on both sides (D-010, D-017) |

## Demographics

| Column | Meaning | Values (count) | Missing | Use |
|---|---|---|---:|---|
| `race` | Race as recorded | Caucasian (76,099), AfricanAmerican (19,210), Hispanic (2,037), Other (1,506), Asian (641) | 2,273 (2.2%) | Feature; missing becomes `Unknown` (D-008). Also used in the fairness audit (D-028) |
| `gender` | Gender as recorded | Female (54,708), Male (47,055), Unknown/Invalid (3) | 0 | Feature; the 3 `Unknown/Invalid` stay as they are, never inferred (course brief) |
| `age` | Age band, in years: an interval, not an exact age | `[0-10)` (161), `[10-20)` (691), `[20-30)` (1,657), `[30-40)` (3,775), `[40-50)` (9,685), `[50-60)` (17,256), `[60-70)` (22,483), `[70-80)` (26,068), `[80-90)` (17,197), `[90-100)` (2,793) | 0 | Feature, grouped: `age_band_order` 0..9 (`[70-80)` → 7) |
| `weight` | Weight band in pounds | `[0-25)` (48), `[25-50)` (97), `[50-75)` (897), `[75-100)` (1,336), `[100-125)` (625), `[125-150)` (145), `[150-175)` (35), `[175-200)` (11), `>200` (3) | 98,569 (96.9%) | Dropped (D-006): almost always missing; bands are never cast to numbers |
| `payer_code` | Who paid for the stay, as a code. No lookup table is supplied, so the codes are kept as written; the common reading of `MC` is Medicare, of `MD` Medicaid, of `SP` self-pay, but this is not confirmed by the source | MC (32,439), HM (6,274), SP (5,007), BC (4,655), MD (3,532), CP (2,533), UN (2,448), CM (1,937), OG (1,033), PO (592), DM (549), CH (146), WC (135), OT (95), MP (79), SI (55), FR (1) | 40,256 (39.6%) | Feature; missing becomes `Unknown` (D-008) |

## Admission, stay and discharge

| Column | Meaning | Values | Missing | Use |
|---|---|---|---:|---|
| `admission_type_id` | How the patient was admitted, as a code | 8 codes, see [admission_type_id](#admission_type_id) | 0 | Feature, decoded (`admission_type_desc`) |
| `discharge_disposition_id` | Where the patient went at discharge, as a code | 26 of the 30 codes occur, see [discharge_disposition_id](#discharge_disposition_id) | 0 | Feature, decoded (`discharge_disposition_desc`). Codes of death or hospice remove the encounter (D-004, D-005) |
| `admission_source_id` | Where the patient came from, as a code | 17 of the 25 codes occur, see [admission_source_id](#admission_source_id) | 0 | Feature, decoded (`admission_source_desc`) |
| `time_in_hospital` | Length of stay, in days | Integer 1..14; median 4, mean 4.4 | 0 | Feature |
| `medical_specialty` | Specialty of the admitting physician, as a label | 72 labels. Most frequent: InternalMedicine (14,635), Emergency/Trauma (7,565), Family/GeneralPractice (7,440), Cardiology (5,352), Surgery-General (3,099), Nephrology (1,613), Orthopedics (1,400), Orthopedics-Reconstructive (1,233), Radiologist (1,140), Psychiatry (854) | 49,949 (49.1%) | Feature; missing becomes `Unknown` (D-008); rare labels grouped in the pipeline (D-009) |
| `num_lab_procedures` | Number of laboratory tests during the stay | Integer 1..132; median 44 | 0 | Feature |
| `num_procedures` | Number of non-laboratory procedures during the stay | Integer 0..6; median 1; 45.8% are 0 | 0 | Feature |
| `num_medications` | Number of distinct generic medications given during the stay (all drugs, not only diabetes drugs) | Integer 1..81; median 15 | 0 | Feature |
| `number_diagnoses` | Number of diagnoses entered for the encounter | Integer 1..16; median 8; 99.9% of encounters have at most 9 | 0 | Feature |

## Use of the hospital in the year before the encounter

| Column | Meaning | Values | Missing | Use |
|---|---|---|---:|---|
| `number_outpatient` | Outpatient visits in the previous year | Integer 0..42; 83.6% are 0 | 0 | Feature; also summed in `n_visits_last_year` |
| `number_emergency` | Emergency visits in the previous year | Integer 0..76; 88.8% are 0 | 0 | Feature; also summed in `n_visits_last_year`; the E of the LACE baseline (D-024) |
| `number_inpatient` | Inpatient stays in the previous year | Integer 0..21; 66.5% are 0 | 0 | Feature; the strongest driver of the model (D-029) |

## Diagnoses

ICD-9 codes as strings. Mostly three digits (`428`), with decimal diabetes codes
(`250.83`), `V` codes (supplementary factors, e.g. `V57` rehabilitation) and `E` codes
(external causes of injury). The raw string is kept; the model reads the group.

| Column | Meaning | Values | Missing | Use |
|---|---|---|---:|---|
| `diag_1` | Primary diagnosis: the main reason for the stay | 716 distinct codes. Most frequent: 428 heart failure (6,862), 414 chronic ischaemic heart disease (6,581), 786 respiratory symptoms (4,016), 410 heart attack (3,614), 486 pneumonia (3,508) | 21 | Feature, grouped: `diag_1_group` |
| `diag_2` | Secondary diagnosis | 748 distinct codes. Most frequent: 276 fluid / electrolyte disorders (6,752), 428 (6,662), 250 diabetes (6,071), 427 heart rhythm disorders (5,036), 401 hypertension (3,736) | 358 | Feature, grouped: `diag_2_group` |
| `diag_3` | Additional secondary diagnosis | 789 distinct codes. Most frequent: 250 (11,555), 401 (8,289), 276 (5,175), 428 (4,577), 427 (3,955) | 1,423 | Feature, grouped: `diag_3_group` |

Diagnosis groups of Strack et al. (2014), used by the project (`icd9_group()`):

| Group | ICD-9 codes | `diag_1` | `diag_2` | `diag_3` |
|---|---|---:|---:|---:|
| Circulatory | 390-459, 785 | 30,437 | 31,881 | 30,306 |
| Respiratory | 460-519, 786 | 14,423 | 10,895 | 7,358 |
| Digestive | 520-579, 787 | 9,475 | 4,170 | 3,930 |
| Diabetes | 250 and 250.xx | 8,757 | 12,794 | 17,157 |
| Injury | 800-999 | 6,974 | 2,428 | 1,946 |
| Musculoskeletal | 710-739 | 4,957 | 1,764 | 1,915 |
| Genitourinary | 580-629, 788 | 5,117 | 8,376 | 6,680 |
| Neoplasms | 140-239 | 3,433 | 2,547 | 1,856 |
| Other | every other code, `V` and `E` codes | 18,172 | 26,553 | 29,195 |
| Missing | `?` (D-008) | 21 | 358 | 1,423 |

## Laboratory tests

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `max_glu_serum` | Result of the serum glucose test, in mg/dL | `None` = not measured (96,420), `Norm` = normal (2,597), `>200` (1,485), `>300` (1,264) | Feature. `None` is a real value, not missing (D-001) |
| `A1Cresult` | Result of the HbA1c test, the average blood sugar of the last 2-3 months, in % | `None` = not measured (84,748), `Norm` = below 7% (4,990), `>7` = between 7% and 8% (3,812), `>8` = above 8% (8,216) | Feature. `None` is a real value, not missing (D-001) |

## Diabetes medications

Each of the 23 drug columns uses the same coding:

| Value | Meaning |
|---|---|
| `No` | The drug was not prescribed |
| `Steady` | Prescribed, dose unchanged during the stay |
| `Up` | Prescribed, dose increased during the stay |
| `Down` | Prescribed, dose decreased during the stay |

Every drug also counts in `n_meds_active` (number of drugs not `No`) and
`n_meds_changed` (number of drugs `Up` or `Down`), computed **before** the rare drugs are
dropped.

| Column | Drug class | No | Steady | Up | Down | Use |
|---|---|---:|---:|---:|---:|---|
| `metformin` | Biguanide | 81,778 | 18,346 | 1,067 | 575 | Feature |
| `repaglinide` | Meglitinide | 100,227 | 1,384 | 110 | 45 | Feature |
| `nateglinide` | Meglitinide | 101,063 | 668 | 24 | 11 | Feature |
| `chlorpropamide` | Sulfonylurea (1st generation) | 101,680 | 79 | 6 | 1 | Dropped, rare (D-007) |
| `glimepiride` | Sulfonylurea | 96,575 | 4,670 | 327 | 194 | Feature |
| `acetohexamide` | Sulfonylurea (1st generation) | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |
| `glipizide` | Sulfonylurea | 89,080 | 11,356 | 770 | 560 | Feature |
| `glyburide` | Sulfonylurea | 91,116 | 9,274 | 812 | 564 | Feature |
| `tolbutamide` | Sulfonylurea (1st generation) | 101,743 | 23 | 0 | 0 | Dropped, rare (D-007) |
| `pioglitazone` | Thiazolidinedione | 94,438 | 6,976 | 234 | 118 | Feature |
| `rosiglitazone` | Thiazolidinedione | 95,401 | 6,100 | 178 | 87 | Feature |
| `acarbose` | Alpha-glucosidase inhibitor | 101,458 | 295 | 10 | 3 | Feature |
| `miglitol` | Alpha-glucosidase inhibitor | 101,728 | 31 | 2 | 5 | Dropped, rare (D-007) |
| `troglitazone` | Thiazolidinedione (withdrawn in 2000) | 101,763 | 3 | 0 | 0 | Dropped, rare (D-007) |
| `tolazamide` | Sulfonylurea (1st generation) | 101,727 | 38 | 1 | 0 | Dropped, rare (D-007) |
| `examide` | Header kept as in the source | 101,766 | 0 | 0 | 0 | Dropped, constant (D-006) |
| `citoglipton` | Header kept as in the source | 101,766 | 0 | 0 | 0 | Dropped, constant (D-006) |
| `insulin` | Insulin | 47,383 | 30,849 | 11,316 | 12,218 | Feature |
| `glyburide-metformin` | Combination | 101,060 | 692 | 8 | 6 | Feature |
| `glipizide-metformin` | Combination | 101,753 | 13 | 0 | 0 | Dropped, rare (D-007) |
| `glimepiride-pioglitazone` | Combination | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |
| `metformin-rosiglitazone` | Combination | 101,764 | 2 | 0 | 0 | Dropped, rare (D-007) |
| `metformin-pioglitazone` | Combination | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |

Summary columns:

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `change` | Whether any diabetes medication changed during the stay | `Ch` = changed (47,011), `No` (54,755) | Feature |
| `diabetesMed` | Whether any diabetes medication was prescribed | `Yes` (78,363), `No` (23,403) | Feature. If `change == "Ch"` then `diabetesMed == "Yes"`: a structural relationship, not an error |

## Outcome

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `readmitted` | Whether the patient came back as an inpatient, and when | `<30` = within 30 days (11,357, 11.2%), `>30` = after 30 days (35,545), `NO` = no recorded readmission (54,864) | Target: `readmitted_30 = 1` if `<30`, else 0 (D-011). Never a feature. Readmissions to hospitals outside the network are recorded as `NO` |

After removing the 2,423 encounters that end in death or hospice (D-004, D-005), the
modelling data has 99,343 encounters of 69,990 patients, with 11.4% `<30`.

## ID lookup tables

From `IDS_mapping.csv`: three tables stacked in one file, parsed by `load_mappings()`.
The descriptions are written as in the file. The counts are the encounters with that
code in `diabetic_data.csv`. In the `*_desc` columns, `NULL`, `Not Mapped`,
`Not Available` and `Unknown/Invalid` all become `Unknown` (D-003).

### admission_type_id

| Code | Description | Encounters |
|---:|---|---:|
| 1 | Emergency | 53,990 |
| 2 | Urgent | 18,480 |
| 3 | Elective | 18,869 |
| 4 | Newborn | 10 |
| 5 | Not Available → `Unknown` | 4,785 |
| 6 | NULL → `Unknown` | 5,291 |
| 7 | Trauma Center | 21 |
| 8 | Not Mapped → `Unknown` | 320 |

### discharge_disposition_id

Codes marked **removed** end in death (D-004) or hospice (D-005): no readmission can be
observed, so these 2,423 encounters are out of scope, in the model and in the app.

| Code | Description | Encounters |
|---:|---|---:|
| 1 | Discharged to home | 60,234 |
| 2 | Discharged/transferred to another short term hospital | 2,128 |
| 3 | Discharged/transferred to SNF (skilled nursing facility) | 13,954 |
| 4 | Discharged/transferred to ICF (intermediate care facility) | 815 |
| 5 | Discharged/transferred to another type of inpatient care institution | 1,184 |
| 6 | Discharged/transferred to home with home health service | 12,902 |
| 7 | Left AMA (against medical advice) | 623 |
| 8 | Discharged/transferred to home under care of Home IV provider | 108 |
| 9 | Admitted as an inpatient to this hospital | 21 |
| 10 | Neonate discharged to another hospital for neonatal aftercare | 6 |
| 11 | Expired — **removed** | 1,642 |
| 12 | Still patient or expected to return for outpatient services | 3 |
| 13 | Hospice / home — **removed** | 399 |
| 14 | Hospice / medical facility — **removed** | 372 |
| 15 | Discharged/transferred within this institution to Medicare approved swing bed | 63 |
| 16 | Discharged/transferred/referred another institution for outpatient services | 11 |
| 17 | Discharged/transferred/referred to this institution for outpatient services | 14 |
| 18 | NULL → `Unknown` | 3,691 |
| 19 | Expired at home. Medicaid only, hospice. — **removed** | 8 |
| 20 | Expired in a medical facility. Medicaid only, hospice. — **removed** | 2 |
| 21 | Expired, place unknown. Medicaid only, hospice. — **removed** | 0 |
| 22 | Discharged/transferred to another rehab fac including rehab units of a hospital | 1,993 |
| 23 | Discharged/transferred to a long term care hospital | 412 |
| 24 | Discharged/transferred to a nursing facility certified under Medicaid but not certified under Medicare | 48 |
| 25 | Not Mapped → `Unknown` | 989 |
| 26 | Unknown/Invalid → `Unknown` | 0 |
| 27 | Discharged/transferred to a federal health care facility | 5 |
| 28 | Discharged/transferred/referred to a psychiatric hospital of psychiatric distinct part unit of a hospital | 139 |
| 29 | Discharged/transferred to a Critical Access Hospital (CAH) | 0 |
| 30 | Discharged/transferred to another Type of Health Care Institution not Defined Elsewhere | 0 |

### admission_source_id

| Code | Description | Encounters |
|---:|---|---:|
| 1 | Physician Referral | 29,565 |
| 2 | Clinic Referral | 1,104 |
| 3 | HMO Referral | 187 |
| 4 | Transfer from a hospital | 3,187 |
| 5 | Transfer from a Skilled Nursing Facility (SNF) | 855 |
| 6 | Transfer from another health care facility | 2,264 |
| 7 | Emergency Room | 57,494 |
| 8 | Court/Law Enforcement | 16 |
| 9 | Not Available → `Unknown` | 125 |
| 10 | Transfer from critial access hospital (spelling of the source) | 8 |
| 11 | Normal Delivery | 2 |
| 12 | Premature Delivery | 0 |
| 13 | Sick Baby | 1 |
| 14 | Extramural Birth | 2 |
| 15 | Not Available → `Unknown` | 0 |
| 17 | NULL → `Unknown` | 6,781 |
| 18 | Transfer From Another Home Health Agency | 0 |
| 19 | Readmission to Same Home Health Agency | 0 |
| 20 | Not Mapped → `Unknown` | 161 |
| 21 | Unknown/Invalid → `Unknown` | 0 |
| 22 | Transfer from hospital inpt/same fac reslt in a sep claim | 12 |
| 23 | Born inside this hospital | 0 |
| 24 | Born outside this hospital | 0 |
| 25 | Transfer from Ambulatory Surgery Center | 2 |
| 26 | Transfer from Hospice | 0 |

## Derived features

Computed row by row by `prepare_features()` (`src/features.py`): nothing is learned
from the data, so the same code prepares the training rows, the test rows and the
discharges scored by the app. The last column is the name shown in the app's reasons
chart (`READABLE` in `space/app.py`).

| Feature | How it is computed | Values | Name in the app |
|---|---|---|---|
| `age_band_order` | Position of the age band: `[0-10)` → 0 … `[90-100)` → 9 (an order, not an age) | 0..9 | Age band |
| `admission_type_desc` | Description of `admission_type_id` | see the table above | Admission type |
| `discharge_disposition_desc` | Description of `discharge_disposition_id` | see the table above | Discharge destination |
| `admission_source_desc` | Description of `admission_source_id` | see the table above | Admission source |
| `diag_1_group`, `diag_2_group`, `diag_3_group` | Strack group of each diagnosis code | the 9 groups + `Missing` | Primary / Secondary / Third diagnosis |
| `n_meds_active` | Number of the 23 diabetes drugs that are not `No` | 0..6 (0: 23,403; 1: 47,314; 2: 21,873; 3 or more: 9,176) | Diabetes drugs prescribed |
| `n_meds_changed` | Number of diabetes drugs `Up` or `Down` | 0..4 (0: 74,063; 1: 26,272; 2 or more: 1,431) | Diabetes drugs changed |
| `n_visits_last_year` | `number_outpatient + number_emergency + number_inpatient` | 0..80; 54.9% are 0 | All visits, previous year |

The model therefore reads 37 features: 12 numeric (`age_band_order`,
`time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`,
`number_diagnoses`, `n_meds_active`, `n_meds_changed`, the three previous-year counts,
`n_visits_last_year`) and 25 categorical (`race`, `gender`, `payer_code`,
`medical_specialty`, the three `*_desc`, `max_glu_serum`, `A1Cresult`, the three
`diag_*_group`, `change`, `diabetesMed` and the 11 kept drugs). Lists: `NUMERIC`,
`CATEGORICAL`, `FEATURES` in `src/features.py`.
