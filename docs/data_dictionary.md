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

**Features used by the deployed model.** The deployed model (D-039) keeps 19 of the 37
features, chosen by a vote of four feature-selection methods that runs again inside
every fit (D-038; list in [Derived features](#derived-features)). The other 18 are
marked **not used by the deployed model** below: they are still prepared, and the app
accepts them, but the model gives them no weight (their TreeSHAP contribution is 0).
The v1 model (D-032) used all 37.

## Identifiers

| Column | Meaning | Values | Use |
|---|---|---|---|
| `encounter_id` | Unique ID of the encounter | 101,766 distinct integers | Identifier: the row key, shown in the worklist |
| `patient_nbr` | Unique ID of the patient; repeats when a patient has several encounters | 71,518 distinct integers | Identifier: groups the train / validation / test split and every cross-validation, so no patient is on both sides (D-010, D-017) |

## Demographics

| Column | Meaning | Values (count) | Missing | Use |
|---|---|---|---:|---|
| `race` | Race as recorded | Caucasian (76,099), AfricanAmerican (19,210), Hispanic (2,037), Other (1,506), Asian (641) | 2,273 (2.2%) | Feature, **not used by the deployed model**; missing becomes `Unknown` (D-008). Also used in the fairness audit (D-028) |
| `gender` | Gender as recorded | Female (54,708), Male (47,055), Unknown/Invalid (3) | 0 | Feature, **not used by the deployed model**; the 3 `Unknown/Invalid` stay as they are, never inferred (course brief). Also used in the fairness audit (D-028) |
| `age` | Age band, in years: an interval, not an exact age | `[0-10)` (161), `[10-20)` (691), `[20-30)` (1,657), `[30-40)` (3,775), `[40-50)` (9,685), `[50-60)` (17,256), `[60-70)` (22,483), `[70-80)` (26,068), `[80-90)` (17,197), `[90-100)` (2,793) | 0 | Feature, grouped: `age_band_order` 0..9 (`[70-80)` → 7) |
| `weight` | Weight band in pounds | `[0-25)` (48), `[25-50)` (97), `[50-75)` (897), `[75-100)` (1,336), `[100-125)` (625), `[125-150)` (145), `[150-175)` (35), `[175-200)` (11), `>200` (3) | 98,569 (96.9%) | Dropped (D-006): almost always missing; bands are never cast to numbers |
| `payer_code` | Who paid for the stay (the insurer or programme), as a code. No lookup table is supplied, so the codes are kept as written | 17 codes, see [payer_code](#payer_code) for the usual reading of each | 40,256 (39.6%) | Feature; missing becomes `Unknown` (D-008); 8 rare codes grouped in the pipeline (D-009). Why it is a feature: see [payer_code](#payer_code) |

## Admission, stay and discharge

| Column | Meaning | Values | Missing | Use |
|---|---|---|---:|---|
| `admission_type_id` | How the patient was admitted, as a code | 8 codes, see [admission_type_id](#admission_type_id) | 0 | Feature, decoded (`admission_type_desc`), **not used by the deployed model**; also the A of the LACE baseline (D-024) |
| `discharge_disposition_id` | Where the patient went at discharge, as a code | 26 of the 30 codes occur, see [discharge_disposition_id](#discharge_disposition_id) | 0 | Feature, decoded (`discharge_disposition_desc`). Codes of death or hospice remove the encounter (D-004, D-005) |
| `admission_source_id` | Where the patient came from, as a code | 17 of the 25 codes occur, see [admission_source_id](#admission_source_id) | 0 | Feature, decoded (`admission_source_desc`) |
| `time_in_hospital` | Length of stay, in days | Integer 1..14; median 4, mean 4.4 | 0 | Feature |
| `medical_specialty` | Specialty of the admitting physician, as a label | 72 labels, see [medical_specialty](#medical_specialty) for the meaning and count of each | 49,949 (49.1%) | Feature; missing becomes `Unknown` (D-008); rare labels grouped in the pipeline (D-009) |
| `num_lab_procedures` | Number of laboratory tests during the stay | Integer 1..132; median 44 | 0 | Feature |
| `num_procedures` | Number of non-laboratory procedures during the stay | Integer 0..6; median 1; 45.8% are 0 | 0 | Feature |
| `num_medications` | Number of distinct generic medications given during the stay (all drugs, not only diabetes drugs) | Integer 1..81; median 15 | 0 | Feature |
| `number_diagnoses` | Number of diagnoses entered for the encounter | Integer 1..16; median 8; 99.9% of encounters have at most 9 | 0 | Feature |

## Use of the hospital in the year before the encounter

| Column | Meaning | Values | Missing | Use |
|---|---|---|---:|---|
| `number_outpatient` | Outpatient visits in the previous year | Integer 0..42; 83.6% are 0 | 0 | Feature, **not used by the deployed model** on its own; still summed in `n_visits_last_year`, which is used |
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

| Group | ICD-9 codes | Meaning | `diag_1` | `diag_2` | `diag_3` |
|---|---|---|---:|---:|---:|
| Circulatory | 390-459, 785 | Diseases of the heart and blood vessels (heart failure, heart attack, hypertension, stroke); 785 = circulatory symptoms | 30,437 | 31,881 | 30,306 |
| Respiratory | 460-519, 786 | Diseases of the lungs and airways (pneumonia, COPD, asthma); 786 = respiratory symptoms such as chest pain or shortness of breath | 14,423 | 10,895 | 7,358 |
| Digestive | 520-579, 787 | Diseases of the digestive system (stomach, bowel, liver, pancreas); 787 = digestive symptoms | 9,475 | 4,170 | 3,930 |
| Diabetes | 250 and 250.xx | Diabetes mellitus; the decimals give the type and the complication (e.g. 250.13 ketoacidosis, 250.83 other complications) | 8,757 | 12,794 | 17,157 |
| Injury | 800-999 | Injury and poisoning, including complications of care | 6,974 | 2,428 | 1,946 |
| Musculoskeletal | 710-739 | Diseases of bones, joints and connective tissue (arthritis, back problems) | 4,957 | 1,764 | 1,915 |
| Genitourinary | 580-629, 788 | Diseases of the kidneys, urinary tract and genital organs (kidney failure, urinary infection); 788 = urinary symptoms | 5,117 | 8,376 | 6,680 |
| Neoplasms | 140-239 | Tumours, malignant or benign | 3,433 | 2,547 | 1,856 |
| Other | every other code, `V` and `E` codes | Everything else: infections, blood, mental, nervous system and skin diseases, metabolic disorders other than diabetes (e.g. 276 fluid / electrolyte disorders), `V` codes (factors such as rehabilitation or follow-up care) and `E` codes (external causes of injury) | 18,172 | 26,553 | 29,195 |
| Missing | `?` (D-008) | No diagnosis recorded | 21 | 358 | 1,423 |

## Laboratory tests

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `max_glu_serum` | Result of the serum glucose test, in mg/dL | `None` = not measured (96,420), `Norm` = normal (2,597), `>200` (1,485), `>300` (1,264) | Feature, **not used by the deployed model**. `None` is a real value, not missing (D-001) |
| `A1Cresult` | Result of the HbA1c test, the average blood sugar of the last 2-3 months, in % | `None` = not measured (84,748), `Norm` = below 7% (4,990), `>7` = between 7% and 8% (3,812), `>8` = above 8% (8,216) | Feature, **not used by the deployed model**. `None` is a real value, not missing (D-001) |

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
| `repaglinide` | Meglitinide | 100,227 | 1,384 | 110 | 45 | Feature, **not used by the deployed model** |
| `nateglinide` | Meglitinide | 101,063 | 668 | 24 | 11 | Feature, **not used by the deployed model** |
| `chlorpropamide` | Sulfonylurea (1st generation) | 101,680 | 79 | 6 | 1 | Dropped, rare (D-007) |
| `glimepiride` | Sulfonylurea | 96,575 | 4,670 | 327 | 194 | Feature, **not used by the deployed model** |
| `acetohexamide` | Sulfonylurea (1st generation) | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |
| `glipizide` | Sulfonylurea | 89,080 | 11,356 | 770 | 560 | Feature, **not used by the deployed model** |
| `glyburide` | Sulfonylurea | 91,116 | 9,274 | 812 | 564 | Feature, **not used by the deployed model** |
| `tolbutamide` | Sulfonylurea (1st generation) | 101,743 | 23 | 0 | 0 | Dropped, rare (D-007) |
| `pioglitazone` | Thiazolidinedione | 94,438 | 6,976 | 234 | 118 | Feature, **not used by the deployed model** |
| `rosiglitazone` | Thiazolidinedione | 95,401 | 6,100 | 178 | 87 | Feature, **not used by the deployed model** |
| `acarbose` | Alpha-glucosidase inhibitor | 101,458 | 295 | 10 | 3 | Feature, **not used by the deployed model** |
| `miglitol` | Alpha-glucosidase inhibitor | 101,728 | 31 | 2 | 5 | Dropped, rare (D-007) |
| `troglitazone` | Thiazolidinedione (withdrawn in 2000) | 101,763 | 3 | 0 | 0 | Dropped, rare (D-007) |
| `tolazamide` | Sulfonylurea (1st generation) | 101,727 | 38 | 1 | 0 | Dropped, rare (D-007) |
| `examide` | Unknown: not the name of any marketed drug; header kept as in the source (see note below) | 101,766 | 0 | 0 | 0 | Dropped, constant (D-006) |
| `citoglipton` | Unknown: probably sitagliptin, a DPP-4 inhibitor (see note below); header kept as in the source | 101,766 | 0 | 0 | 0 | Dropped, constant (D-006) |
| `insulin` | Insulin | 47,383 | 30,849 | 11,316 | 12,218 | Feature |
| `glyburide-metformin` | Combination | 101,060 | 692 | 8 | 6 | Feature, **not used by the deployed model** |
| `glipizide-metformin` | Combination | 101,753 | 13 | 0 | 0 | Dropped, rare (D-007) |
| `glimepiride-pioglitazone` | Combination | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |
| `metformin-rosiglitazone` | Combination | 101,764 | 2 | 0 | 0 | Dropped, rare (D-007) |
| `metformin-pioglitazone` | Combination | 101,765 | 1 | 0 | 0 | Dropped, rare (D-007) |

**`examide` and `citoglipton`.** Neither name is a drug. `citoglipton` is usually read
as a misspelling of *sitagliptin* (a DPP-4 inhibitor, first approved in the US in
October 2006, near the end of the data period); no reading of `examide` is established.
The source does not confirm either reading. Both columns are `No` in every encounter, so
they carry no information whatever they mean, and the model never reads them.

**Drug classes, in one line each.** *Biguanide* (metformin): lowers the glucose made by
the liver; the usual first drug. *Sulfonylurea* and *meglitinide*: make the pancreas
release more insulin; they can cause low blood sugar. *Thiazolidinedione*: makes the
body more sensitive to insulin. *Alpha-glucosidase inhibitor*: slows the absorption of
sugar from the gut. *Combination*: two drugs in one tablet. *Insulin*: replaces or adds
to the body's own insulin.

Summary columns:

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `change` | Whether any diabetes medication changed during the stay | `Ch` = changed (47,011), `No` (54,755) | Feature, **not used by the deployed model** |
| `diabetesMed` | Whether any diabetes medication was prescribed | `Yes` (78,363), `No` (23,403) | Feature. If `change == "Ch"` then `diabetesMed == "Yes"`: a structural relationship, not an error |

## Outcome

| Column | Meaning | Values (count) | Use |
|---|---|---|---|
| `readmitted` | Whether the patient came back as an inpatient, and when | `<30` = within 30 days (11,357, 11.2%), `>30` = after 30 days (35,545), `NO` = no recorded readmission (54,864) | Target: `readmitted_30 = 1` if `<30`, else 0 (D-011). Never a feature. Readmissions to hospitals outside the network are recorded as `NO` |

After removing the 2,423 encounters that end in death or hospice (D-004, D-005), the
modelling data has 99,343 encounters of 69,990 patients, with 11.4% `<30`.

## Code lists without a lookup table

### payer_code

The source supplies **no lookup table** for `payer_code`, and the course brief asks to
keep the codes as written and not to invent expansions. The model follows that rule: it
reads the raw codes, so nothing below changes what it does. The column *Usual reading* is
given only to help a reader: it is the reading of each code most often used in work on
this dataset and in US billing practice, **not confirmed by the source**. *Confidence*
says how safe it is: *likely* (the code matches a standard US payer and the counts fit),
*plausible* (a reasonable guess), *unknown* (no established reading).

| Code | Usual reading (not confirmed) | Confidence | Encounters | In the model |
|---|---|---|---:|---|
| `MC` | Medicare: the federal programme for people aged 65 and over or disabled | Likely | 32,439 | Own level |
| `HM` | HMO (Health Maintenance Organization): managed-care private insurance | Plausible | 6,274 | Own level |
| `SP` | Self-pay: no insurer, the patient pays | Likely | 5,007 | Own level |
| `BC` | Blue Cross / Blue Shield: private insurer | Plausible | 4,655 | Own level |
| `MD` | Medicaid: the state and federal programme for people on low income | Likely | 3,532 | Own level |
| `CP` | Commercial plan: other private insurance | Plausible | 2,533 | Own level |
| `UN` | Unclear: read as UnitedHealthcare (private insurer) or as uninsured | Unknown | 2,448 | Own level |
| `CM` | Unclear: read as commercial or as a managed-care Medicare plan | Unknown | 1,937 | Own level |
| `OG` | Other government programme | Plausible | 1,033 | Own level |
| `PO` | PPO (Preferred Provider Organization): private insurance with a network | Plausible | 592 | Grouped (infrequent) |
| `DM` | Unclear: read as dual Medicare and Medicaid | Unknown | 549 | Grouped (infrequent) |
| `CH` | CHAMPUS: the health programme of the US military (now TRICARE) | Plausible | 146 | Grouped (infrequent) |
| `WC` | Workers' compensation: the employer's insurance pays for a work injury | Likely | 135 | Grouped (infrequent) |
| `OT` | Other | Plausible | 95 | Grouped (infrequent) |
| `MP` | Unclear: read as a Medicare or Medicaid variant | Unknown | 79 | Grouped (infrequent) |
| `SI` | Self-insured: the employer pays the bills directly | Plausible | 55 | Grouped (infrequent) |
| `FR` | Unclear: read as free care (charity) | Unknown | 1 | Grouped (infrequent) |
| `?` → `Unknown` | Payer not recorded | (source) | 40,256 | Own level |

*Own level*: the 10 most frequent levels of the training rows, each with at least 100
rows, are kept. *Grouped*: the other 8 codes share one "infrequent" level, learned in the
pipeline (D-009, D-014).

**Why `payer_code` is a feature.** The cleaning keeps every column that is known at
discharge and is not an identifier or the outcome (D-011, D-012), and removes only
columns with no usable information: constant (`examide`, `citoglipton`), almost always
missing (`weight`) or almost never used (rare drugs) (D-006, D-007). `payer_code`
passes those rules: the payer is part of the billing record of the stay, so it is known
at discharge; 60% of encounters have a value; and its levels are frequent. Insurance
type is also a known marker of social and economic circumstances, which the readmission
literature links to the risk. The v1 model (D-032) ran no data-driven feature
selection; the deployed model (D-039) votes on the features inside the pipeline of
every fit (D-038, D-014), and the vote keeps `payer_code`.

**What it adds:** in the deployed model (D-039) `payer_code` is the 4th of the 19
features used, by mean |TreeSHAP| on the test patients (about 6% of the total effect).
Most of its effect separates encounters **with** a recorded payer from encounters
**without** one (`Unknown`), which probably reflects how each hospital records the data
more than the patient. In the v1 model (all 37 features, 2026-12-01 check) it was the
5th (5%), and refitted on train without it that model lost 0.002 PR-AUC on validation
(0.2278 → 0.2259, mean of 5 seeds; the seed-to-seed spread is about 0.001), a small
gain. Because the code follows income and age, the fairness audit (D-028) should also
report results by payer.

### medical_specialty

The specialty of the admitting physician, as written in the source (spelling kept,
including `Obsterics`). Labels are kept as they are; only rare ones are grouped by the
pipeline (D-009). *Own level*: one of the 10 levels kept by the model; every other label
goes to the "infrequent" level. Two labels are not specialties: `PhysicianNotFound` is
in effect a missing value, and `DCPTEAM` has no documented meaning; both are rare and
grouped.

| Label | Meaning | Encounters | In the model |
|---|---|---:|---|
| `?` → `Unknown` | Specialty not recorded | 49,949 | Own level |
| `InternalMedicine` | Internal medicine: adult general medicine in hospital | 14,635 | Own level |
| `Emergency/Trauma` | Emergency medicine and trauma care | 7,565 | Own level |
| `Family/GeneralPractice` | Family doctor / general practitioner | 7,440 | Own level |
| `Cardiology` | Heart diseases | 5,352 | Own level |
| `Surgery-General` | General surgery | 3,099 | Own level |
| `Nephrology` | Kidney diseases, including dialysis | 1,613 | Own level |
| `Orthopedics` | Bones and joints | 1,400 | Own level |
| `Orthopedics-Reconstructive` | Joint replacement and reconstructive bone surgery | 1,233 | Own level |
| `Radiologist` | Imaging physician (same specialty as `Radiology`) | 1,140 | Own level |
| `Pulmonology` | Lung diseases | 871 | Grouped |
| `Psychiatry` | Mental health | 854 | Grouped |
| `Urology` | Urinary tract and male reproductive organs | 685 | Grouped |
| `ObstetricsandGynecology` | Pregnancy, childbirth and female reproductive organs | 671 | Grouped |
| `Surgery-Cardiovascular/Thoracic` | Heart and chest surgery | 652 | Grouped |
| `Gastroenterology` | Digestive system | 564 | Grouped |
| `Surgery-Vascular` | Blood-vessel surgery (e.g. diabetic leg arteries) | 533 | Grouped |
| `Surgery-Neuro` | Brain and spine surgery | 468 | Grouped |
| `PhysicalMedicineandRehabilitation` | Rehabilitation after illness or injury | 391 | Grouped |
| `Oncology` | Cancer | 348 | Grouped |
| `Pediatrics` | Children's medicine | 254 | Grouped |
| `Hematology/Oncology` | Blood diseases and cancer | 207 | Grouped |
| `Neurology` | Brain and nerve diseases | 203 | Grouped |
| `Pediatrics-Endocrinology` | Children's hormone diseases, including diabetes | 159 | Grouped |
| `Otolaryngology` | Ear, nose and throat | 125 | Grouped |
| `Endocrinology` | Hormone diseases, including diabetes | 120 | Grouped |
| `Surgery-Thoracic` | Chest surgery (lungs, oesophagus) | 109 | Grouped |
| `Psychology` | Psychological care | 101 | Grouped |
| `Podiatry` | Foot care (e.g. diabetic foot ulcers) | 100 | Grouped |
| `Surgery-Cardiovascular` | Heart and blood-vessel surgery | 98 | Grouped |
| `Pediatrics-CriticalCare` | Children's intensive care | 87 | Grouped |
| `Hematology` | Blood diseases | 82 | Grouped |
| `Gynecology` | Female reproductive organs | 58 | Grouped |
| `Hospitalist` | Physician who only treats patients in hospital | 57 | Grouped |
| `Radiology` | Imaging (same specialty as `Radiologist`) | 53 | Grouped |
| `Surgeon` | Surgeon, specialty not given | 45 | Grouped |
| `Surgery-Plastic` | Plastic and reconstructive surgery | 41 | Grouped |
| `Osteopath` | Doctor of osteopathic medicine (a US physician degree), specialty not given | 39 | Grouped |
| `Ophthalmology` | Eyes | 38 | Grouped |
| `InfectiousDiseases` | Infections | 37 | Grouped |
| `SurgicalSpecialty` | A surgical specialty, not named | 33 | Grouped |
| `Pediatrics-Pulmonology` | Children's lung diseases | 25 | Grouped |
| `Obsterics&Gynecology-GynecologicOnco` | Gynaecological cancer | 25 | Grouped |
| `Obstetrics` | Pregnancy and childbirth | 19 | Grouped |
| `Anesthesiology-Pediatric` | Children's anaesthesia | 19 | Grouped |
| `Rheumatology` | Joint and autoimmune diseases | 17 | Grouped |
| `Pathology` | Laboratory diagnosis of disease | 17 | Grouped |
| `OutreachServices` | Care delivered outside the hospital | 12 | Grouped |
| `Anesthesiology` | Anaesthesia | 12 | Grouped |
| `Surgery-Maxillofacial` | Face and jaw surgery | 11 | Grouped |
| `PhysicianNotFound` | No physician found: in effect a missing value | 11 | Grouped |
| `Surgery-Colon&Rectal` | Bowel surgery | 11 | Grouped |
| `Pediatrics-Neurology` | Children's brain and nerve diseases | 10 | Grouped |
| `Surgery-Pediatric` | Children's surgery | 8 | Grouped |
| `Endocrinology-Metabolism` | Hormone and metabolic diseases | 8 | Grouped |
| `AllergyandImmunology` | Allergies and the immune system | 7 | Grouped |
| `Psychiatry-Child/Adolescent` | Mental health of children and teenagers | 7 | Grouped |
| `Cardiology-Pediatric` | Children's heart diseases | 7 | Grouped |
| `DCPTEAM` | Not documented by the source | 6 | Grouped |
| `Pediatrics-Hematology-Oncology` | Children's blood diseases and cancer | 4 | Grouped |
| `Dentistry` | Teeth and mouth | 4 | Grouped |
| `Pediatrics-AllergyandImmunology` | Children's allergies | 3 | Grouped |
| `Pediatrics-EmergencyMedicine` | Children's emergency care | 3 | Grouped |
| `Resident` | Physician in training, specialty not given | 2 | Grouped |
| `Surgery-PlasticwithinHeadandNeck` | Plastic surgery of the head and neck | 1 | Grouped |
| `Psychiatry-Addictive` | Addiction medicine | 1 | Grouped |
| `Pediatrics-InfectiousDiseases` | Children's infections | 1 | Grouped |
| `Dermatology` | Skin | 1 | Grouped |
| `Proctology` | Rectum and anus | 1 | Grouped |
| `Speech` | Speech and language therapy | 1 | Grouped |
| `SportsMedicine` | Sports injuries | 1 | Grouped |
| `Perinatology` | High-risk pregnancy | 1 | Grouped |
| `Neurophysiology` | Tests of nerve and brain function | 1 | Grouped |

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

### Terms used in the lookup tables

| Term | Meaning |
|---|---|
| NULL, Not Mapped, Not Available, Unknown/Invalid | The source has no usable value for the encounter; all four become `Unknown` (D-003) |
| Short term hospital | An ordinary acute-care hospital, for stays of days rather than months |
| SNF (skilled nursing facility) | Nursing home with round-the-clock nursing and rehabilitation after a hospital stay |
| ICF (intermediate care facility) | Residential care with less medical support than a SNF |
| Long term care hospital | Hospital for patients who need acute care for weeks (e.g. on a ventilator) |
| Rehab facility / rehab unit | Inpatient rehabilitation: intensive therapy after a stroke, an operation or an injury |
| Home health service | Nurses or therapists visit the patient at home |
| Home IV provider | A service that gives intravenous (IV, into a vein) drugs at home, e.g. antibiotics |
| Left AMA (against medical advice) | The patient left before the doctors agreed to the discharge |
| Hospice | Care at the end of life, at home or in a facility (codes 13, 14 removed, D-005) |
| Expired | The patient died (codes 11, 19, 20, 21 removed, D-004) |
| Medicare approved swing bed | A hospital bed that can switch from acute care to nursing care, paid by Medicare |
| Medicaid / Medicare certified | Approved to be paid by that programme (see [payer_code](#payer_code)) |
| Federal health care facility | A hospital of the federal government, e.g. of the Veterans Affairs |
| Critical Access Hospital (CAH) | A small rural hospital with a special Medicare status |
| Psychiatric distinct part unit | A psychiatric ward of a general hospital, run as a separate unit |
| Physician / Clinic / HMO Referral | The patient was sent in by a doctor, a clinic, or their HMO insurer |
| Court/Law Enforcement | The patient was brought in by the police or by order of a court |
| Trauma Center | Admitted through a trauma centre (severe injuries) |
| Newborn, Normal / Premature Delivery, Sick Baby, Extramural Birth | Codes for babies (extramural birth = born outside the hospital); almost absent in this adult diabetic population |
| Transfer from hospital inpt/same fac reslt in a sep claim | A transfer within the same hospital that produced a separate bill |
| Ambulatory Surgery Center | A clinic for same-day operations |

## Derived features

Computed row by row by `prepare_features()` (`src/features.py`): nothing is learned
from the data, so the same code prepares the training rows, the test rows and the
discharges scored by the app. The last column is the name shown in the app's reasons
chart (`READABLE` in `space/app.py`).

| Feature | How it is computed | Values | Name in the app |
|---|---|---|---|
| `age_band_order` | Position of the age band: `[0-10)` → 0 … `[90-100)` → 9 (an order, not an age) | 0..9 | Age band |
| `admission_type_desc` | Description of `admission_type_id`; **not used by the deployed model** | see the table above | Admission type |
| `discharge_disposition_desc` | Description of `discharge_disposition_id` | see the table above | Discharge destination |
| `admission_source_desc` | Description of `admission_source_id` | see the table above | Admission source |
| `diag_1_group`, `diag_2_group`, `diag_3_group` | Strack group of each diagnosis code | the 9 groups + `Missing` | Primary / Secondary / Third diagnosis |
| `n_meds_active` | Number of the 23 diabetes drugs that are not `No`; **not used by the deployed model** | 0..6 (0: 23,403; 1: 47,314; 2: 21,873; 3 or more: 9,176) | Diabetes drugs prescribed |
| `n_meds_changed` | Number of diabetes drugs `Up` or `Down`; **not used by the deployed model** | 0..4 (0: 74,063; 1: 26,272; 2 or more: 1,431) | Diabetes drugs changed |
| `n_visits_last_year` | `number_outpatient + number_emergency + number_inpatient` | 0..80; 54.9% are 0 | All visits, previous year |

The pipeline therefore prepares 37 features: 12 numeric (`age_band_order`,
`time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`,
`number_diagnoses`, `n_meds_active`, `n_meds_changed`, the three previous-year counts,
`n_visits_last_year`) and 25 categorical (`race`, `gender`, `payer_code`,
`medical_specialty`, the three `*_desc`, `max_glu_serum`, `A1Cresult`, the three
`diag_*_group`, `change`, `diabetesMed` and the 11 kept drugs). Lists: `NUMERIC`,
`CATEGORICAL`, `FEATURES` in `src/features.py`.

**The 19 features of the deployed model** (D-039; voted again inside every fit, D-038;
`model_features` in `models/config.json`): 9 numeric (`age_band_order`,
`time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`,
`number_diagnoses`, `number_emergency`, `number_inpatient`, `n_visits_last_year`) and 10
categorical (`payer_code`, `medical_specialty`, `discharge_disposition_desc`,
`admission_source_desc`, `diag_1_group`, `diag_2_group`, `diag_3_group`,
`diabetesMed`, `metformin`, `insulin`). Not used: `race`, `gender`, `change`,
`admission_type_desc`, `max_glu_serum`, `A1Cresult`, `number_outpatient`,
`n_meds_active`, `n_meds_changed` and the 9 diabetes drugs other than `metformin` and
`insulin`.
