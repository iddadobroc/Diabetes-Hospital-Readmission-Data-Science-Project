# How to use the demo

The demo is the Gradio app of the project, `space/app.py`, published as a Hugging Face
Space: `https://huggingface.co/spaces/davidecorbo/diabetes-readmission-app`. It loads
the model version that the GitHub pipeline tested and published (the version is written
under each chart, e.g. "Model v1.3").

**What it answers.** At discharge, which diabetic patients should get extra follow-up
first, when the team can call only some of them? The app estimates each discharge's
risk of an inpatient readmission within 30 days and ranks the discharges.

**What it is not.** An educational prototype trained on US data of 1999-2008, not a
medical device. It ranks risk; it does not prove that follow-up prevents readmissions,
and every list needs a clinician's review. Never enter real patients' data.

The app has four tabs:

| Tab | For whom | What it does |
|---|---|---|
| Patient at discharge | Clinicians, discharge staff | Risk of one patient, its follow-up tier, and the reasons |
| Discharge worklist | Director of Care Quality, follow-up team | Ranks a list of discharges and cuts it at the follow-up capacity |
| Evidence | Evaluators, the Director | How the model was measured on 14,902 test discharges it never saw |
| About | Everyone | Intended use, uses it must not have, data, limits |

The meaning of every input column is in the [data dictionary](data_dictionary.md).

## 1. Patient at discharge

The page opens with a typical patient already scored.

**Step 1: describe the discharge** in the left column. The form has one field for each input of the model (19), in three groups that open with a click: **Patient and stay**, **Visits in the previous year**, **Diagnoses and diabetes medicines**. A new form starts from the typical discharge of the training data. Every field has an **i** icon next to its name: hover over it (or tap it on a tablet) for a plain-language explanation of the field and of its values, useful for anyone who is not a clinician and as a prompt during a presentation.

| Group | Input | Column of the data | Notes |
|---|---|---|---|
| Patient and stay | Age band | `age` | 10-year bands |
| | Admission source | `admission_source_id` | Emergency Room also sets the admission type to Emergency, any other source to Elective |
| | Admitting specialty | `medical_specialty` | The 20 most frequent, or "Not recorded" |
| | Payer code | `payer_code` | The codes as they are (the data has no lookup table), or "Not recorded" |
| | Days in hospital | `time_in_hospital` | 1 to 14 |
| | Lab procedures | `num_lab_procedures` | |
| | Other procedures (not lab tests) | `num_procedures` | 0 to 6 |
| | Medications given during the stay | `num_medications` | All drugs, not only diabetes drugs |
| | Discharge destination | `discharge_disposition_id` | Death and hospice are not offered: they are out of scope |
| Visits in the previous year | Inpatient stays / Emergency visits / Outpatient visits | `number_inpatient`, `number_emergency`, `number_outpatient` | Previous inpatient stays weigh the most in the model. Outpatient visits count only through the total of the year's visits |
| Diagnoses and diabetes medicines | Primary / Secondary / Third diagnosis group | `diag_1`, `diag_2`, `diag_3` | One representative ICD-9 code per Strack group (e.g. heart failure 428 for Circulatory); the secondary and third can be "Not recorded" |
| | Number of diagnoses recorded | `number_diagnoses` | |
| | Insulin at discharge / Metformin at discharge | `insulin`, `metformin` | `Up` or `Down` also sets "medication changed" (`change`), a column the model does not use |
| | Any diabetes medicine prescribed | `diabetesMed` | Set to Yes, and locked, when insulin or metformin is prescribed, as in the data |

The model uses 19 of the 37 prepared features, chosen by a feature-selection vote
(decision log D-038, D-039; the list is in the [data dictionary](data_dictionary.md)):
the 19 fields above feed them. The other columns of the data, such as the HbA1c and
glucose tests, race, gender and the diabetes drugs other than metformin and insulin, do
not change the risk, so the form does not ask for them: they take their typical value
(the most frequent value of the discharges the model was fitted on).

**Step 2: click "Estimate the risk"**, or click one of the three **Try an example**
buttons at the top of the form (Low risk, Medium risk, High risk), which fill the form
and score it at once.

**Step 3: read the answer card** on the right, from top to bottom. The card shows only
what is specific to this discharge; the limits that are the same for every patient are
in the warning at the top of every tab and in the About tab.

1. **The risk**, e.g. "7.5% risk of readmission within 30 days, 0.7x the average", and a
   bar from 0% to 60% with a mark at the average discharge (11.4%). The risk is
   calibrated: of 100 patients with 7.5%, about 7 or 8 come back within 30 days. Risks
   above 60% are shown as "over 60%", because the data cannot support a near-certainty
   there.
2. **The tier** (the badge; hover it for its definition), the share of the test patients
   of that tier who came back within 30 days, and **the suggested follow-up**:

   | Tier | Who | Example follow-up |
   |---|---|---|
   | High | The 10% of discharges with the highest risk | Phone call within 48 hours, visit within 7 days |
   | Medium | The next 20% | Reminder and medication check by phone within 14 days |
   | Low | The other 70% | Standard discharge instructions |

   The tiers come from the capacity of the hospital, not from a fixed risk threshold;
   the actions are an example protocol, to be set by the care team.
3. **Main reasons**: the 3 features that moved this patient's score the most, each
   marked "raises the risk" or "lowers the risk".
4. **Worth a second look**, only for some patients: follow-up checks shown when one of
   the 3 main reasons raises the risk on the same topic (earlier stays, emergency
   visits, discharge destination, insulin change, days in hospital, medications,
   diagnoses). "How are these chosen?" opens the rule. They are checks for the
   follow-up call, not treatment advice.
5. **The chart** (IBCS notation), under the card: the **reasons** only, the 8 features
   that moved this patient's score the most; the headline names the largest, e.g.
   "Inpatient stays, previous year (4) raises the risk of this discharge the most". Red raises the risk, green lowers it; the numbers are TreeSHAP
   contributions in log-odds (+0.26 is a stronger push than +0.06). They show what the
   model associates with readmission in the data, not causes: they do not say what
   would lower the risk.

Try it: start from the "low risk" example and raise "Inpatient stays in the previous
year" from 0 to 4: the risk goes from about 2% to about 12% (Medium tier, not yet High:
the High tier starts at the riskiest 10% of discharges), and "Inpatient stays, previous
year" turns from a green bar into a red one. Then open the "high risk" example to see a High
tier.

## 2. Discharge worklist

The worklist is the main tool for the Director: given today's discharges and the number
of patients the team can call, who should be called first?

**Step 1: choose the discharges**, one of three ways:

| Choice | What is scored | Result shown as |
|---|---|---|
| **Nothing uploaded** | 2,000 real discharges of the test patients (never seen by the model), with their outcome | **Observed**: how many readmissions the call list would really have caught |
| **An example file** (click one under the upload box) | Synthetic discharges (below), without outcome | **Expected**: the sum of the calibrated risks of the called patients |
| **Your own CSV** | Your file, in the UCI format (below) | Observed if the file has a `readmitted` column, expected otherwise |

The four example files are in `space/examples/`, written by
`scripts/make_demo_discharges.py`. Each synthetic discharge takes its demographics, its
stay (with the visits of the previous year and the diagnoses), its lab tests and its
drugs from **different** encounters of the training patients, so no row is a real
encounter. With 10% capacity the model's list reaches about 2.4 times the expected
readmissions of a random list, close to what it does on real discharges:

| File | Rows | Shows |
|---|---:|---|
| `ward_one_month.csv` | 300 | A ward's month: 30 calls at 10%, about 8.5 expected readmissions against 3.5 at random |
| `hospital_one_week.csv` | 1,000 | A week of the hospital: 100 calls, about 27.6 against 11.7 |
| `hospital_one_month.csv` | 4,000 | A month of the hospital: 400 calls, about 110 against 46 |
| `minimal_columns.csv` | 300 | A file with only 10 columns: the others take their typical value |

**Step 2: set the follow-up capacity** (5% to 30% of the discharges, default 10%).

**Step 3: click "Build the call list".** The app shows:

1. **A summary**: how many discharges were scored, how many were left out (death or
   hospice discharges are out of scope), the size of the call list and the share of the
   file's readmissions it reaches. The Tier column uses the model's fixed cut-offs, so
   it does not change with the capacity.
2. **A chart**: readmissions reached by calling the riskiest patients ("Model ranking")
   against calling the same number of patients at random ("Random order"), and the
   difference (ΔRandom).
3. **The call list**, highest risk first:

   | Column | Meaning |
   |---|---|
   | Rank | Position in the list |
   | Encounter | `encounter_id` of the file (or the row number if absent) |
   | Risk | Calibrated risk of readmission within 30 days |
   | Tier | High / Medium / Low, from the capacity cut-offs of the published model (the same for every file) |
   | Main reason | The feature that raised this patient's risk the most |
   | Age, Days in hospital, Inpatient stays, previous year | Context for the caller |
   | Readmitted < 30 days | Only when the file has the outcome: what really happened |

Try it: with no upload, compare 10% and 20% capacity; then load `hospital_one_week.csv` and
see a list of 100 patients to call.

### The format of your own CSV

The columns of `diabetic_data.csv`, one row per discharge (see the
[data dictionary](data_dictionary.md)):

- `?` for a missing value (as in the UCI file); `None` in `A1Cresult` and
  `max_glu_serum` means "test not performed";
- ID columns as codes (e.g. `discharge_disposition_id` = 1 for home), age as the band
  string (`[70-80)`), diagnoses as ICD-9 strings (`428`, `250.83`, `V57`);
- **absent columns take their typical value** (the most frequent value, or the median for
  counts, of the train + validation patients), so a short file works; columns present but empty stay
  missing, which the model reads as "Unknown";
- `encounter_id` is optional (it labels the rows); `patient_nbr` is ignored;
  `readmitted` (`<30`, `>30`, `NO`) is optional and switches the chart to observed;
- rows with a death or hospice discharge code (11, 13, 14, 19, 20, 21) are left out.

To make your own test file from the real data, take rows of the **test** patients only
(e.g. the 2,000 of `sample_discharges.csv` in the model repository): rows of the
training patients would make the model look better than it is.

## 3. Evidence

The numbers of the published model, measured once on 14,902 test discharges of 10,484
patients: PR-AUC and ROC-AUC against the logistic regression, the LACE clinical score and
a random order; readmissions reached with 10% capacity; calibration; then the six
figures of the report (model against baselines, capture curve by capacity, calibration,
fairness of the High tier by group, risk drivers, model families on validation).

## 4. About

Intended use, uses the model must not have, data, limits. Read it before presenting the
app to anyone outside the team.

## Run the app on your computer

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/fetch_data.py          # data/, checked by SHA-256
python train.py                       # models/: the model, its config and sample_discharges.csv
pip install gradio==6.32.0
python space/app.py                   # then open http://127.0.0.1:7860
```

Locally the app reads `models/` (written by `train.py`) and shows "Model local build";
the Space reads the published version from Hugging Face. To rebuild the example files:
`python scripts/make_demo_discharges.py`.

## A five-minute demo script

1. **The question** (30 s), About tab: limited follow-up capacity at discharge; the app
   ranks risk, it does not decide.
2. **One patient** (90 s), Patient tab: the "Low risk" example button, then "High
   risk". Read the card from top to bottom: risk against the average, tier, follow-up,
   reasons, and the "Worth a second look" checks. Say that the
   reasons are associations, not causes.
3. **The worklist** (90 s), Worklist tab, no upload, 10% capacity: of the 2,000 test
   discharges, the list reaches clearly more readmissions than calling at random. Then
   load `hospital_one_week.csv`: 100 calls for a week of discharges, about 28 expected
   readmissions against 12 at random, each with its risk and main reason.
4. **The evidence** (60 s), Evidence tab: 442 of 1,698 test readmissions reached with
   10% capacity, 161 more than the LACE score; calibration (11.5% estimated against
   11.4% observed); the fairness figure (older patients' readmissions reach the High
   tier less often).
5. **The limits** (30 s): 1999-2008 US data, readmissions outside the network recorded
   as "no", most High-tier patients are not readmitted; a clinician reviews every list.
