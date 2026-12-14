"""Readmission risk at discharge: the Hugging Face app of the project (Gradio).

The app loads the version of the model that the GitHub pipeline tested and published
(`model_repo.txt`, `model_version.txt`), and scores discharges with the same code as
the notebooks (`features.py`, `scoring.py`, copied next to this file by the pipeline):

1. **Patient at discharge**: the risk of one patient, as a number with its unit, the
   follow-up tier it implies, and the reasons behind it.
2. **Discharge worklist**: a list of discharges ranked by risk, cut at the follow-up
   capacity of the hospital.
3. **Evidence**: how the model was measured on 14,902 test discharges it never saw.
4. **About**: intended use, uses it must not have, data and limits.

Charts follow the IBCS standards: a message first, a three-line title, no gauges or
traffic lights, red for what raises the risk, green for what lowers it. The answer card
above the chart (`design.py`, v2) is not a chart: it writes the tier name next to its
colour (the colour is never the only signal) and draws the risk on a plain 0-60% bar
with a mark for the average discharge.

Run locally (after `python train.py`): `python space/app.py`, then open
http://127.0.0.1:7860.
"""

import json
import sys
from pathlib import Path

import gradio as gr
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
# The pipeline copies the shared modules next to the app; locally they are in src/
sys.path.insert(0, str(HERE))
if not (HERE / "scoring.py").exists():
    sys.path.insert(0, str(HERE.parent / "src"))

try:  # Hugging Face ZeroGPU runtime; absent when the app runs locally
    import spaces
except ImportError:
    spaces = None

import design  # noqa: E402
import ibcs  # noqa: E402
from features import DEATH_OR_HOSPICE, FEATURES, icd9_group  # noqa: E402
from scoring import (  # noqa: E402
    assign_tiers,
    contributions,
    inner_pipeline,
    prepare_discharges,
    raw_scores,
)


# --- ZeroGPU ------------------------------------------------------------------------
# A ZeroGPU Space must declare at least one @spaces.GPU function (course, W8). The
# model is a tree ensemble that runs on CPU, so the marker below is never called: the
# predictions do not use the daily GPU quota, and the live demo cannot run out of it.
if spaces is not None:

    @spaces.GPU
    def zerogpu_marker():
        """Never called: only satisfies the ZeroGPU startup check."""
        return None


# --- The published model ----------------------------------------------------------


def read_text(name, default):
    """The content of a small text file next to the app, or `default`."""
    path = HERE / name
    return path.read_text().strip() if path.exists() else default


MODEL_REPO = read_text("model_repo.txt", "not published yet")
VERSION = read_text("model_version.txt", "local")

if MODEL_REPO != "not published yet":
    from huggingface_hub import hf_hub_download

    def fetch(name):
        """Download one file of the model repository, at the published tag."""
        return hf_hub_download(MODEL_REPO, name, revision=VERSION)

else:  # local run: the files written by train.py

    def fetch(name):
        """Read one file of models/, written by train.py."""
        return str(HERE.parent / "models" / name)

    VERSION = "local build"

MODEL = joblib.load(fetch("model.joblib"))
CONFIG = json.loads(Path(fetch("config.json")).read_text())
METRICS = json.loads(Path(fetch("metrics.json")).read_text())
SAMPLE_PATH = fetch("sample_discharges.csv")
FIGURES = HERE / "figures" if (HERE / "figures").exists() else HERE.parent / "reports" / "figures"
# Synthetic discharges for the worklist (scripts/make_demo_discharges.py)
EXAMPLES = HERE / "examples"
EXAMPLE_FILES = ["ward_one_month.csv", "hospital_one_week.csv", "hospital_one_month.csv",
                 "minimal_columns.csv"]
MAPPINGS = {
    col: {int(k): v for k, v in m.items()} for col, m in CONFIG["mappings"].items()
}
TYPICAL = CONFIG["typical"]
BASE_RATE = METRICS["test"]["rate"]
# Above 50% the isotonic calibration rests on a few dozen test patients (47, observed rate
# 64%) and its highest step is 62%: risks above 60% are shown as "over 60%", never as a
# near-certainty (model card, limitations).
MAX_SHOWN = 0.60
CUTOFFS = CONFIG["cutoffs_raw"]

TIERS = {
    "High": (
        "the 10% of discharges with the highest risk",
        "Phone call within 48 hours and a follow-up visit within 7 days.",
    ),
    "Medium": (
        "the next 20% of discharges by risk",
        "Reminder and medication check by phone within 14 days.",
    ),
    "Low": ("the other 70% of discharges", "Standard discharge instructions."),
}


def tier_observed_rate(tier):
    """Share of the test discharges of ONE tier that were readmitted within 30 days.

    The "tiers" rows of metrics.json are cumulative: "High" = discharges above the
    High cut-off (riskiest 10%), "Medium" = above the Medium cut-off (riskiest 30%,
    so High + Medium together), "All encounters" = everyone. The rate of a single
    tier is the readmissions between two cut-offs over the discharges between them,
    e.g. Medium alone = (top 30% - top 10%).

    Args:
        tier (str): "High", "Medium" or "Low".

    Returns:
        float or None: The observed rate of that tier only (None if not available).
    """
    rows = METRICS.get("tiers", {})
    prev_share = prev_readmitted = 0.0
    for name, key in [("High", "High"), ("Medium", "Medium"), ("Low", "All encounters")]:
        if key not in rows:
            return None
        share = rows[key]["share_flagged"]
        readmitted = share * rows[key]["observed_rate"]
        if name == tier:
            return (readmitted - prev_readmitted) / (share - prev_share) if share > prev_share else None
        prev_share, prev_readmitted = share, readmitted
    return None


READABLE = {
    "number_inpatient": "Inpatient stays, previous year",
    "discharge_disposition_desc": "Discharge destination",
    "payer_code": "Payer",
    "medical_specialty": "Admitting specialty",
    "n_visits_last_year": "All visits, previous year",
    "num_medications": "Medications given",
    "diag_1_group": "Primary diagnosis",
    "diag_2_group": "Secondary diagnosis",
    "diag_3_group": "Third diagnosis",
    "age_band_order": "Age band",
    "number_diagnoses": "Number of diagnoses",
    "num_lab_procedures": "Lab procedures",
    "time_in_hospital": "Days in hospital",
    "admission_source_desc": "Admission source",
    "admission_type_desc": "Admission type",
    "n_meds_active": "Diabetes drugs prescribed",
    "n_meds_changed": "Diabetes drugs changed",
    "num_procedures": "Procedures",
    "number_emergency": "Emergency visits, previous year",
    "number_outpatient": "Outpatient visits, previous year",
    "A1Cresult": "HbA1c result",
    "max_glu_serum": "Glucose serum test",
    "insulin": "Insulin",
    "race": "Race",
    "gender": "Gender",
    "change": "Diabetes medication changed",
    "diabetesMed": "Diabetes medication",
}

FOOTNOTE = (
    "Source: UCI Diabetes 130-US hospitals 1999..2008 (Strack et al. 2014). Model "
    f"{VERSION}: XGBoost with isotonic calibration, fitted on "
    f"{METRICS['fitted_on']['encounters']:,} discharges. Risk = estimated probability of an "
    "inpatient readmission within 30 days. Encounters ending in death or hospice are "
    "out of scope. Educational prototype: not a medical device; every decision needs a "
    "clinician."
)


# --- Choices of the form ------------------------------------------------------------


def described(col, exclude=()):
    """(description -> code) for an ID column, informative descriptions only."""
    out = {}
    for code, text in sorted(MAPPINGS[col].items()):
        if code in exclude or text in {"NULL", "Not Mapped", "Not Available", "Unknown/Invalid"}:
            continue
        if text.startswith("Expired") or text.startswith("Hospice"):
            continue
        out.setdefault(text, code)
    return out


DISCHARGE = described("discharge_disposition_id", exclude=DEATH_OR_HOSPICE)
SOURCE = described("admission_source_id")
# Keep the destinations and sources seen in the data, most frequent first
DISCHARGE = {d: DISCHARGE[d] for d in CONFIG["choices"]["discharge_disposition_desc"] if d in DISCHARGE}
SOURCE = {s: SOURCE[s] for s in CONFIG["choices"]["admission_source_desc"] if s in SOURCE}
AGE_BANDS = [f"[{10 * i}-{10 * (i + 1)})" for i in range(10)]
# One representative ICD-9 code per diagnosis group (Strack et al. groups)
DIAGNOSIS = {
    "Circulatory (e.g. heart failure, 428)": "428",
    "Respiratory (e.g. pneumonia, 486)": "486",
    "Digestive (e.g. pancreatitis, 577)": "577",
    "Diabetes (250.xx)": "250.8",
    "Injury (e.g. hip fracture, 820)": "820",
    "Musculoskeletal (e.g. osteoarthrosis, 715)": "715",
    "Genitourinary (e.g. urinary infection, 599)": "599",
    "Neoplasms (e.g. breast cancer, 174)": "174",
    "Other (e.g. general symptoms, 780)": "780",
}
SPECIALTIES = [s for s in CONFIG["choices"]["medical_specialty"] if s != "Unknown"][:20]
SPECIALTIES = ["Not recorded"] + SPECIALTIES
# Payer codes have no lookup table in the data, so the codes are shown as they are
# (project guide); most frequent first, a missing code as "Not recorded"
PAYERS = ["Not recorded"] + [p for p in CONFIG["choices"]["payer_code"] if p != "Unknown"]
# Secondary and third diagnoses: the same groups, or not recorded (a missing code)
DIAGNOSIS_OTHER = list(DIAGNOSIS) + ["Not recorded"]
DOSE = ["No", "Steady", "Up", "Down"]


def diagnosis_choice(code):
    """The choice of DIAGNOSIS in the same Strack group as an ICD-9 code."""
    group = icd9_group(code)
    return next(label for label, c in DIAGNOSIS.items() if icd9_group(c) == group)


# The fields of the form, in the order of the page: one for each input of the model
# (`number_outpatient` acts through the total of the year's visits, `n_visits_last_year`)
FORM_FIELDS = [
    "age", "source", "specialty", "payer", "days", "labs", "procedures", "meds", "discharge",
    "inpatient", "emergency", "outpatient",
    "diagnosis", "diagnosis_2", "diagnosis_3", "diagnoses", "insulin", "metformin", "diabetes_med",
]

# Values of a new form: the typical discharge (config.json), so the page opens on it
FORM_DEFAULTS = {
    "age": TYPICAL["age"], "source": "Emergency Room", "specialty": "InternalMedicine",
    "payer": TYPICAL["payer_code"] if TYPICAL["payer_code"] in PAYERS else "Not recorded",
    "days": 4, "labs": 44, "procedures": int(TYPICAL["num_procedures"]), "meds": 15,
    "discharge": "Discharged to home", "inpatient": 0, "emergency": 0, "outpatient": 0,
    "diagnosis": list(DIAGNOSIS)[0], "diagnosis_2": diagnosis_choice(TYPICAL["diag_2"]),
    "diagnosis_3": diagnosis_choice(TYPICAL["diag_3"]), "diagnoses": 8, "insulin": "No",
    "metformin": TYPICAL["metformin"], "diabetes_med": TYPICAL["diabetesMed"],
}


def diabetes_med_value(insulin, metformin, diabetes_med):
    """"Yes" whenever insulin or metformin is prescribed, as in the data, else the answer."""
    return "Yes" if insulin != "No" or metformin != "No" else diabetes_med


def form_row(*answers):
    """One raw discharge (UCI columns) from the answers of the form (FORM_FIELDS order)."""
    a = dict(zip(FORM_FIELDS, answers))
    changed = a["insulin"] in ("Up", "Down") or a["metformin"] in ("Up", "Down")
    return pd.DataFrame([{
        "age": a["age"],
        "discharge_disposition_id": DISCHARGE[a["discharge"]],
        "admission_source_id": SOURCE[a["source"]],
        "admission_type_id": 1 if SOURCE[a["source"]] == 7 else 3,  # emergency or elective
        "payer_code": np.nan if a["payer"] == "Not recorded" else a["payer"],
        "time_in_hospital": int(a["days"]),
        "number_inpatient": int(a["inpatient"]),
        "number_emergency": int(a["emergency"]),
        "number_outpatient": int(a["outpatient"]),
        "num_medications": int(a["meds"]),
        "num_lab_procedures": int(a["labs"]),
        "num_procedures": int(a["procedures"]),
        "number_diagnoses": int(a["diagnoses"]),
        "diag_1": DIAGNOSIS[a["diagnosis"]],
        "diag_2": DIAGNOSIS.get(a["diagnosis_2"], np.nan),
        "diag_3": DIAGNOSIS.get(a["diagnosis_3"], np.nan),
        "insulin": a["insulin"],
        "metformin": a["metformin"],
        "diabetesMed": diabetes_med_value(a["insulin"], a["metformin"], a["diabetes_med"]),
        "change": "Ch" if changed else "No",
        "medical_specialty": np.nan if a["specialty"] == "Not recorded" else a["specialty"],
    }])


# The variables the published model really uses (feature selection, D-038): the others
# are accepted as input but do not change the risk. Older models: all of FEATURES.
MODEL_FEATURES = set(CONFIG.get("model_features", FEATURES))


def unused_inputs_note():
    """One sentence on the data columns the model does not use (empty if it uses all)."""
    if MODEL_FEATURES >= set(FEATURES):
        return ""
    return (
        f"The form asks for every input of the model ({len(MODEL_FEATURES)} variables). "
        "The model does not use the other columns of the data (for example race, gender, "
        "the HbA1c and glucose tests, and the diabetes drugs other than metformin and "
        "insulin), so the form does not ask for them (feature selection, decision log D-038)."
    )


def follow_up_checks(reasons, row):
    """Follow-up checks worth a second look, from the model's own main reasons.

    A check is shown only when one of the 3 largest TreeSHAP reasons of THIS discharge
    raises the risk on the same topic, and the value is above the typical one (median
    of the fitting rows, `config.json`). So the checks are selective and never
    contradict the reasons. They are follow-up items, not treatment advice.

    Args:
        reasons (pandas.Series): Feature -> contribution, largest first.
        row (pandas.Series): The prepared discharge.

    Returns:
        list of (str, str): Bold text and plain text of each check.
    """
    up = {f for f, v in reasons[:3].items() if v > 0}
    raises = lambda *features: bool(up.intersection(features))  # noqa: E731
    typical = lambda col: int(TYPICAL.get(col, 0))  # noqa: E731
    checks = []
    inpatient, emergency = int(row["number_inpatient"]), int(row["number_emergency"])
    if inpatient >= 1 and raises("number_inpatient", "n_visits_last_year"):
        checks.append((f"{inpatient} inpatient stay{'s' if inpatient > 1 else ''} in the previous year.",
                       " In this model, earlier stays raise the risk the most."))
    if emergency >= 1 and raises("number_emergency", "n_visits_last_year"):
        checks.append((f"{emergency} emergency visit{'s' if emergency > 1 else ''} in the previous year.", ""))
    if int(row["discharge_disposition_id"]) != 1 and raises("discharge_disposition_desc"):
        checks.append((f"Discharge to {value_of('discharge_disposition_desc', row)}.",
                       " At the follow-up call, confirm that the planned services started."))
    if str(row["insulin"]) in ("Up", "Down") and raises("insulin", "change", "n_meds_changed"):
        checks.append(("Insulin dose changed during the stay.",
                       " Include it in the follow-up medication check."))
    for col, text, extra in [
        ("time_in_hospital", "days in hospital", ""),
        ("num_medications", "medications during the stay", " Include them in the follow-up medication check."),
        ("number_diagnoses", "diagnoses recorded", ""),
    ]:
        if int(row[col]) > typical(col) and raises(col):
            checks.append((f"{int(row[col])} {text} (typical: {typical(col)}).", extra))
    return checks


def risk_text(risk, decimals=1):
    """The risk as text, capped at MAX_SHOWN ("over 60%")."""
    if risk > MAX_SHOWN:
        return f"over {100 * MAX_SHOWN:.0f}%"
    return f"{100 * risk:.{decimals}f}%"


def value_of(feature, row):
    """The value of one feature of a prepared discharge, as short text."""
    value = row[feature]
    if feature == "age_band_order":
        return f"[{10 * int(value)}-{10 * (int(value) + 1)})"
    if isinstance(value, (int, np.integer, float, np.floating)):
        return f"{int(value)}"
    text = str(value)
    for prefix in ("Discharged/transferred/referred to ", "Discharged/transferred to "):
        text = text.removeprefix(prefix)
    return text if len(text) <= 30 else text[:28] + "…"


# --- Tab 1: one patient -------------------------------------------------------------


def patient_chart(risk, reasons, row):
    """The IBCS page of one patient: the reasons behind the risk.

    The risk against the average is in the answer card above the chart (design.py), so
    the chart shows only what the card cannot: the size and direction of the 8 largest
    TreeSHAP effects. The message names the largest one.
    """
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    labels = [f"{READABLE.get(f, f)}: {value_of(f, row)}" for f in reasons.index]
    values = reasons.to_numpy()
    y = np.arange(len(values))
    for i, v in enumerate(values):
        ax.barh(y[i], v, height=0.6, color=ibcs.BAD if v > 0 else ibcs.GOOD)
        ax.text(v, y[i], (" " if v > 0 else "") + ibcs.fmt_number(v, 2, sign=True)
                + ("" if v > 0 else " "), va="center",
                ha="left" if v > 0 else "right", fontsize=9)
    ax.axvline(0, color=ibcs.AC, linewidth=1.2)
    span = np.abs(values).max() * 1.5
    ax.set_xlim(-span, span)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xticks([])
    ibcs.clean_axes(ax)
    ax.set_title("Red raises the risk, green lowers it", fontsize=9, loc="left", color=ibcs.MUTED)
    top, effect = reasons.index[0], reasons.iloc[0]
    ibcs.page(
        fig,
        f"{READABLE.get(top, top)} ({value_of(top, row)}) {'raises' if effect > 0 else 'lowers'} "
        f"the risk of this discharge the most",
        "One discharge, scored by the published model",
        "Effect of each feature on the risk score", "in log-odds, the 8 largest",
        f"Model {VERSION}; risk {risk_text(risk)}",
    )
    ibcs.footnote(fig, "Effects are TreeSHAP contributions to the model's score: "
                       "associations in the data, not causes.")
    return fig


def score_patient(*answers):
    """Risk, tier, action and reasons for the discharge described by the form."""
    raw = form_row(*answers)
    prepared = prepare_discharges(raw, TYPICAL, MAPPINGS)
    X = prepared[FEATURES]
    risk = float(MODEL.predict_proba(X)[0, 1])
    tier = assign_tiers(raw_scores(MODEL, X), CUTOFFS)[0]
    effect = contributions(inner_pipeline(MODEL), X, FEATURES).drop(columns="bias").iloc[0]
    reasons = effect.reindex(effect.abs().sort_values(ascending=False).index)[:8]
    who, action = TIERS[tier]
    row = prepared.iloc[0]
    drivers = [(f"{READABLE.get(f, f)}: {value_of(f, row)}", bool(v > 0)) for f, v in reasons[:3].items()]
    answer = design.result_card(
        risk_text(risk), tier, who, action, min(risk, MAX_SHOWN) / BASE_RATE, BASE_RATE,
        min(risk, MAX_SHOWN), tier_observed_rate(tier), drivers,
        capped=risk > MAX_SHOWN, max_shown=MAX_SHOWN, checks=follow_up_checks(reasons, row),
    )
    return answer, patient_chart(risk, reasons, prepared.iloc[0])


# --- Tab 2: the worklist ------------------------------------------------------------


def read_discharges(path):
    """Read a CSV in the UCI format ('?' = missing, 'None' = test not performed)."""
    return pd.read_csv(path, keep_default_na=False, na_values=["?"],
                       dtype={"diag_1": str, "diag_2": str, "diag_3": str})


def worklist_chart(n, k, reached, random_reached, observed):
    """IBCS page: readmissions reached by the ranking against a random choice."""
    fig, (ax, axv) = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True,
                                  gridspec_kw={"width_ratios": [3, 1.3], "wspace": 0.05})
    ibcs.bars_h(ax, ["Model ranking", "Random order"], [reached, random_reached],
                decimals=0 if observed else 1, highlight=0, width=0.5)
    ibcs.variance_h(axv, [reached - random_reached, np.nan],
                    decimals=0 if observed else 1, xmax=max(reached, 1) * 0.6)
    axv.set_title("ΔRandom", fontsize=9, loc="left")
    kind = "observed" if observed else "expected"
    # Expected values are sums of risks: whole numbers in the title would round 0.9 to 1
    # and a gain of 0.5 to 0
    d = 0 if observed else 1
    ibcs.page(
        fig,
        f"Calling the {k} discharges with the highest risk ({100 * k / n:.0f}%) would reach "
        f"{reached:.{d}f} readmissions ({kind}): {reached / max(random_reached, 1e-9):.1f}x "
        f"calling at random ({reached - random_reached:+.{d}f})",
        f"{n} uploaded discharges", f"Readmissions < 30 days reached ({kind})",
        "in #, by way of choosing whom to call",
        f"Model {VERSION}; capacity {100 * k / n:.0f}% of the discharges",
    )
    ibcs.footnote(fig, "Observed: the file has the outcome (readmitted). Expected: the "
                       "sum of the calibrated risks of the called discharges. Random: the "
                       "readmission rate of the file times the number of calls.")
    return fig


def build_worklist(file, capacity):
    """Rank the discharges of the file (or of the sample) and cut at the capacity."""
    # A file that cannot be scored gets a readable message, not a stack trace
    try:
        data = read_discharges(file if file else SAMPLE_PATH)
    except Exception as err:
        raise gr.Error(f"The file could not be read as a CSV ({err}).") from err
    if data.empty:
        raise gr.Error("The file has no discharges: one row per discharge is expected.")
    try:
        if "discharge_disposition_id" in data.columns:
            out_of_scope = data["discharge_disposition_id"].astype(int).isin(DEATH_OR_HOSPICE)
        else:  # the column takes its typical value later, never death or hospice
            out_of_scope = pd.Series(False, index=data.index)
        data = data[~out_of_scope].reset_index(drop=True)
        if data.empty:
            raise gr.Error("Every discharge of the file ends in death or hospice: "
                           "they are out of scope, so there is nobody to rank.")
        prepared = prepare_discharges(data, TYPICAL, MAPPINGS)
        X = prepared[FEATURES]
        risk = MODEL.predict_proba(X)[:, 1]
    except gr.Error:
        raise
    except Exception as err:
        raise gr.Error(
            "Some values are not in the UCI format of diabetic_data.csv: ID columns as "
            "integer codes, age as a band such as [70-80), counts as integers, '?' for "
            f"missing values. See the demo guide. Details: {err}"
        ) from err
    raw = raw_scores(MODEL, X)
    effect = contributions(inner_pipeline(MODEL), X, FEATURES).drop(columns="bias")
    n = len(data)
    k = int(np.ceil(capacity / 100 * n))
    order = np.argsort(-raw, kind="stable")
    called = order[:k]
    observed = "readmitted" in data.columns
    if observed:
        outcome = (data["readmitted"] == "<30").to_numpy()
        reached, random_reached = outcome[called].sum(), outcome.mean() * k
    else:
        reached, random_reached = risk[called].sum(), risk.mean() * k
    table = pd.DataFrame({
        "Rank": np.arange(1, k + 1),
        "Encounter": data.loc[called, "encounter_id"].to_numpy()
        if "encounter_id" in data.columns else called + 1,
        "Risk": [risk_text(r) for r in risk[called]],
        "Tier": assign_tiers(raw[called], CUTOFFS),
        "Main reason": [READABLE.get(f, f) for f in effect.iloc[called].idxmax(axis=1)],
        "Age": prepared.loc[called, "age"].to_numpy(),
        "Days in hospital": prepared.loc[called, "time_in_hospital"].to_numpy(),
        "Inpatient stays, previous year": prepared.loc[called, "number_inpatient"].to_numpy(),
    })
    if observed:
        table["Readmitted < 30 days"] = np.where(outcome[called], "yes", "no")
    note = (
        f"**{n} discharges** scored"
        + (f" ({int(out_of_scope.sum())} ending in death or hospice left out)" if out_of_scope.any() else "")
        + f". Call list: the **{k}** with the highest risk ({capacity:.0f}% capacity"
        + (f"; {k} of {n} = {100 * k / n:.0f}% after rounding up" if round(100 * k / n) != round(capacity) else "")
        + f"), reaching **{100 * reached / max(outcome.sum() if observed else risk.sum(), 1e-9):.0f}%** "
        f"of the {'readmissions in the file' if observed else 'expected readmissions'}. The Tier "
        "column does not depend on the capacity: it uses the model's fixed cut-offs (set so that "
        "10% / 20% of past discharges fall in High / Medium), so its shares in this file can differ."
    )
    return note, worklist_chart(n, k, float(reached), float(random_reached), observed), table


# --- Tab 3: the evidence ------------------------------------------------------------


def evidence_markdown():
    """The test results of the published version, as a short table."""
    m, b = METRICS["metrics"], METRICS["baselines"]
    t, r = METRICS["test"], METRICS["reached_at_10pct"]
    return (
        f"### Measured once on {t['encounters']:,} test discharges of {t['patients']:,} "
        f"patients the model never saw ({t['readmissions']:,} readmissions, "
        f"{100 * t['rate']:.1f}%)\n\n"
        "| Ranking method | PR-AUC | ROC-AUC | Readmissions reached with 10% capacity |\n"
        "|---|---:|---:|---:|\n"
        f"| **XGBoost (this model)** | **{m['pr_auc']:.3f}** | **{m['roc_auc']:.3f}** | "
        f"**{r['XGBoost (final)']:,}** |\n"
        f"| Logistic regression | {b['Logistic regression']['pr_auc']:.3f} | "
        f"{b['Logistic regression']['roc_auc']:.3f} | {r['Logistic regression']:,} |\n"
        f"| LACE index (clinical score) | {b['LACE index']['pr_auc']:.3f} | "
        f"{b['LACE index']['roc_auc']:.3f} | {r['LACE index']:,} |\n"
        f"| Random order | {t['rate']:.3f} | 0.500 | {r['Random order']:.0f} |\n\n"
        f"Calibration: mean estimated risk {100 * t['mean_risk']:.1f}% against "
        f"{100 * t['rate']:.1f}% observed. Quality gate (decision log D-032, D-039): passed. "
        f"Model {VERSION}, published by the GitHub pipeline."
    )


FIGURE_HEIGHT = 640  # px; the figures are shown whole inside it (tallest: 1360 x 1056)
FIGURE_FILES = [
    ("01_reached_at_capacity.png", "Model against baselines at 10% capacity"),
    ("02_capture_curve.png", "Readmissions reached by capacity"),
    ("03_calibration.png", "Calibration: observed against estimated"),
    ("04_fairness_high_tier.png", "Fairness: the High tier by group"),
    ("05_risk_drivers.png", "What drives the risk"),
    ("06_model_families_validation.png", "Model families on validation"),
]

ABOUT = f"""
## Readmission risk at discharge, a decision-support prototype

**Question.** At the moment of discharge, which diabetic patients should get extra
follow-up first, when the team can call only some of them?

**What the app does.** It estimates each discharge's risk of an inpatient readmission
within 30 days and ranks the discharges, so that limited follow-up goes first to the
patients most likely to come back. The tiers follow the capacity of the hospital
(High = 10% of discharges, Medium = next 20%), not a fixed threshold.

**Intended use.** Prioritising post-discharge follow-up, with a clinician reviewing
every list. Teaching and demonstration.

**It must not be used for:** diagnosis or treatment decisions; denying or limiting
care; decisions without human review; real patients' data (this is a prototype trained
on 1999-2008 US data); claiming that follow-up prevents readmissions (the model ranks
risk, it does not measure the effect of an intervention).

**What the score cannot say.** It does not decide whether to release or keep a
patient, and it cannot say which treatment to change or which symptoms to watch: the
data shows which recorded factors are linked to coming back within 30 days, nothing
more. Use it to plan follow-up, with a clinician making every call.

**Reading the patient card.** The tier badge names the tier (hover it for its
definition). The bar runs from 0% to {100 * MAX_SHOWN:.0f}%, the highest risk shown as a number,
with a mark at the average discharge. The tier line gives the share of the test
patients of that tier who came back within 30 days. The suggested follow-up is an
example protocol, to be set by the care team. "Worth a second look" appears only when
one of the 3 main reasons of the discharge raises the risk on the same topic (prior
stays, emergency visits, discharge destination, insulin change, days in hospital,
medications, diagnoses); these are follow-up checks, not treatment
advice. The form asks for every input the model uses, in three groups that open with
a click; a new form starts from the typical discharge of the training data.

**Data.** UCI Diabetes 130-US hospitals, 1999-2008 (Strack et al. 2014): 101,766
encounters of 71,518 patients. Encounters ending in death or hospice are excluded
(no readmission can be observed). Patients are split 70 / 15 / 15 into train,
validation and test, stratified on the outcome, never with one patient in two sets.

**Model.** XGBoost with isotonic calibration. A vote of four feature-selection methods
keeps 19 of the 37 prepared features, and the patient form asks for every one of them.
The others (for example race, gender, the HbA1c and glucose tests, and the diabetes drugs
other than metformin and insulin) are not in the form; in a file uploaded to the
worklist they are read but do not change the risk.

**Limits.** Readmissions to hospitals outside the network are recorded as "no"; the
data is 15 to 25 years old; only 3 diagnosis codes per encounter; the model is better
at ranking (PR-AUC {METRICS['metrics']['pr_auc']:.2f}, against {BASE_RATE:.2f} at
random) than at certainty: most High-tier patients are not readmitted. Group results
are in the Evidence tab; older patients' readmissions tend to reach the High tier less
often (18% at 80 and over, 27% overall).

**Project.** NOVA IMS, Enterprise Data Science Bootcamp 2026. Code, decision log and
model card: see the GitHub repository and the model repository `{MODEL_REPO}`.
"""

# --- Help on every input ---------------------------------------------------------------
# One plain-language explanation per input, for readers who are not clinicians (the
# Director, the follow-up team, the audience of a demo). Each input gets elem_id
# "help-<key>"; APP_JS adds an (i) icon to its label, and the text shows on hover, on
# keyboard focus and on tap. Shares of patients are from the raw data
# (docs/data_dictionary.md).
FEATURE_HELP = {
    "age": (
        "The patient's age group, in 10-year bands, as the hospital recorded it: the data "
        "has no exact ages. [70-80) means 70 to 79 years old. The reasons chart shows "
        "whether the age band raised or lowered this patient's estimate."
    ),
    "discharge": (
        "Where the patient goes when leaving the hospital. With previous inpatient "
        "stays, it is one of the two factors that move the risk the most. The less "
        "obvious choices:\n"
        "• Home health service: a nurse or therapist visits the patient at home.\n"
        "• Home IV provider: at home, with drugs or fluids given through a vein "
        "(e.g. antibiotics) by a home-infusion service.\n"
        "• SNF (skilled nursing facility): a care home with nurses day and night.\n"
        "• ICF (intermediate care facility): supervised living, less nursing than an "
        "SNF.\n"
        "• Nursing facility certified under Medicaid only: a care home paid by the US "
        "public insurance for low-income people.\n"
        "• Short term hospital: another acute-care hospital.\n"
        "• Long term care hospital: a hospital for patients who need weeks of care.\n"
        "• Medicare approved swing bed: same hospital, a bed switched from acute care "
        "to nursing care.\n"
        "• Psychiatric distinct part unit: the psychiatric ward of a hospital.\n"
        "• Federal health care facility: e.g. a veterans' hospital.\n"
        "• Left AMA: the patient left against medical advice, before the doctors "
        "agreed to the discharge.\n"
        "• Unknown: not recorded.\n"
        "Death and hospice are not offered: those patients cannot be readmitted, so "
        "the model does not score them."
    ),
    "source": (
        "How the patient arrived at the hospital: through the Emergency Room, sent by "
        "their own doctor (Physician Referral), transferred from another hospital or care "
        "facility, and so on. In this demo, Emergency Room also marks the admission as an "
        "emergency; any other source marks it as planned (elective)."
    ),
    "diagnosis": (
        "The main reason for this hospital stay, grouped into broad families of diseases "
        "(the ICD-9 groups of Strack et al. 2014). Every patient in the data has "
        "diabetes, but it is often not the main reason for the stay: heart failure, "
        "pneumonia or a fracture can be. The code in brackets is the one used for the "
        "estimate."
    ),
    "specialty": (
        "The medical specialty of the doctor who admitted the patient, for example "
        "Internal Medicine, Cardiology or Surgery. Half of the records do not have it: "
        "choose \"Not recorded\" when it is unknown. The model treats a missing specialty "
        "as information of its own, not as an error."
    ),
    "inpatient": (
        "How many times the patient was admitted to a hospital (a stay of at least one "
        "night) in the 12 months before this stay. 0 = no admission; 1 to 10 = the number "
        "of admissions. 2 out of 3 patients in the data have 0. It is the factor that "
        "moves the risk the most: patients already admitted in the past year come back "
        "more often."
    ),
    "emergency": (
        "How many times the patient went to an emergency department in the 12 months "
        "before this stay. 0 = none; 1 to 10 = the number of visits. Nearly 9 out of 10 "
        "patients in the data have 0."
    ),
    "outpatient": (
        "How many outpatient visits the patient had in the 12 months before this stay: "
        "appointments or treatments without an overnight stay. 0 = none; 1 to 10 = the "
        "number of visits. More than 8 out of 10 patients in the data have 0. The model "
        "does not use this count on its own: it adds to the total of visits in the "
        "previous year, which the model uses."
    ),
    "days": (
        "The length of this stay, in days, from admission to discharge: 1 to 14 in the "
        "data. Half of the stays last 4 days or less."
    ),
    "meds": (
        "How many different medicines (by generic name) the patient received during this "
        "stay: all medicines, not only those for diabetes. The typical patient received "
        "15. A higher number often means a more complex patient."
    ),
    "labs": (
        "How many laboratory tests (blood, urine and others) were done during this stay. "
        "The typical patient had 44."
    ),
    "diagnoses": (
        "How many diagnoses (health conditions) were written in the patient's record for "
        "this stay, the main one included. The typical patient has 8, and almost every "
        "record lists at most 9. More diagnoses usually means more health problems at "
        "the same time."
    ),
    "payer": (
        "How the stay was paid: the code of the patient's insurance or payer. The data "
        "does not publish what each code means, so the codes are shown as they are. MC is "
        "the most frequent (53% of the recorded codes). 4 in 10 records have no code: "
        "choose \"Not recorded\"."
    ),
    "procedures": (
        "How many procedures other than laboratory tests were done during this stay (for "
        "example imaging or a minor operation): 0 to 6 in the data. The typical patient "
        "had 1; 46% had none."
    ),
    "diagnosis_2": (
        "The second diagnosis written in the patient's record for this stay, in the same "
        "disease groups as the primary diagnosis. \"Not recorded\" = the record has no "
        "second diagnosis (under 1% of the data)."
    ),
    "diagnosis_3": (
        "The third diagnosis written in the patient's record for this stay, in the same "
        "disease groups. Diabetes is the most frequent here. \"Not recorded\" = the "
        "record has no third diagnosis (about 1% of the data)."
    ),
    "insulin": (
        "What happened to the patient's insulin, the main injected diabetes medicine, "
        "during the stay. No = not prescribed. Steady = prescribed, same dose. Up = dose "
        "increased. Down = dose decreased. The model uses this field."
    ),
    "metformin": (
        "What happened to the patient's metformin, the most common diabetes tablet, "
        "during the stay. No = not prescribed (80% of the data). Steady = prescribed, "
        "same dose. Up = dose increased. Down = dose decreased."
    ),
    "diabetes_med": (
        "Whether the patient was prescribed any diabetes medicine during the stay: "
        "insulin, metformin or one of the 21 other diabetes drugs of the data. 77% of the "
        "patients have Yes. It is set to Yes, and cannot be changed, when insulin or "
        "metformin is prescribed: in the data a patient on either always has Yes."
    ),
    "upload": (
        "A CSV file with one discharge per row, in the format of the UCI file "
        "diabetic_data.csv (see the demo guide). With no file, the list is built from "
        "2,000 real discharges of test patients, with their outcome. Never upload real "
        "patients' data: this is a prototype."
    ),
    "capacity": (
        "How many discharges the team can follow up, as a share of the list: 5% to 30%. "
        "The call list takes that share from the top of the ranking: 10% of 40 "
        "discharges = 4 calls. The Tier column does not depend on this slider: it uses "
        "the fixed cut-offs of the published model (High = the riskiest 10% of all "
        "discharges, Medium = the next 20%)."
    ),
}

APP_CSS = """
.info-tip { display: inline-flex; align-items: center; justify-content: center;
  width: 18px; height: 18px; margin-left: 6px; border-radius: 50%;
  border: 1.5px solid currentColor; font: italic 600 12px/1 Georgia, serif;
  opacity: 0.75; cursor: help; vertical-align: middle; user-select: none; }
.info-tip:hover, .info-tip:focus { opacity: 1; outline: none; }
#feature-tip { position: fixed; z-index: 10000; max-width: 400px; padding: 10px 12px;
  white-space: pre-line;
  border-radius: 6px; background: #1F2328; color: #FAFAF7; font-size: 14px;
  font-family: var(--font, "Source Sans Pro", ui-sans-serif, system-ui, sans-serif);
  line-height: 1.45; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35); display: none;
  pointer-events: none; }
"""

# Runs once when the page loads. Labels are found by elem_id; a MutationObserver adds the
# icons again if Gradio redraws a label. The tip is one fixed box placed next to the
# icon, so no container can clip it. Text is set with textContent, never as HTML.
APP_JS = (
    "() => {\n"
    f"  const HELP = {json.dumps(FEATURE_HELP)};\n"
    """
  const tip = document.createElement('div');
  tip.id = 'feature-tip';
  tip.setAttribute('role', 'tooltip');
  document.body.appendChild(tip);
  let pinned = null;
  function show(icon) {
    tip.textContent = icon.dataset.help;
    tip.style.display = 'block';
    const r = icon.getBoundingClientRect();
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = Math.min(Math.max(8, r.left - 12), window.innerWidth - w - 8);
    let top = r.bottom + 8;
    if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 8);
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }
  function hide() { if (!pinned) tip.style.display = 'none'; }
  function addIcons() {
    for (const [key, text] of Object.entries(HELP)) {
      const root = document.getElementById('help-' + key);
      if (!root) continue;
      const label = root.querySelector(
        '[data-testid="block-info"], [data-testid="block-label"]');
      if (!label || label.querySelector('.info-tip')) continue;
      const icon = document.createElement('span');
      icon.className = 'info-tip';
      icon.textContent = 'i';
      icon.tabIndex = 0;
      icon.setAttribute('role', 'button');
      icon.setAttribute('aria-label', 'About ' + label.textContent.trim() + ': ' + text);
      icon.dataset.help = text;
      icon.addEventListener('mouseenter', () => show(icon));
      icon.addEventListener('mouseleave', hide);
      icon.addEventListener('focus', () => show(icon));
      icon.addEventListener('blur', () => { pinned = null; hide(); });
      icon.addEventListener('click', (e) => {
        e.preventDefault(); e.stopPropagation();
        pinned = pinned === icon ? null : icon;
        if (pinned) show(icon); else tip.style.display = 'none';
      });
      label.appendChild(icon);
    }
  }
  document.addEventListener('scroll', () => { pinned = null; tip.style.display = 'none'; }, true);
  addIcons();
  new MutationObserver(addIcons).observe(document.body, {childList: true, subtree: true});
}
"""
)

# The three example discharges of the form: the fields they do not set keep the typical
# value of FORM_DEFAULTS
EXAMPLE_PATIENTS = {
    name: [{**FORM_DEFAULTS, **values}[f] for f in FORM_FIELDS]
    for name, values in {
        "Low risk": dict(
            age="[50-60)", discharge="Discharged to home", source="Physician Referral",
            days=2, meds=10, labs=30, diagnoses=5, diagnosis=list(DIAGNOSIS)[5],
            insulin="No", specialty="Orthopedics-Reconstructive"),
        "Medium risk": dict(
            age="[70-80)", discharge="Discharged/transferred to home with home health service",
            source="Emergency Room", days=5, inpatient=1, outpatient=1, meds=18, labs=50,
            diagnoses=9, diagnosis=list(DIAGNOSIS)[0], insulin="Steady",
            specialty="InternalMedicine"),
        "High risk": dict(
            age="[70-80)", discharge="Discharged/transferred to SNF", source="Emergency Room",
            days=8, inpatient=4, emergency=2, outpatient=1, meds=25, labs=60, diagnoses=9,
            diagnosis=list(DIAGNOSIS)[0], insulin="Up", specialty="InternalMedicine"),
    }.items()
}

# --- The page ------------------------------------------------------------------------

with gr.Blocks(title="Readmission risk at discharge") as demo:
    gr.HTML(design.hero(VERSION))
    with gr.Tab("Patient at discharge"):
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row(equal_height=True):
                    gr.Markdown("**Try an example:**", elem_classes="try-label")
                    example_buttons = [gr.Button(name, size="sm", variant="secondary", min_width=90)
                                       for name in EXAMPLE_PATIENTS]
                gr.Markdown("<small>The form has one field for each input of the model, in "
                            "three groups: click a group to open it. Hover over (or tap) the "
                            "<b>i</b> next to a field to see what it means and what its values "
                            "mean.</small>")
                d = FORM_DEFAULTS
                with gr.Accordion("Patient and stay (9 fields)", open=False):
                    age = gr.Dropdown(AGE_BANDS, value=d["age"], label="Age band",
                                      elem_id="help-age")
                    source = gr.Dropdown(list(SOURCE), value=d["source"],
                                         label="Admission source", elem_id="help-source")
                    specialty = gr.Dropdown(SPECIALTIES, value=d["specialty"],
                                            label="Admitting specialty",
                                            elem_id="help-specialty")
                    payer = gr.Dropdown(PAYERS, value=d["payer"], label="Payer code",
                                        elem_id="help-payer")
                    days = gr.Slider(1, 14, value=d["days"], step=1, label="Days in hospital",
                                     elem_id="help-days")
                    labs = gr.Slider(1, 120, value=d["labs"], step=1, label="Lab procedures",
                                     elem_id="help-labs")
                    procedures = gr.Slider(0, 6, value=d["procedures"], step=1,
                                           label="Other procedures (not lab tests)",
                                           elem_id="help-procedures")
                    meds = gr.Slider(1, 60, value=d["meds"], step=1,
                                     label="Medications given during the stay",
                                     elem_id="help-meds")
                    discharge = gr.Dropdown(list(DISCHARGE), value=d["discharge"],
                                            label="Discharge destination",
                                            elem_id="help-discharge")
                with gr.Accordion("Visits in the previous year (3 fields)", open=False):
                    inpatient = gr.Slider(0, 10, value=d["inpatient"], step=1,
                                          label="Inpatient stays in the previous year",
                                          elem_id="help-inpatient")
                    emergency = gr.Slider(0, 10, value=d["emergency"], step=1,
                                          label="Emergency visits in the previous year",
                                          elem_id="help-emergency")
                    outpatient = gr.Slider(0, 10, value=d["outpatient"], step=1,
                                           label="Outpatient visits in the previous year",
                                           elem_id="help-outpatient")
                with gr.Accordion("Diagnoses and diabetes medicines (7 fields)", open=False):
                    diagnosis = gr.Dropdown(list(DIAGNOSIS), value=d["diagnosis"],
                                            label="Primary diagnosis group",
                                            elem_id="help-diagnosis")
                    diagnosis_2 = gr.Dropdown(DIAGNOSIS_OTHER, value=d["diagnosis_2"],
                                              label="Secondary diagnosis group",
                                              elem_id="help-diagnosis_2")
                    diagnosis_3 = gr.Dropdown(DIAGNOSIS_OTHER, value=d["diagnosis_3"],
                                              label="Third diagnosis group",
                                              elem_id="help-diagnosis_3")
                    diagnoses = gr.Slider(1, 16, value=d["diagnoses"], step=1,
                                          label="Number of diagnoses recorded",
                                          elem_id="help-diagnoses")
                    insulin = gr.Radio(DOSE, value=d["insulin"], label="Insulin at discharge",
                                       elem_id="help-insulin")
                    metformin = gr.Radio(DOSE, value=d["metformin"],
                                         label="Metformin at discharge",
                                         elem_id="help-metformin")
                    diabetes_med = gr.Radio(["Yes", "No"], value=d["diabetes_med"],
                                            label="Any diabetes medicine prescribed",
                                            elem_id="help-diabetes_med")
                go = gr.Button("Estimate the risk", variant="primary")
                if unused_inputs_note():
                    gr.Markdown(f"<small>{unused_inputs_note()}</small>")
            with gr.Column(scale=3):
                answer = gr.HTML()
                # No Gradio label: its badge would cover the title of the IBCS page
                chart = gr.Plot(label="Risk and reasons", show_label=False)
        fields = dict(
            age=age, source=source, specialty=specialty, payer=payer, days=days, labs=labs,
            procedures=procedures, meds=meds, discharge=discharge, inpatient=inpatient,
            emergency=emergency, outpatient=outpatient, diagnosis=diagnosis,
            diagnosis_2=diagnosis_2, diagnosis_3=diagnosis_3, diagnoses=diagnoses,
            insulin=insulin, metformin=metformin, diabetes_med=diabetes_med,
        )
        inputs = [fields[f] for f in FORM_FIELDS]

        def lock_diabetes_med(insulin_value, metformin_value, current):
            """Yes and locked while insulin or metformin is prescribed, free otherwise."""
            on_drug = insulin_value != "No" or metformin_value != "No"
            return gr.Radio(value="Yes" if on_drug else current, interactive=not on_drug)

        for drug in (insulin, metformin):
            drug.change(lock_diabetes_med, [insulin, metformin, diabetes_med], diabetes_med)
        for button, row in zip(example_buttons, EXAMPLE_PATIENTS.values()):
            # Fill the form with the example, then score it (the same as pressing the button)
            button.click(lambda r=row: list(r), None, inputs).then(
                score_patient, inputs, [answer, chart])
        gr.Markdown(f"<small>{FOOTNOTE}</small>")
        go.click(score_patient, inputs, [answer, chart])
        demo.load(score_patient, inputs, [answer, chart])

    with gr.Tab("Discharge worklist"):
        gr.Markdown(
            "Upload today's discharges as a CSV in the UCI format (the columns of "
            "`diabetic_data.csv`; `?` for missing values), or use 2,000 sample "
            "discharges from the test patients. Columns that are missing take a "
            "typical value; a `readmitted` column, if present, shows what the list "
            "would really have caught. To try an upload, pick one of the example "
            "files below: synthetic discharges, recombined from parts of different "
            "training records, without the outcome."
        )
        with gr.Row():
            upload = gr.File(file_types=[".csv"], label="Discharges (CSV, optional)",
                             elem_id="help-upload")
            capacity = gr.Slider(5, 30, value=10, step=1,
                                 label="Follow-up capacity, % of discharges",
                                 elem_id="help-capacity")
        gr.Examples(
            examples=[[str(EXAMPLES / name)] for name in EXAMPLE_FILES
                      if (EXAMPLES / name).exists()],
            inputs=[upload],
            label="Example files (synthetic): one ward in one month (300), the hospital "
                  "in one week (1,000) and in one month (4,000), a file with only 10 "
                  "columns (300)",
        )
        run = gr.Button("Build the call list", variant="primary")
        summary = gr.Markdown()
        list_chart = gr.Plot(label="Readmissions reached", show_label=False)
        table = gr.Dataframe(label="Call list, highest risk first", wrap=True)
        gr.Markdown(f"<small>{FOOTNOTE}</small>")
        run.click(build_worklist, [upload, capacity], [summary, list_chart, table])

    with gr.Tab("Evidence"):
        gr.Markdown(evidence_markdown())
        for name, caption in FIGURE_FILES:
            if (FIGURES / name).exists():
                # The caption above the image: a label badge would cover the IBCS title
                gr.Markdown(f"**{caption}**")
                # A fixed height reserves the space before the picture loads: inside the
                # Space's iframe, an image of unknown height at the bottom of the page was
                # never loaded, and the page ended at its top edge
                gr.Image(str(FIGURES / name), label=caption, show_label=False,
                         buttons=["download"], height=FIGURE_HEIGHT)
    with gr.Tab("About"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch(theme=design.THEME, css=design.CSS + APP_CSS, js=APP_JS)
