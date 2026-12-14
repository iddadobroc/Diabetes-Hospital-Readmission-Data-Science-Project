"""Write synthetic discharge files for the worklist tab of the app (space/examples/).

The worklist accepts a CSV of discharges in the UCI format. To try an upload without
real records, this script builds synthetic discharges: each one takes each block of
columns below from a **different** randomly chosen encounter, so that no row is a real
encounter, while the columns that belong together stay consistent (e.g. the drugs with
`change` and `diabetesMed`, so `change == "Ch"` implies `diabetesMed == "Yes"`). The
stay, the visits of the previous year and the diagnoses form one block: the model's
risk rests on how they go together, and drawing them apart made the ranking look
weaker than on real discharges (lift at 10% capacity 2.25 instead of 2.48).

The files hold hundreds of discharges: with a few dozen, a 10% capacity means three or
four calls and every expected count is a fraction of one readmission.

Only encounters of the **training** patients are used (frozen split, D-039), and the
outcome is never read: the files have no `readmitted` column, so the app reports the
expected readmissions (sum of the calibrated risks), not observed ones.

    python scripts/fetch_data.py
    python scripts/make_demo_discharges.py

Output (committed, uploaded to the Space with the `space/` folder):

| file | rows | columns |
|---|---:|---|
| `ward_one_month.csv` | 300 | every UCI column except `patient_nbr` and `readmitted` |
| `hospital_one_week.csv` | 1,000 | the same |
| `hospital_one_month.csv` | 4,000 | the same |
| `minimal_columns.csv` | 300 | 10 columns: the others take a typical value in the app |
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_prep import add_mapping_descriptions, load_mappings, load_raw  # noqa: E402
from features import MEDICATIONS, clean  # noqa: E402
from final_model import split  # noqa: E402

OUT = ROOT / "space" / "examples"
SEED = 2026

# Columns that are drawn together, from one encounter per block
BLOCKS = {
    "demographics": ["race", "gender", "age", "weight", "payer_code"],
    "stay, history and diagnoses": [
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
        "medical_specialty",
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_diagnoses",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "diag_1",
        "diag_2",
        "diag_3",
    ],
    "labs": ["max_glu_serum", "A1Cresult"],
    "medications": MEDICATIONS + ["change", "diabetesMed"],
}
MINIMAL = [
    "encounter_id",
    "age",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "number_inpatient",
    "number_emergency",
    "num_medications",
    "diag_1",
    "insulin",
]
FILES = {
    "ward_one_month.csv": ("WARD", 300),
    "hospital_one_week.csv": ("WEEK", 1000),
    "hospital_one_month.csv": ("MONTH", 4000),
}
MINIMAL_FILE, MINIMAL_ROWS = "minimal_columns.csv", 300


def synthetic(pool, n, rng, prefix):
    """`n` synthetic discharges, each block of columns from another row of `pool`."""
    parts = []
    for columns in BLOCKS.values():
        rows = rng.choice(len(pool), size=n, replace=True)
        parts.append(pool.iloc[rows][columns].reset_index(drop=True))
    out = pd.concat(parts, axis=1)
    out.insert(0, "encounter_id", [f"{prefix}-{i:04d}" for i in range(1, n + 1)])
    return out


def main():
    """Write the four example files of space/examples/."""
    raw = load_raw()
    # The split of the deployed model (D-039), fingerprints checked by `split`
    train, _, _ = split(clean(add_mapping_descriptions(raw, load_mappings())))
    # Raw UCI values of the training encounters (death and hospice already removed)
    pool = raw[raw["encounter_id"].isin(train["encounter_id"])].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["encounter_id"] + [c for block in BLOCKS.values() for c in block]
    for name, (prefix, n) in FILES.items():
        data = synthetic(pool, n, rng, prefix)[columns]
        data.to_csv(OUT / name, index=False, na_rep="?")  # UCI format
        print(f"{name}: {len(data)} rows, {data.shape[1]} columns")
    data = synthetic(pool, MINIMAL_ROWS, rng, "MINI")[MINIMAL]
    data.to_csv(OUT / MINIMAL_FILE, index=False, na_rep="?")
    print(f"{MINIMAL_FILE}: {len(data)} rows, {data.shape[1]} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
