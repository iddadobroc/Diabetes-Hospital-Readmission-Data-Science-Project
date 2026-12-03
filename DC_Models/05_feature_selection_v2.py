# %% [markdown]
# # 05 — Feature selection on the training rows of the 70/15/15 split (D-039)
#
# Step 1 of the protocol of D-039. The four methods of D-038 (`src/selection.py`, Luís
# Alcaide's consensus: filter, L1, recursive elimination, random forest) vote on the
# **training rows of the new split only**. The validation and test rows are deleted
# right after the fingerprints are checked.
#
# This notebook is **descriptive: it decides nothing.** Whether the model uses the
# selection, and with how many votes (`min_votes` 3 or 4), is decided in
# `06_model_exploration_v2`: `min_votes` is searched there like any hyperparameter on
# the grouped CV of the training rows, and the two arms (all 37 features against the
# selection) are compared on validation with the non-inferiority rule of D-039.
#
# | Stage | What | Data |
# |---|---|---|
# | 1 | Data, the 70/15/15 split, fingerprints; validation and test deleted | all, then train |
# | 2 | The voting table on all the training rows (slides "09", p. 40) | train |
# | 3 | Stability: the vote again inside each of the 5 grouped folds | train |
# | 4 | Saved tables | — |
#
# The votes of Stage 3 are memoised in `.cache/selection` (gitignored): the folds are
# the ones of the searches of `06`, so `06` reuses them instead of voting again.

# %% [markdown]
# ## Stage 1. Data and the split

# %%
import sys
import time
from pathlib import Path

PROJECT = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "data_prep.py").exists()
)
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from data_prep import add_mapping_descriptions, load_mappings, load_raw
from features import (
    CATEGORICAL,
    GROUP,
    NUMERIC,
    SPLIT_V2_FINGERPRINTS,
    SPLIT_V2_SEED,
    TARGET,
    clean,
    fingerprint,
    split_stratified_by_patient,
)
from selection import KEEP, METHODS, cached_vote, select

SEED = 42  # models and folds; the split has its own seed (SPLIT_V2_SEED)
CACHE = str(PROJECT / ".cache" / "selection")
OUT = PROJECT / "reports" / "feature_selection_v2"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)

df = clean(add_mapping_descriptions(load_raw(), load_mappings()))
train, val, test = split_stratified_by_patient(df, SPLIT_V2_SEED)
found = dict(zip(["train", "validation", "test"], map(fingerprint, (train, val, test))))
assert found == SPLIT_V2_FINGERPRINTS, found
sizes = {name: len(part) for name, part in zip(found, (train, val, test))}
del val, test, df  # from here on, only the training rows exist

X = train[NUMERIC + CATEGORICAL]
y = np.asarray(train[TARGET])
patients = train[GROUP]
print(sizes)
print(f"Training rows: {len(X):,} encounters, {patients.nunique():,} patients, "
      f"<30 rate {y.mean():.4f}")  # fmt: skip

# %% [markdown]
# ## Stage 2. The voting table on all the training rows
#
# One row per variable: each method's score and its 0/1 vote, and the total (0 to 4).
# The slides' rule (09, p. 40): 4 votes include, 3 votes "check if inclusion increases
# performance", 2 or fewer do not include.

# %%
start = time.time()
table = cached_vote(CACHE)(X, y, NUMERIC, CATEGORICAL, KEEP)
print(f"Vote on {len(X):,} rows: {time.time() - start:.0f} s")
kept = {m: select(table, X, m, NUMERIC) for m in (4, 3)}
table["decision"] = np.select(
    [table["votes"] == 4, table["votes"] == 3], ["include", "test"], "exclude"
)
show = ["type", "levels", "effect", "l1_weight", "rfe_round", "forest_importance"]
show += [f"{m}_vote" for m in METHODS] + ["votes", "decision"]
table[show].sort_values(["votes", "effect"], ascending=False).round(4)

# %%
pd.DataFrame(
    {
        "variables": [len(kept[4]), len(kept[3]), len(table)],
        "kept": [", ".join(kept[4]), ", ".join(kept[3]), "all"],
    },
    index=["4 votes", "3 or more votes", "all features"],
)

# %% [markdown]
# ## Stage 3. Stability across the 5 grouped folds
#
# The same vote, run again on the fitting rows of each fold of
# `StratifiedGroupKFold(5, shuffle=True, random_state=42)` grouped on the patient: the
# folds of the searches of `06`. A variable kept in 5 of 5 folds is a stable choice; one
# kept in 1 or 2 depends on the luck of the rows.

# %%
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
per_fold = []
for fold, (fit_idx, _) in enumerate(folds.split(X, y, groups=patients), start=1):
    start = time.time()
    votes = cached_vote(CACHE)(X.iloc[fit_idx], y[fit_idx], NUMERIC, CATEGORICAL, KEEP)
    for m in (4, 3):
        chosen = select(votes, X.iloc[fit_idx], m, NUMERIC)
        per_fold.append({"fold": fold, "min_votes": m, "kept": chosen})
    print(f"fold {fold}: {time.time() - start:.0f} s")

stability = pd.DataFrame(
    {
        f"folds kept, {m}+ votes": pd.Series(
            {
                f: sum(f in r["kept"] for r in per_fold if r["min_votes"] == m)
                for f in table.index
            }
        )
        for m in (4, 3)
    }
)
stability["votes, all rows"] = table["votes"]
stability.sort_values(list(stability.columns[::-1]), ascending=False)

# %%
unstable = stability[
    stability.iloc[:, :2].apply(lambda c: c.between(1, 4)).any(axis=1)
].index.tolist()
print("Variables kept in some folds only:", unstable)
print(
    "Variables per fold:",
    {m: [len(r["kept"]) for r in per_fold if r["min_votes"] == m] for m in (4, 3)},
)

# %% [markdown]
# ## Stage 4. Saved tables
#
# `reports/feature_selection_v2/votes.csv` (Stage 2) and `stability.csv` (Stage 3). They
# describe the training rows; the model does not read them (the selection is learned
# again inside every fit, D-014).

# %%
table[show].to_csv(OUT / "votes.csv")
stability.to_csv(OUT / "stability.csv")
sorted(p.name for p in OUT.iterdir())
