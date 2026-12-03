# %% [markdown]
# # 08 — The v1 and v2 recipes compared by repeated grouped cross-validation (D-039)
#
# **An extra measurement, after the decision.** The v2 recipe of D-039 was frozen and
# its test set opened once (`07_final_model_v2`). On those test patients it reached 442
# readmissions with capacity for 10% of the discharges, against 430 for the v1 recipe
# refitted on the same rows: a paired difference whose interval includes 0. One test
# set is one sample of patients. This notebook asks the same question on many samples:
# both frozen recipes are scored fold by fold on **train + validation only**, with 5
# repetitions of a 5-fold `StratifiedGroupKFold` grouped on the patient (25 paired
# comparisons). The test set is deleted after the fingerprints are checked.
#
# Nothing is chosen here: the recipes are those of `src/final_model.py`
# (`FINAL_PARAMS_V1` on all 37 features; `build_pipeline()`, the selection with 3 votes
# and `FINAL_PARAMS`), both on one thread (D-034). The result is reported in D-039.
#
# | Stage | What | Data |
# |---|---|---|
# | 1 | Data, the frozen split; test deleted | train + validation |
# | 2 | 25 paired fits: 5 repetitions × 5 grouped folds | train + validation |
# | 3 | Paired differences, folds won, corrected interval | — |
#
# **The interval.** The 25 differences are not independent: the folds of one
# repetition share their fitting rows, and the repetitions reuse the same patients. A
# plain t-interval on 25 values would be too narrow. The corrected repeated k-fold
# t-test of Nadeau and Bengio (2003), as described by Bouckaert and Frank (2004),
# inflates the variance by (1/25 + n_test/n_train) instead of 1/25.

# %%
import os
import sys
import time
from pathlib import Path

PROJECT = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "data_prep.py").exists()
)
sys.path.insert(0, str(PROJECT / "src"))
os.environ["PYTHONPATH"] = str(PROJECT / "src")  # for the parallel workers

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

import final_model
from data_prep import add_mapping_descriptions, load_mappings, load_raw
from evaluation import scores
from features import FEATURES, GROUP, TARGET, clean
from final_model import FINAL_PARAMS_V1, SEED, build_pipeline
from preprocessing import make_pipeline

final_model.VOTE_CACHE = str(PROJECT / ".cache" / "selection")
OUT = PROJECT / "reports" / "repeated_cv_v1_vs_v2.csv"
REPEATS, FOLDS = 5, 5
pd.set_option("display.precision", 4)

# %% [markdown]
# ## Stage 1. Data and the frozen split

# %%
df = clean(add_mapping_descriptions(load_raw(), load_mappings()))
train, val, test = final_model.split(df)  # fingerprints checked
del test, df  # the test set is not read by this notebook
dev = pd.concat([train, val]).reset_index(drop=True)
X, y, groups = dev[FEATURES], dev[TARGET], dev[GROUP]
print(f"train + validation: {len(dev):,} encounters of {groups.nunique():,} patients")

# %% [markdown]
# ## Stage 2. 25 paired fits
# In every fold both recipes are fitted on the same fitting rows and scored on the
# same held-out patients. The ranking metrics are those of D-016 (PR-AUC, ROC-AUC,
# recall in the top 10%) plus the readmissions reached by calling the riskiest 10% of
# the held-out discharges. The fits run in parallel, each XGBoost on one thread.

# %%
RECIPES = {
    "v1": make_pipeline(
        "onehot",
        XGBClassifier(
            **FINAL_PARAMS_V1, tree_method="hist", random_state=SEED, n_jobs=1
        ),
    ),
    "v2": build_pipeline(SEED),
}


def one_fold(repeat, fold, fit_idx, out_idx):
    """Fit both recipes on the fitting rows of one fold, score the held-out patients."""
    assert not set(groups.iloc[fit_idx]) & set(groups.iloc[out_idx])
    rows = []
    y_out = y.iloc[out_idx].to_numpy()
    k = int(np.ceil(0.10 * len(out_idx)))
    for name, pipe in RECIPES.items():
        model = clone(pipe).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        p = model.predict_proba(X.iloc[out_idx])[:, 1]
        s = scores(y_out, p)
        rows.append(
            {
                "repeat": repeat,
                "fold": fold,
                "recipe": name,
                "pr_auc": s["pr_auc"],
                "roc_auc": s["roc_auc"],
                "recall_top10": s["recall_top10"],
                "reached_top10": int(y_out[np.argsort(-p, kind="stable")[:k]].sum()),
                "readmissions": int(y_out.sum()),
                "calls": k,
                "n_fit": len(fit_idx),
                "n_out": len(out_idx),
            }
        )
    return rows


jobs = []
for repeat in range(REPEATS):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
    for fold, (fit_idx, out_idx) in enumerate(cv.split(X, y, groups), start=1):
        jobs.append((repeat + 1, fold, fit_idx, out_idx))

start = time.time()
results = Parallel(n_jobs=6)(delayed(one_fold)(*job) for job in jobs)
cv = pd.DataFrame([row for rows in results for row in rows])
cv.to_csv(OUT, index=False)
print(f"{len(jobs)} folds in {(time.time() - start) / 60:.0f} minutes")
cv.groupby("recipe")[["pr_auc", "roc_auc", "recall_top10", "reached_top10"]].agg(
    ["mean", "std"]
)

# %% [markdown]
# ## Stage 3. Paired differences (v2 − v1)
# For each metric: the mean difference over the 25 folds, the folds in which v2 is
# ahead, and the corrected 95% interval. Readmissions reached are also scaled to the
# test set of `07` (1,491 calls, 1,698 readmissions), to read them in the same unit.

# %%
wide = cv.pivot_table(
    index=["repeat", "fold"],
    columns="recipe",
    values=["pr_auc", "roc_auc", "recall_top10", "reached_top10"],
)
ratio = (cv["n_out"] / cv["n_fit"]).mean()
n = len(wide)
rows = {}
for metric in ["pr_auc", "roc_auc", "recall_top10", "reached_top10"]:
    d = wide[(metric, "v2")] - wide[(metric, "v1")]
    se = np.sqrt((1 / n + ratio) * d.var(ddof=1))
    t = stats.t.ppf(0.975, n - 1)
    rows[metric] = {
        "v1 mean": wide[(metric, "v1")].mean(),
        "v2 mean": wide[(metric, "v2")].mean(),
        "mean difference": d.mean(),
        "folds v2 ahead (of 25)": int((d > 0).sum()),
        "folds tied": int((d == 0).sum()),
        "low (corrected 95%)": d.mean() - t * se,
        "high (corrected 95%)": d.mean() + t * se,
        "p (corrected, two-sided)": 2 * stats.t.sf(abs(d.mean() / se), n - 1),
    }
summary = pd.DataFrame(rows).T
summary

# %%
per_fold = wide["recall_top10"]["v2"] - wide["recall_top10"]["v1"]
scaled = (
    1698
    * summary.loc[
        "recall_top10",
        ["mean difference", "low (corrected 95%)", "high (corrected 95%)"],
    ]
)
print(
    "Readmissions reached with 1,491 calls (the test set of 07), v2 − v1: "
    f"{scaled.iloc[0]:+.1f} ({scaled.iloc[1]:+.1f} to {scaled.iloc[2]:+.1f})"
)
print(
    f"Per fold, v2 − v1 recall in the top 10%: min {per_fold.min():+.4f}, "
    f"max {per_fold.max():+.4f}"
)
