# %% [markdown]
# # 06 — Model exploration on the 70/15/15 split, with and without feature selection (D-039)
#
# Steps 2 to 5 of the protocol of D-039, written and committed before this notebook was
# run. The test set is deleted right after the fingerprints are checked: this notebook
# reads the training rows (searches, cross-validation) and the validation rows
# (comparisons) only.
#
# | Stage | What | Data |
# |---|---|---|
# | 1 | Data, the 70/15/15 split, fingerprints; test deleted | all, then train + validation |
# | 2 | The search template and the results log | — |
# | 3 | **Phase A**: every family of `02_model_exploration`, all 37 features | grouped CV of train → validation |
# | 4 | **Choice of the family**: fold by fold on train + validation, 5 seeds | train + validation |
# | 5 | **Phase B**: the shortlist again, with the feature selection of D-038 | grouped CV of train → validation |
# | 6 | **Choice of the features**: 5 seeds and a paired patient bootstrap | train → validation |
# | 7 | The chosen recipe, saved for `07_final_model_v2` | — |
#
# The families, first versions, search spaces and numbers of combinations are those of
# `02_model_exploration`, moved to `src/search.py` so that both arms (all 37 features,
# and the selection) come from one definition. The leakage rules are those of 02:
# every search and CV refits the whole pipeline (preprocessing and selection included)
# inside each grouped fold (D-014), with `groups=` the patient; no early stopping, no
# `validation_split`, no stacking (D-017).

# %% [markdown]
# ## Stage 1. Data and the split

# %%
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

PROJECT = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "data_prep.py").exists()
)
sys.path.insert(0, str(PROJECT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

import search
from data_prep import add_mapping_descriptions, load_mappings, load_raw
from evaluation import (
    cv_summary,
    grouped_cv_scores,
    leaderboard,
    paired_patient_bootstrap,
    scores,
)
from features import (
    FEATURES,
    GROUP,
    SPLIT_V2_FINGERPRINTS,
    SPLIT_V2_SEED,
    TARGET,
    clean,
    fingerprint,
    split_stratified_by_patient,
)
from models import with_seed

SEED = 42  # models, folds and searches; the split has its own seed (SPLIT_V2_SEED)
CACHE = str(PROJECT / ".cache" / "selection")  # memoised votes (gitignored)
LOG = PROJECT / "reports" / "experiments-readmission-dc-v2.csv"
RECIPE = PROJECT / "reports" / "model_selection_v2.json"
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)

df = clean(add_mapping_descriptions(load_raw(), load_mappings()))
train, val, test = split_stratified_by_patient(df, SPLIT_V2_SEED)
found = dict(zip(["train", "validation", "test"], map(fingerprint, (train, val, test))))
assert found == SPLIT_V2_FINGERPRINTS, found
n_test = len(test)
del test, df  # the test set is closed until 07_final_model_v2, Stage 7

X_train, y_train, g_train = train[FEATURES], train[TARGET], train[GROUP]
X_val, y_val, g_val = val[FEATURES], val[TARGET], val[GROUP]
pd.DataFrame(
    {
        "encounters": [len(train), len(val), n_test],
        "patients": [train[GROUP].nunique(), val[GROUP].nunique(), np.nan],
        "readmitted_30_rate": [y_train.mean(), y_val.mean(), np.nan],
    },
    index=["train", "validation", "test (closed)"],
).round(4)

# %% [markdown]
# ## Stage 2. The search template and the results log
#
# `CV` is the only splitter of the searches: grouped on the patient and stratified on
# the target. `run` fits one pipeline on the training rows and logs a train row and a
# validation row; `tune` runs a random search on `CV` with `groups=g_train`, then `run`s
# the best combination. Every row of the log records its arm: `all 37` or `selection`.

# %%
CV = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
today = date.today().isoformat()
results, pipelines, searches = [], {}, {}


def show():
    """The raw results log."""
    return pd.DataFrame(results)


def board(family=None):
    """The results log as a ranking of the models on validation."""
    return leaderboard(show(), y_val.mean(), family)


def run(name, pipe, family, arm, note=""):
    """Fit one pipeline on train, score it on train and validation, log both rows."""
    start = time.time()
    model = clone(pipe).fit(X_train, y_train)
    seconds = time.time() - start
    pipelines[name] = pipe
    for dataset, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
        p = model.predict_proba(X)[:, 1]
        row = {"date": today, "model": name, "family": family, "arm": arm}
        results.append(
            row | {"dataset": dataset} | scores(y, p) | {"fit_seconds": seconds}
            | {"note": note}
        )  # fmt: skip
    return model


def tune(name, spec, arm):
    """Random search on the grouped CV of the training rows, then `run` the best.

    Args:
        name (str): The model name in the log.
        spec (dict): One entry of `search.families`: `pipe`, `space`, `n_iter`,
            `family`.
        arm (str): "all 37" or "selection".

    Returns:
        Pipeline: The unfitted pipeline with the best combination.
    """
    pipe, space, n_iter = spec["pipe"], spec["space"], spec["n_iter"]
    if n_iter == 0:
        run(name, pipe, spec["family"], arm, note="not tuned")
        return pipe
    start = time.time()
    found = RandomizedSearchCV(
        pipe,
        param_distributions=space,
        n_iter=n_iter,
        scoring="average_precision",
        cv=CV,
        refit=False,
        random_state=SEED,
    ).fit(X_train, y_train, groups=g_train)
    searches[name] = found
    best = clone(pipe).set_params(**found.best_params_)
    run(name, best, spec["family"], arm, note=f"random search {n_iter}")
    readable = {
        "CV PR-AUC (train, best)": f"{found.best_score_:.4f}",
        "Validation PR-AUC": f"{results[-1]['pr_auc']:.4f}",
        "Search minutes": f"{(time.time() - start) / 60:.1f}",
    } | {k: f"{v:.4g}" if isinstance(v, float) else str(v)
         for k, v in found.best_params_.items()}  # fmt: skip
    print(name, readable)
    return best


# %% [markdown]
# ## Stage 3. Phase A: every family, all 37 features
#
# The two baselines of 02, then every family of 02 in the same order, with the same
# first versions, spaces and numbers of combinations (`search.N_ITER`). The soft-voting
# ensemble averages the best model (on validation) of the three best families, as in
# 02 (5.11). Running time: about an hour on a 12-core laptop.

# %%
ratio = (y_train == 0).sum() / (y_train == 1).sum()
for name, (pipe, family) in search.baselines(SEED).items():
    run(name, pipe, family, "all 37", note="baseline")

ALL = search.families(SEED, ratio)
for name, spec in ALL.items():
    tune(name, spec, "all 37")
board()

# %%
on_val = show().query("dataset == 'validation' and note != 'baseline'")
best_per_family = (
    on_val.sort_values("pr_auc", ascending=False).groupby("family").head(1)
)
members = list(best_per_family["model"][:3])
ENSEMBLE = "Soft-voting ensemble"
run(
    ENSEMBLE,
    VotingClassifier(
        [(f"m{i}", pipelines[n]) for i, n in enumerate(members)], voting="soft"
    ),
    "ensemble",
    "all 37",
    note=" + ".join(members),
)
print("Ensemble members:", members)
board()

# %% [markdown]
# ## Stage 4. Choice of the family
#
# Rule of D-039 (from D-015 and D-019), written before this run: the 3 best models on
# validation, tuned XGBoost (the deployed family) and the logistic regression baseline
# are scored fold by fold on **train + validation** (5 grouped folds, the pipeline
# refitted in each). Tuned XGBoost stays unless another model beats it in at least 4
# of 5 folds **and** by at least 0.005 mean PR-AUC; if several do, the highest mean.

# %%
REFERENCE, BASELINE = "XGBoost (tuned)", "Logistic regression (baseline)"
ranking = show().query("dataset == 'validation'").sort_values("pr_auc", ascending=False)
shortlist = list(ranking["model"][:3])
for name in (REFERENCE, BASELINE):
    if name not in shortlist:
        shortlist.append(name)
print("Fold by fold on train + validation:", shortlist)

dev = pd.concat([train, val])
X_dev, y_dev, g_dev = dev[FEATURES], dev[TARGET], dev[GROUP]
cv = pd.concat(
    [
        grouped_cv_scores(pipelines[n], X_dev, y_dev, g_dev, CV).assign(model=n)
        for n in shortlist
    ]
)
cv_summary(cv)

# %%
by_fold = cv.pivot(index="fold", columns="model", values="pr_auc")
gain = by_fold.sub(by_fold[REFERENCE], axis=0).drop(columns=REFERENCE)
rule = pd.DataFrame(
    {
        f"Folds above {REFERENCE} (of 5)": (gain > 0).sum(),
        "Mean PR-AUC gain": gain.mean(),
    }
)
rule["Replaces XGBoost"] = (rule.iloc[:, 0] >= 4) & (rule["Mean PR-AUC gain"] >= 0.005)
winners = rule[rule["Replaces XGBoost"]].sort_values(
    "Mean PR-AUC gain", ascending=False
)
CHOSEN = winners.index[0] if len(winners) else REFERENCE
print("Chosen family:", CHOSEN)
rule.round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
for name in by_fold.mean().sort_values(ascending=False).index:
    ax.plot(by_fold.index, by_fold[name], marker="o", linewidth=2, label=name)
ax.set_xticks(by_fold.index)
ax.set_xlabel("fold")
ax.set_ylabel("PR-AUC")
ax.set_title("PR-AUC of each model in each fold (train + validation)", loc="left")
ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, 0.5))
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.grid(axis="y", alpha=0.3)
plt.show()

# %% [markdown]
# **Seed check (as in 02).** The same models refitted on the training rows with 5 seeds
# and scored on validation: a gap smaller than the spread across seeds is luck.

# %%
SEEDS = [SEED + i for i in range(5)]


def by_seeds(names):
    """Validation PR-AUC of each model with 5 seeds (same rows, only the seeds change)."""
    rows = []
    for name in names:
        for seed in SEEDS:
            model = with_seed(pipelines[name], seed).fit(X_train, y_train)
            p = model.predict_proba(X_val)[:, 1]
            rows.append(
                {"model": name, "seed": seed, "pr_auc": scores(y_val, p)["pr_auc"]}
            )
    return pd.DataFrame(rows).pivot(index="seed", columns="model", values="pr_auc")


seeds_a = by_seeds(shortlist)
seeds_a.agg(["mean", "std", "min", "max"]).T.sort_values("mean", ascending=False).round(
    4
)

# %% [markdown]
# ## Stage 5. Phase B: the shortlist again, with the feature selection
#
# The chosen family and the other single models of the shortlist (not the baseline)
# are searched again with `SelectedPreprocessor` as their `prep` step: the four
# methods of D-038 vote on the fitting rows of every fit, and the search also chooses
# `min_votes` (3 or 4). Same number of combinations (2 for an untuned family). If the
# chosen family is the ensemble, its selection arm averages its members' selection
# arms. The votes are memoised (`.cache/selection`), so each set of rows is voted on
# once.

# %%
SEL = search.families(SEED, ratio, select=True, cache=CACHE)
singles = [n for n in shortlist if n in SEL]
needed = singles + (
    [m for m in members if m not in singles] if CHOSEN == ENSEMBLE else []
)
for name in needed:
    tune(f"{name} + selection", SEL[name], "selection")
if CHOSEN == ENSEMBLE:
    run(
        f"{ENSEMBLE} + selection",
        VotingClassifier(
            [(f"m{i}", pipelines[f"{n} + selection"]) for i, n in enumerate(members)],
            voting="soft",
        ),
        "ensemble",
        "selection",
        note=" + ".join(members),
    )
show().query("dataset == 'validation'").pivot_table(
    index="model", columns="arm", values="pr_auc"
).round(4)

# %% [markdown]
# **Variables kept by the selection arm, fitted on all the training rows** (for each
# single model of Phase B: its `min_votes` and the kept list).

# %%
kept = {}
for name in needed:
    fitted = clone(pipelines[f"{name} + selection"]).fit(X_train, y_train)
    prep = fitted.named_steps["prep"]
    kept[name] = {"min_votes": prep.min_votes, "n": len(prep.kept_), "kept": prep.kept_}
pd.DataFrame(kept).T

# %% [markdown]
# ## Stage 6. Choice of the features (non-inferiority)
#
# Rule of D-039, agreed before this run: for the chosen family, the selection is
# adopted if the 95% interval of PR-AUC(selection) − PR-AUC(all 37) has its lower end
# above −0.005 (paired patient bootstrap on validation, 1,000 resamples, seed-42
# predictions) **and** the 5-seed mean difference is above −0.005. Otherwise all 37
# features stay.

# %%
arms = {"all 37": CHOSEN, "selection": f"{CHOSEN} + selection"}
seeds_b = by_seeds(list(arms.values()))
seed_diff = seeds_b[arms["selection"]] - seeds_b[arms["all 37"]]
pred = {
    arm: clone(pipelines[name]).fit(X_train, y_train).predict_proba(X_val)[:, 1]
    for arm, name in arms.items()
}
boot = paired_patient_bootstrap(y_val, pred["selection"], pred["all 37"], g_val)
ADOPT_SELECTION = bool(boot.loc["pr_auc", "low"] > -0.005 and seed_diff.mean() > -0.005)
print(f"5-seed PR-AUC: all 37 {seeds_b[arms['all 37']].mean():.4f} ± "
      f"{seeds_b[arms['all 37']].std():.4f}, selection "
      f"{seeds_b[arms['selection']].mean():.4f} ± {seeds_b[arms['selection']].std():.4f}; "
      f"mean difference {seed_diff.mean():+.4f}")  # fmt: skip
print("Selection adopted:", ADOPT_SELECTION)
boot.round(4)

# %% [markdown]
# ## Stage 7. The chosen recipe and the log
#
# Saved to `reports/model_selection_v2.json`, read by `07_final_model_v2`, which
# rehearses the calibration on validation and freezes the recipe in
# `src/final_model.py` before the test set is opened.

# %%
chosen_name = arms["selection"] if ADOPT_SELECTION else arms["all 37"]
params = (
    {k: v for k, v in searches[chosen_name].best_params_.items()}
    if chosen_name in searches
    else {}
)
recipe = {
    "date": today,
    "split": {"seed": SPLIT_V2_SEED, "fingerprints": SPLIT_V2_FINGERPRINTS},
    "family": CHOSEN,
    "feature_selection": ADOPT_SELECTION,
    "model": chosen_name,
    "best_params": {
        k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()
    },
    "family_rule": rule.round(4).reset_index(names="model").to_dict("records"),
    "feature_rule": {
        "bootstrap": boot.round(5).reset_index(names="metric").to_dict("records"),
        "seed_mean_difference": round(float(seed_diff.mean()), 5),
        "seed_pr_auc": seeds_b.mean().round(5).to_dict(),
    },
    "selection_kept": kept.get(CHOSEN),
}
RECIPE.write_text(json.dumps(recipe, indent=2, default=str))
show().to_csv(LOG, index=False)
print(json.dumps({k: recipe[k] for k in ["family", "feature_selection", "model",
                                          "best_params"]}, indent=2, default=str))  # fmt: skip

# %%
on_val = (
    show().query("dataset == 'validation'").set_index("model").sort_values("pr_auc")
)
colours = {"all 37": "#4c72b0", "selection": "#dd8452"}
fig, ax = plt.subplots(figsize=(9, 0.38 * len(on_val) + 1.2))
for i, (name, row) in enumerate(on_val.iterrows()):
    ax.plot([0.19, row["pr_auc"]], [i, i], color="#dddddd", linewidth=1, zorder=1)
    ax.scatter(row["pr_auc"], i, color=colours[row["arm"]], s=55, zorder=2)
    ax.text(row["pr_auc"] + 0.0008, i, f"{row['pr_auc']:.3f}", va="center", fontsize=8)
ax.set_yticks(range(len(on_val)), on_val.index)
ax.set_xlim(0.19, on_val["pr_auc"].max() + 0.008)
ax.set_xlabel(f"validation PR-AUC (a random ranking scores {y_val.mean():.3f})")
ax.set_title("Every model on validation: all 37 features (blue), selection (orange)",
             loc="left")  # fmt: skip
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
plt.show()
