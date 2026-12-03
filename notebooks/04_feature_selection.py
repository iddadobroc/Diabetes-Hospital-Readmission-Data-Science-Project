# %% [markdown]
# # 04 — Feature selection: which variables are irrelevant?
#
# The question: of the 37 features of the model, which ones add nothing for predicting a
# readmission within 30 days? The approach is the one of the course slides (09 Feature
# Selection), done the way a person would do it, one step at a time:
#
# 1. Look at the variables and clean the obvious (constants, duplicates).
# 2. Fix a **reference**: the model with all 37 features, scored by grouped CV.
# 3. Try **each method on its own**: run it, read what it says, and test it: keep only what
#    that method keeps and see if the model gets worse.
# 4. Check whether variables repeat each other.
# 5. Only then **put the methods together** (the consensus of the slides) and test that.
# 6. **Summarise**: which method says to drop which variable, and what I would drop.
#
# | Method | Family | Votes for a variable if |
# |---|---|---|
# | 1. Effect size against the target (eta for numbers, Cramér's V for categories) | filter | at least 0.02 |
# | 2. Logistic regression with an L1 penalty (C = 0.01) | embedded | one of its weights is not 0 |
# | 3. Recursive feature elimination, one variable per round | wrapper | it is among the 20 survivors |
# | 4. Random forest importance | embedded | it is among the 20 most important |
#
# **Rule of the slides for the consensus:** 4 votes include, 3 votes are tested, 2 or
# fewer exclude. The thresholds above were written before any result was looked at. The
# code of the four methods is in `src/selection.py`.
#
# **Left out on purpose:** Pearson (skewed counts), Kendall (repeats Spearman), p-values
# (with 60,000 rows and repeated patients every variable is "significant"), Forward /
# Stepwise (hundreds of fits that would need a grouped CV inside each), Exhaustive (2^37
# subsets) and Ridge (it never zeroes a weight).
#
# ## How leakage is avoided
#
# 1. **Only the training rows are used.** The validation and test sets are deleted right
#    after the split, and the fingerprints are checked first. `train.py` is not run: the
#    final model is not touched by this notebook.
# 2. **Every method learns from the fitting rows only.** In each test, the method is run
#    again inside every fold, on that fold's fitting rows, and the model is scored on the
#    patients left out. A list chosen on the whole training set and then scored by
#    cross-validation on the same rows would look better than it is.
# 3. **Every fold is grouped on `patient_nbr`** (`StratifiedGroupKFold`, `groups=`).
# 4. Same split, seed and hyper-parameters as the final model; the XGBoost parameters
#    were tuned with all 37 features and are not tuned again.

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from xgboost import XGBClassifier

PROJECT = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "data_prep.py").exists()
)
sys.path.insert(0, str(PROJECT / "src"))
warnings.filterwarnings("ignore")

import selection  # noqa: E402
from data_prep import add_mapping_descriptions, load_mappings, load_raw  # noqa: E402
from evaluation import scores  # noqa: E402
from features import (  # noqa: E402
    CATEGORICAL,
    FEATURES,
    GROUP,
    NUMERIC,
    SPLIT_FINGERPRINTS,
    SPLIT_SEED,
    TARGET,
    clean,
    fingerprint,
    split_by_patient,
)
from final_model import FINAL_PARAMS, SEED, grouped_folds  # noqa: E402
from preprocessing import make_pipeline  # noqa: E402

OUT = PROJECT / "reports" / "feature_selection"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.precision", 4)
pd.set_option("display.width", 200)

# %% [markdown]
# ## Stage 1. Data and the frozen split
# The same cleaning and split as every notebook. Only the training rows stay in memory.

# %%
raw = add_mapping_descriptions(load_raw(), load_mappings())
df = clean(raw)
train, val, test = split_by_patient(df, seed=SPLIT_SEED)
assert {
    "train": fingerprint(train),
    "validation": fingerprint(val),
    "test": fingerprint(test),
} == SPLIT_FINGERPRINTS
del val, test, raw, df  # never used here

X, y, patients = train[FEATURES], train[TARGET], train[GROUP]
print(
    f"{len(train):,} training encounters of {patients.nunique():,} patients, "
    f"{len(FEATURES)} features ({len(NUMERIC)} numeric, {len(CATEGORICAL)} categorical)"
)

# %% [markdown]
# ## Stage 2. Basic filters
# Constant and duplicated columns carry nothing and need no target. Near-constant ones
# (more than 99% in one value) are only flagged: the slides say to look at the target
# before removing them, so they go through the methods below.

# %%
constant = [c for c in FEATURES if X[c].nunique() < 2]
duplicated = [
    (a, b)
    for i, a in enumerate(FEATURES)
    for b in FEATURES[i + 1 :]
    if X[a].equals(X[b])
]
top_share = X.apply(lambda s: s.value_counts(normalize=True).iloc[0])
print("constant:", constant, "| duplicated:", duplicated)
top_share[top_share > 0.99].rename("share of the commonest value").to_frame()

# %% [markdown]
# ## Stage 3. The reference, and the test every method will face
# `run_cv` is the test used for everything that follows. For each of the 5 grouped folds
# it (1) hands the **fitting rows** (80% of the patients) to a selection rule, (2) fits the
# final XGBoost recipe on the variables the rule keeps, (3) scores it on the 20% of
# patients left out. A method is harmless if its model scores about the same as the model
# with all 37 variables. The seed noise of this recipe is about 0.001 PR-AUC (5 seeds,
# D-032); the spread between folds is about 0.010.


# %%
def final_xgboost():
    """The XGBoost of the final recipe (one thread)."""
    return XGBClassifier(
        **FINAL_PARAMS, tree_method="hist", random_state=SEED, n_jobs=1
    )


def fit_and_score(kept, fit_idx, out_idx):
    """Fit the recipe on the `kept` variables on the fitting rows, score the others."""
    numeric = [f for f in kept if f in NUMERIC]
    categorical = [f for f in kept if f in CATEGORICAL]
    levels = ("gender",) if "gender" in kept else ()
    model = make_pipeline(
        "onehot",
        final_xgboost(),
        numeric=numeric,
        categorical=categorical,
        all_levels=levels,
    )
    start = time.time()
    model.fit(X.iloc[fit_idx][kept], y.iloc[fit_idx])
    seconds = time.time() - start
    p = model.predict_proba(X.iloc[out_idx][kept])[:, 1]
    return scores(y.iloc[out_idx], p) | {
        "n_features": len(kept),
        "fit_seconds": seconds,
    }


def run_cv(choose):
    """Score a selection rule on the 5 grouped folds, the rule running inside each fold.

    Args:
        choose (callable): `choose(fit_rows, fit_target)` returns `{name: kept}`, the
            variables each variant keeps, using the fitting rows only.

    Returns:
        pandas.DataFrame: One row per fold and variant, with the scores and the
        variables kept.
    """
    rows = []
    for fold, (fit_idx, out_idx) in enumerate(
        grouped_folds().split(X, y, groups=patients), start=1
    ):
        assert not set(patients.iloc[fit_idx]) & set(patients.iloc[out_idx])
        for name, kept in choose(X.iloc[fit_idx], y.iloc[fit_idx]).items():
            rows.append(
                {"fold": fold, "variant": name, "kept": kept}
                | fit_and_score(kept, fit_idx, out_idx)
            )
    return pd.DataFrame(rows)


RESULTS = {}


def report(*variants):
    """Show variants against the reference: mean scores, PR-AUC gain, folds not worse."""
    ref = RESULTS["All 37"].set_index("fold")["pr_auc"]
    rows = {}
    for name in variants:
        g = RESULTS[name].set_index("fold")
        gain = g["pr_auc"] - ref
        rows[name] = {
            "features": g["n_features"].mean(),
            "pr_auc": g["pr_auc"].mean(),
            "gain_vs_all": gain.mean(),
            "folds_not_worse": int((gain >= 0).sum()),
            "roc_auc": g["roc_auc"].mean(),
            "recall_top10": g["recall_top10"].mean(),
            "fit_seconds": g["fit_seconds"].mean(),
        }
    return pd.DataFrame(rows).T


def trial(choose, *names):
    """Run a selection rule through `run_cv`, store the results, and show them."""
    cv = run_cv(choose)
    RESULTS.update({n: g for n, g in cv.groupby("variant", sort=False)})
    return report("All 37", *names)


RESULTS.update({"All 37": run_cv(lambda rows, target: {"All 37": FEATURES})})
report("All 37")

# %% [markdown]
# ## Stage 4. Method 1: filter, the effect size of each variable
# **What it does.** It looks at one variable at a time and asks how strongly it moves
# with the target. For a number it is the absolute correlation with the target (the square
# root of the share of variance an ANOVA F test explains); for a category it is Cramér's V,
# the same quantity for groups. Both go from 0 to 1, so one threshold serves both. It does
# not grow with the number of rows, which a p-value does. Rare levels are grouped as the
# model does.
#
# **Limit.** It sees each variable alone: a variable that only matters together with
# another looks useless to it. It is the cheapest method and works for any model.

# %%
filter_result = selection.filter_method(X, y)
filter_result.sort_values("effect", ascending=False)

# %%
print(
    f"Filter keeps {len(selection.kept_by(filter_result))} and drops "
    f"{int((filter_result.filter_vote == 0).sum())}:"
)
print(", ".join(filter_result.index[filter_result.filter_vote == 0]))

# %% [markdown]
# **Test of method 1.** Keep only what the filter keeps, redone in each fold.

# %%
trial(
    lambda rows, target: {
        "Filter": selection.kept_by(selection.filter_method(rows, target))
    },
    "Filter",
)

# %% [markdown]
# ## Stage 5. Method 2: logistic regression with an L1 penalty
# **What it does.** It fits a logistic regression with a penalty on the sum of the absolute
# weights. A strong penalty pushes the weights of useless columns to exactly 0. The numbers
# are standardised and the categories are one-hot columns, so a variable is dropped when
# **all** its columns have weight 0. `C = 0.01` is a strong penalty (`LA_Models/01` used
# 0.05, which kept 83 of 150 columns without losing score).
#
# **Limit.** It only sees linear effects, and among variables that repeat each other it
# keeps one and zeroes the rest, which can look arbitrary (see `n_visits_last_year`).

# %%
l1_result = selection.l1_method(X, y)
l1_result.sort_values("l1_weight", ascending=False)

# %%
print(
    f"L1 keeps {len(selection.kept_by(l1_result))} and drops "
    f"{int((l1_result.l1_vote == 0).sum())}:"
)
print(", ".join(l1_result.index[l1_result.l1_vote == 0]))

# %% [markdown]
# **Test of method 2.**

# %%
trial(
    lambda rows, target: {"L1": selection.kept_by(selection.l1_method(rows, target))},
    "L1",
)

# %% [markdown]
# ## Stage 6. Method 3: recursive feature elimination (wrapper)
# **What it does.** It fits a logistic regression with all the variables, measures how much
# each moves the score (the spread of the sum of weight x value over its columns), removes
# the weakest **variable**, and repeats until 20 are left. The 20 survivors get the vote.
# Because it refits after each removal, a variable that was only weak because another
# repeated it can recover.
#
# **Limit.** The ranking comes from a linear model; the number 20 is a choice, not
# something the method finds. `rfe_round` below is the round each variable was removed in
# (1 = the first out); the survivors are empty.

# %%
rfe_result = selection.rfe_method(X, y)
rfe_result.sort_values("rfe_round", ascending=False, na_position="first")

# %%
print(
    f"RFE keeps {len(selection.kept_by(rfe_result))} and drops "
    f"{int((rfe_result.rfe_vote == 0).sum())}, in this order:"
)
print(", ".join(rfe_result["rfe_round"].dropna().sort_values().index))

# %% [markdown]
# **Test of method 3.**

# %%
trial(
    lambda rows, target: {"RFE": selection.kept_by(selection.rfe_method(rows, target))},
    "RFE",
)

# %% [markdown]
# ## Stage 7. Method 4: random forest importance
# **What it does.** It fits a random forest (300 trees, leaves of at least 50 encounters) and
# adds up, over the one-hot columns of each variable, how much its splits reduced the
# impurity. The 20 most important get the vote.
#
# **Limit.** The impurity importance favours variables with many values (here
# `num_lab_procedures`, `num_medications`) and splits the credit between variables that
# repeat each other. It sees interactions, which the first two methods do not.

# %%
forest_result = selection.forest_method(X, y)
forest_result.sort_values("forest_importance", ascending=False)

# %%
print(
    f"Forest keeps {len(selection.kept_by(forest_result))} and drops "
    f"{int((forest_result.forest_vote == 0).sum())}:"
)
print(", ".join(forest_result.index[forest_result.forest_vote == 0]))

# %% [markdown]
# **Test of method 4.**

# %%
trial(
    lambda rows, target: {
        "Forest": selection.kept_by(selection.forest_method(rows, target))
    },
    "Forest",
)

# %% [markdown]
# ## Stage 8. Do variables repeat each other?
# Two variables that move together are redundant: one is enough (slides, 1.5). Numbers are
# compared with Spearman, categories with Cramér's V; the limit is 0.8.

# %%
pairs = selection.redundant_pairs(X, FEATURES, NUMERIC)
print("pairs at or above 0.8:", pairs)
rho = X[NUMERIC].corr(method="spearman")
print(
    "closest numeric pair, |Spearman|:",
    round(rho.loc["number_inpatient", "n_visits_last_year"], 3),
    "(number_inpatient, n_visits_last_year)",
)
exact = {
    "n_visits_last_year = outpatient + emergency + inpatient": bool(
        (
            X.number_outpatient + X.number_emergency + X.number_inpatient
            == X.n_visits_last_year
        ).all()
    ),
    "diabetesMed = Yes  <=>  n_meds_active > 0": bool(
        ((X.diabetesMed == "Yes") == (X.n_meds_active > 0)).all()
    ),
}
print("exact relations (known from construction):", exact)

# %% [markdown]
# ## Stage 9. Putting the methods together: the consensus
# Now the four methods vote for every variable. By the slides, **4 votes include**, **3
# votes are tested**, and **2 or fewer exclude**. Two variants are scored with the same
# test: only the 4-vote variables, and the 4-vote plus the 3-vote ones (3+ votes). The rule
# written before this ran, as in D-015: the 3-vote variables stay if the PR-AUC rises by at
# least 0.002 and in at least 4 of 5 folds; otherwise the smaller set wins.

# %%
start = time.time()
votes = selection.vote(X, y).sort_values(["votes", "effect"], ascending=False)
print(f"four methods on {len(X):,} rows: {time.time() - start:.0f} s")
votes


# %%
def consensus(rows, target):
    """Both consensus variants, the votes learned on the fitting rows only."""
    table = selection.vote(rows, target)
    return {
        "4 votes": selection.select(table, rows, 4),
        "3+ votes": selection.select(table, rows, 3),
    }


trial(consensus, "4 votes", "3+ votes")

# %% [markdown]
# **Stability.** How many of the 5 folds picked each variable with at least 3 votes (a
# selection learned from data should not change with the sample of patients).

# %%
chosen = {(r.fold, r.variant): r.kept for r in RESULTS["3+ votes"].itertuples()}
stability = pd.Series(
    {f: sum(f in chosen[(k, "3+ votes")] for k in range(1, 6)) for f in FEATURES}
).rename("folds_with_3plus_votes")
votes["folds_with_3plus_votes"] = stability
print(
    "variables chosen in all 5 folds:",
    int((stability == 5).sum()),
    "| in none:",
    int((stability == 0).sum()),
    "| in between:",
    int(((stability > 0) & (stability < 5)).sum()),
)
stability[(stability > 0) & (stability < 5)].to_frame()

# %% [markdown]
# ## Stage 10. Summary: which method says to drop which variable
# The table shows every variable that at least one method would drop, and the methods that
# say so. Then the lists per method, the test of every variant side by side, and the saved
# files.

# %%
labels = {
    "filter_vote": "Filter",
    "l1_vote": "L1",
    "rfe_vote": "RFE",
    "forest_vote": "Forest",
}
says_drop = pd.DataFrame(
    {label: np.where(votes[col] == 0, "drop", "") for col, label in labels.items()},
    index=votes.index,
)
says_drop["methods saying drop"] = 4 - votes["votes"]
says_drop["votes to keep"] = votes["votes"]
says_drop.loc[says_drop["methods saying drop"] > 0].sort_values(
    "methods saying drop", ascending=False
)

# %%
for column, label in labels.items():
    out = votes.index[votes[column] == 0].tolist()
    print(f"{label} would drop {len(out)}:\n    {', '.join(out)}\n")
consensus_lists = {
    "4 votes, kept in every case": votes.index[votes["votes"] == 4].tolist(),
    "3 votes, to test": votes.index[votes["votes"] == 3].tolist(),
    "2 votes or fewer, to leave out": votes.index[votes["votes"] <= 2].tolist(),
}
for label, names in consensus_lists.items():
    print(f"{label} ({len(names)}):\n    {', '.join(names)}\n")

# %% [markdown]
# **The test of every variant side by side** (grouped CV of the training rows, the
# selection redone inside each fold).

# %%
report(*RESULTS)

# %%
all_cv = pd.concat(RESULTS.values(), ignore_index=True)
votes.round(6).to_csv(OUT / "votes.csv", index_label="feature")
all_cv.drop(columns="kept").round(6).to_csv(OUT / "cv_comparison.csv", index=False)
(OUT / "selected_features.json").write_text(
    json.dumps(
        {
            "data": "training rows only, fingerprint " + SPLIT_FINGERPRINTS["train"],
            "seed": SEED,
            "thresholds": {
                "effect_min": selection.EFFECT_MIN,
                "l1_C": selection.L1_C,
                "keep": selection.KEEP,
                "redundant": selection.REDUNDANT,
            },
            "dropped_by_method": {
                label: votes.index[votes[col] == 0].tolist()
                for col, label in labels.items()
            },
            "four_votes": consensus_lists["4 votes, kept in every case"],
            "three_votes": consensus_lists["3 votes, to test"],
            "two_or_fewer": consensus_lists["2 votes or fewer, to leave out"],
        },
        indent=2,
    )
)
print(sorted(p.name for p in OUT.iterdir()))

# %% [markdown]
# ## Conclusion: which features are irrelevant?
#
# **Answer: 17 of the 37 features can leave the model without losing PR-AUC.** Everything
# comes from the 59,814 training rows; the validation and test sets were not opened and
# `train.py` was not run.
#
# ### What each method says to drop
#
# | Method | Drops | Model with what it keeps (grouped CV) |
# |---|---:|---|
# | 1. Filter | 17 | 21 features, PR-AUC 0.2243 (+0.0004) |
# | 2. L1 logistic regression | 15 | 22 features, PR-AUC 0.2250 (+0.0011) |
# | 3. RFE | 17 | 20 features, PR-AUC 0.2219 (−0.0020) |
# | 4. Random forest | 17 | 20 features, PR-AUC 0.2259 (+0.0020) |
# | Reference: all 37 | 0 | PR-AUC 0.2239 |
#
# The list of each method is printed in Stage 10. They agree on the core and differ at the
# edges:
#
# | Methods that say drop | Variables |
# |---|---|
# | All 4 (10) | `race`, `change`, and the 8 rare diabetes drugs `glimepiride`, `glyburide`, `pioglitazone`, `repaglinide`, `rosiglitazone`, `acarbose`, `nateglinide`, `glyburide-metformin` |
# | 3 of 4 (4) | `max_glu_serum` (not RFE), `gender` (not Forest), `admission_type_desc` (not Forest), `number_outpatient` (not RFE) |
# | 2 of 4 (3) | `n_meds_active` (Filter, Forest), `glipizide` (Filter, Forest), `n_meds_changed` (RFE, Forest) |
# | 1 of 4 (8) | `num_procedures` (Filter), `n_visits_last_year` (L1), `number_emergency`, `time_in_hospital`, `metformin`, `num_lab_procedures` (all RFE), `diabetesMed`, `A1Cresult` (both Forest) |
# | None (12) | the 4-vote variables, kept by everyone |
#
# ### Reading the tests
#
# - **No method hurts the ranking beyond noise.** The PR-AUC differences (−0.0020 to
#   +0.0020) are small against the spread between folds (0.010), and no method wins in more
#   than 3 of 5 folds. The forest's +0.0020 comes with only 2 of 5 folds better: it is not a gain.
# - **RFE is the only one that is a little worse** (PR-AUC −0.0020, ROC-AUC 0.6626 against
#   0.6680). It drops `number_emergency`, `time_in_hospital` and `num_lab_procedures`, which the
#   other three methods keep. Its ranking comes from a linear model, and these are variables a
#   tree model can use. The votes of the other methods protect them.
# - Each method alone leaves 20 to 22 variables and the fit is about 30% faster: XGBoost
#   already ignores useless features, so the gain is a simpler model, not a better score.
# - **Consensus** (Stage 9): 12 variables with 4 votes, 8 with 3 votes, 17 with 2 or fewer.
#   The model with the 20 variables of 3 or more votes scores PR-AUC 0.2241 (+0.0002), the one
#   with only the 12 scores 0.2235 (−0.0004, ROC-AUC 0.659). By the rule written before the run
#   (a 3-vote variable stays only with +0.002 in at least 4 of 5 folds) the 3-vote variables
#   did not earn their place (+0.0002, 2 of 5 folds), so the smaller set would win.
#
# ### What I would drop
#
# **The 17 that at least two methods say to drop** (the 10 + 4 + 3 above, which are the 17 with
# 2 votes or fewer to keep). Keep the 8 variables with 3 votes: dropping them as well saves 8
# more features but lowers the ROC-AUC by a further 0.007 (0.666 to 0.659) for no gain in
# PR-AUC.
#
# | Drop (17) | Why |
# |---|---|
# | `race`, `gender`, `change`, `admission_type_desc`, `max_glu_serum`, `number_outpatient` | Weak effect (below 0.02) and no weight in the logistic regression; `change` overlaps with `insulin` (Cramér's V 0.64) |
# | The 9 diabetes drugs other than `insulin` and `metformin` (`glimepiride`, `glyburide`, `pioglitazone`, `repaglinide`, `rosiglitazone`, `acarbose`, `nateglinide`, `glyburide-metformin`, `glipizide`) | "No" in 87% to 99.7% of the encounters; `insulin` and `metformin` stay |
# | `n_meds_active`, `n_meds_changed` | Counts of the same drugs; `diabetesMed` is exactly `n_meds_active > 0` and stays |
#
# ### Remarks and limits
#
# - The CV scores each variant as a set; the effect of each variable alone was not measured.
#   The XGBoost parameters were tuned with 37 variables and not tuned again.
# - Stability across the 5 folds (Stage 9): 18 variables are chosen in every fold, 14 in none,
#   and 5 move with the sample of patients: `num_procedures` (1 fold of 5), `n_meds_changed`
#   (2), `admission_type_desc` (2), `metformin` (2), `n_meds_active` (3).
# - The recall in the top 10% is a little lower with 20 variables (0.233 against 0.239) and the
#   ROC-AUC by 0.002: small, but to look at again before a list is adopted.
# - `race` and `gender` out of the model is good news for fairness; they stay in the data for
#   the fairness audit (D-028), which does not need them as model inputs.
# - The app sends all 37 columns to the model, so it would keep working, but
#   `contributions()` of `src/scoring.py` fails when a feature is missing from the model
#   (tested): it needs a one-line fix before any list is adopted.
# - **Next step, for the PC of the team member who trains on Windows:** nothing here changed
#   the final model. If the team adopts the list, the selection goes into the pipeline,
#   `train.py` and `03_final_model` are re-run on Windows and the test set is scored again,
#   with a rule written first (decision log, as in D-034).
