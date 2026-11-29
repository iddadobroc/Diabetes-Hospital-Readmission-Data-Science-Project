# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 04 — TabPFN on Colab: a tabular foundation model against tuned XGBoost
#
# **A post-hoc experiment, on validation only.** The deployed model (tuned XGBoost,
# D-019, D-032) was chosen on validation and measured once on the test set. This
# notebook asks one question: would a pretrained tabular foundation model have ranked
# the validation discharges better? It never reads the test patients, so it cannot
# change the reported test numbers (D-015); a result goes to the decision log as a
# challenger, like the ensemble.
#
# **TabPFN** (Prior Labs, `pip install tabpfn`) is a transformer pretrained on
# millions of synthetic tables. It does not train on our data: at prediction time it
# reads a *context* of labelled rows and the rows to score, in one forward pass. Hence
# three constraints:
#
# - **GPU.** On CPU only a few thousand rows are allowed. Colab: *Runtime → Change
#   runtime type → T4 GPU* (16 GB).
# - **Context size.** Our training set has about 60,000 encounters; the context is a
#   sample of **training patients** (`CONTEXT_ROWS`), never validation or test.
# - **Licence.** The code is Apache 2.0; the recent weights are free for
#   non-commercial use only (fine for a course project). They are downloaded from
#   Hugging Face: accept the licence on the model page (`Prior-Labs/...`) and log in
#   with a Hugging Face token when the next cell asks.
#
# Same rules as every notebook: same cleaning, same frozen split (fingerprints
# checked), preprocessing inside a `Pipeline` fitted on the context rows only (D-014).
#
# | Stage | What | Data |
# |---|---|---|
# | 0 | Colab setup: repository, data, packages, GPU | |
# | 1 | Data and the frozen split | all (test is not used) |
# | 2 | Tuned XGBoost, the reference, on the full train and on the context sample | train → validation |
# | 3 | TabPFN with one context, then an average of several contexts | train sample → validation |
# | 4 | Comparison and what to write in the decision log | validation |

# %% [markdown]
# ## Stage 0. Colab setup
# Run once per session. Locally (not on Colab) skip this cell: the repository, the data
# and the packages are already there, but TabPFN still needs a CUDA GPU.

# %%
import os
import subprocess
import sys

REPO = (
    "https://github.com/iddadobroc/Diabetes-Hospital-Readmission-Data-Science-Project"
)
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    if not os.path.exists("project"):
        subprocess.run(["git", "clone", "--depth", "1", REPO, "project"], check=True)
    os.chdir("project")
    # The versions of the local .venv for the project code; TabPFN brings its own torch
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "tabpfn",
            "scikit-learn==1.9.1",
            "xgboost==3.4.1",
        ],
        check=True,
    )
    subprocess.run([sys.executable, "scripts/fetch_data.py"], check=True)
    from huggingface_hub import login

    login()  # a Hugging Face token (read access), after accepting the TabPFN licence

# %%
import torch

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print(torch.cuda.get_device_name(0))

# %% [markdown]
# ## Stage 1. Data and the frozen split
# Exactly the encounters of `03_final_model`: the fingerprints prove it. `test` is
# deleted right after the check.

# %%
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "src" / "data_prep.py").exists()
)
sys.path.insert(0, str(PROJECT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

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
from final_model import SEED, build_pipeline  # noqa: E402
from preprocessing import make_pipeline  # noqa: E402

raw = add_mapping_descriptions(load_raw(), load_mappings())
train, val, test = split_by_patient(clean(raw), seed=SPLIT_SEED)
parts = {"train": train, "validation": val, "test": test}
assert {k: fingerprint(v) for k, v in parts.items()} == SPLIT_FINGERPRINTS
del test, parts  # this notebook never looks at the test patients

X_train, y_train = train[FEATURES], train[TARGET]
X_val, y_val = val[FEATURES], val[TARGET]
print(
    f"train {len(train):,} encounters, validation {len(val):,}; "
    f"{len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical features"
)

# %% [markdown]
# ## Stage 2. The reference: tuned XGBoost
# On the full train (the number to beat) and on the same patient sample that TabPFN
# gets as context: with equal data, is the foundation model better? The top-10%
# metrics are the capacity of the High tier.

# %%
CONTEXT_ROWS = 10_000  # try 20_000 or 50_000 if the GPU memory allows
METRICS = ["pr_auc", "roc_auc", "recall_top10", "precision_top10", "brier"]


def patient_sample(df, rows, seed):
    """About `rows` encounters of whole training patients (no patient is cut)."""
    if rows >= len(df):
        return df
    cut = GroupShuffleSplit(n_splits=1, train_size=rows / len(df), random_state=seed)
    idx, _ = next(cut.split(df, groups=df[GROUP]))
    return df.iloc[idx]


context = patient_sample(train, CONTEXT_ROWS, SEED)
results = {}
p_val = {}

xgb_full = build_pipeline(SEED).fit(X_train, y_train)
p_val["XGBoost, full train"] = xgb_full.predict_proba(X_val)[:, 1]
xgb_ctx = build_pipeline(SEED).fit(context[FEATURES], context[TARGET])
p_val[f"XGBoost, {len(context):,} rows"] = xgb_ctx.predict_proba(X_val)[:, 1]
for name, p in p_val.items():
    results[name] = {k: scores(y_val, p)[k] for k in METRICS}
pd.DataFrame(results).T

# %% [markdown]
# ## Stage 3. TabPFN
# The ordinal preprocessing of the project (rare levels grouped, unseen levels to NaN)
# feeds TabPFN integer codes, and the categorical columns are declared as such. The
# preprocessing is fitted on the context rows only, inside the pipeline. Validation is
# scored in batches, to stay within the GPU memory.
#
# The constructor arguments differ between TabPFN versions: only those that the
# installed version accepts are passed.

# %%
from tabpfn import TabPFNClassifier  # noqa: E402

N_CAT_START = len(NUMERIC)  # ordinal output: numeric columns first, then categorical
BATCH = 2_000


def make_tabpfn(seed):
    """TabPFN in the project pipeline, with the arguments this version supports."""
    wanted = {
        "device": "cuda",
        "random_state": seed,
        "categorical_features_indices": list(range(N_CAT_START, len(FEATURES))),
        "ignore_pretraining_limits": True,  # allows contexts above the default limit
    }
    accepted = inspect.signature(TabPFNClassifier.__init__).parameters
    model = TabPFNClassifier(**{k: v for k, v in wanted.items() if k in accepted})
    return make_pipeline("ordinal", model)


def predict_in_batches(model, X):
    """Positive-class probabilities, `BATCH` rows at a time."""
    out = [
        model.predict_proba(X.iloc[i : i + BATCH])[:, 1]
        for i in range(0, len(X), BATCH)
    ]
    return np.concatenate(out)


tabpfn = make_tabpfn(SEED).fit(context[FEATURES], context[TARGET])
name = f"TabPFN, {len(context):,} rows"
p_val[name] = predict_in_batches(tabpfn, X_val)
results[name] = {k: scores(y_val, p_val[name])[k] for k in METRICS}
pd.DataFrame(results).T

# %% [markdown]
# **Several contexts.** One sample of 10,000 rows sees a sixth of the training
# patients. Averaging the predictions of `N_CONTEXTS` different patient samples uses
# more of the training data (a bagging of contexts). With `N_CONTEXTS = 6` and 10,000
# rows the samples cover most of the train; on a T4 count a few minutes per context.

# %%
N_CONTEXTS = 6

bagged = []
for k in range(N_CONTEXTS):
    ctx = patient_sample(train, CONTEXT_ROWS, SEED + k)
    model = make_tabpfn(SEED + k).fit(ctx[FEATURES], ctx[TARGET])
    bagged.append(predict_in_batches(model, X_val))
    print(
        f"context {k + 1}/{N_CONTEXTS}: PR-AUC so far "
        f"{scores(y_val, np.mean(bagged, axis=0))['pr_auc']:.4f}"
    )
name = f"TabPFN, {N_CONTEXTS} contexts x {CONTEXT_ROWS:,}"
p_val[name] = np.mean(bagged, axis=0)
results[name] = {k: scores(y_val, p_val[name])[k] for k in METRICS}

# %% [markdown]
# ## Stage 4. Comparison
# Read it against the seed noise of XGBoost: in `03_final_model` (Stage 2) refitting
# the same recipe with 5 seeds moves the validation PR-AUC by a few thousandths. A gap
# smaller than that is not a difference. Brier is on uncalibrated probabilities for
# every row: compare it only between rows of the same kind.

# %%
board = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
board.loc["Random order"] = [y_val.mean(), 0.5, 0.10, y_val.mean(), np.nan]
display(board.round(4))

pd.DataFrame(p_val, index=val["encounter_id"]).assign(y=y_val.to_numpy()).to_csv(
    "tabpfn_validation_predictions.csv"
)
print("Saved tabpfn_validation_predictions.csv (Colab: Files panel, then download)")

# %% [markdown]
# **What to record** (new entry in `docs/decision_log.md`): TabPFN version and weights,
# GPU, `CONTEXT_ROWS`, `N_CONTEXTS`, the table above, running time.
#
# - If TabPFN is **not** clearly better than XGBoost on the full train: XGBoost stays,
#   and the slide says why (equal or lower ranking, a GPU to serve, a non-commercial
#   licence, no TreeSHAP reasons).
# - If it **is** clearly better: it becomes a challenger. Deploying it would need its
#   own calibration, capacity cut-offs and explanations, rehearsed on validation, and
#   the test would be opened again only with a rule written before (D-032).
