# %% [markdown]
# # 04 — TabPFN on Colab: a tabular foundation model against tuned XGBoost
#
# > **This run: an experiment on Google Colab, GPU runtime NVIDIA L4 (24 GB).** TabPFN package from PyPI with the weights `tabpfn-v3.5-20260909` (TabPFN-3.5); scikit-learn 1.9.1 and XGBoost 3.4.1 (Linux build) for the project code. The three single contexts of Stage 5 alone took about 1 h 30 min (20,000, 40,000 and 59,814 rows: 3, 29 and 57 min). After the run the setup cell was tidied (the Prior Labs key is read there from the Colab secret, instead of in an extra cell before Stage 3; the Hugging Face login, no longer needed, was removed): no computation changed. The conclusions are at the end and in D-037 of the decision log.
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
#   runtime type → L4 GPU* (24 GB, the GPU of this run). Standard RAM is enough.
# - **Context size.** Our training set has about 60,000 encounters; the context is a
#   sample of **training patients** (`CONTEXT_ROWS`), never validation or test.
# - **Licence.** The code is Apache 2.0; the recent weights are free for
#   non-commercial use only (fine for a course project). Before the first run: log
#   in at https://ux.priorlabs.ai, accept the licence (Licenses tab), copy the API
#   key (account page) and save it as a Colab secret named `TABPFN_TOKEN` (key icon
#   in the left bar, notebook access on). The data stay on the Colab machine: the
#   key only unlocks the download of the weights.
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
# | 5 | Larger contexts (20,000 rows to the whole train), XGBoost seed band, a blend | train → validation |
# | 6 | Conclusions | |
# | 7 | Paired patient bootstrap of the saved predictions (run locally, no GPU) | validation |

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

# The Prior Labs API key unlocks the download of the weights (the data stay local).
# On Colab: a secret named TABPFN_TOKEN (key icon, left bar) with notebook access on.
if not os.environ.get("TABPFN_TOKEN"):
    token = None
    if IN_COLAB:
        from google.colab import userdata

        try:
            token = userdata.get("TABPFN_TOKEN")
        except Exception:  # secret missing, or notebook access not granted
            print("No TABPFN_TOKEN secret readable: asking for the key instead.")
    if not token:
        from getpass import getpass

        token = getpass("Prior Labs API key (https://ux.priorlabs.ai/account): ")
    os.environ["TABPFN_TOKEN"] = token.strip()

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
# rows the samples cover most of the train.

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

# %% [markdown]
# ## Stage 5. Larger contexts, the noise band, a blend
# First run (L4): one context of 10,000 rows reached PR-AUC 0.218 (XGBoost on the same
# rows 0.183), six contexts 0.224, XGBoost on the full train 0.226. The bagging curve
# flattens after 3-4 contexts: more samples of the same size add little, so the next
# question is the **size** of one context.
#
# 1. **Noise band.** XGBoost with 5 seeds *on this machine*: the Linux build trains a
#    slightly different model from the Windows one (D-034), so the band of
#    `03_final_model` (0.2285 ± 0.0012) is not the right yardstick here.
# 2. **Context size.** One context of 20,000, 40,000 rows and the whole train (about
#    60,000). Larger contexts need more GPU memory at prediction time, so the batch of
#    scored rows shrinks; a size that does not fit is skipped, not fatal.
# 3. **Blend.** The average of the *ranks* of XGBoost and of the best TabPFN: two very
#    different models often make different mistakes. Ranks, not probabilities, since
#    the two are on different scales (XGBoost is trained with `scale_pos_weight`).
#
# Every variant tried here is chosen on validation, so the best row is optimistic:
# a gain smaller than the noise band is not a gain.

# %%
import time  # noqa: E402

from scipy.stats import rankdata  # noqa: E402

seed_pr = []
for seed in [42, 0, 1, 2, 3]:
    m = build_pipeline(seed).fit(X_train, y_train)
    seed_pr.append(scores(y_val, m.predict_proba(X_val)[:, 1])["pr_auc"])
band = pd.Series(seed_pr, index=[42, 0, 1, 2, 3], name="pr_auc")
print(
    f"XGBoost, 5 seeds on this machine: PR-AUC {band.mean():.4f} ± {band.std():.4f} "
    f"(range {band.min():.4f}..{band.max():.4f})"
)


# %%
def predict_in_batches_sized(model, X, batch):
    """`predict_in_batches` with an explicit batch size."""
    out = [
        model.predict_proba(X.iloc[i : i + batch])[:, 1]
        for i in range(0, len(X), batch)
    ]
    return np.concatenate(out)


SIZES = [20_000, 40_000, len(train)]
for rows in SIZES:
    ctx = patient_sample(train, rows, SEED)
    batch = 2_000 if rows <= 20_000 else 500
    start = time.time()
    try:
        model = make_tabpfn(SEED).fit(ctx[FEATURES], ctx[TARGET])
        p = predict_in_batches_sized(model, X_val, batch)
    except torch.cuda.OutOfMemoryError:
        print(f"{len(ctx):,} rows: out of GPU memory, skipped")
        continue
    finally:
        torch.cuda.empty_cache()
    name = f"TabPFN, {len(ctx):,} rows"
    p_val[name] = p
    results[name] = {k: scores(y_val, p)[k] for k in METRICS}
    print(
        f"{name}: PR-AUC {results[name]['pr_auc']:.4f} "
        f"in {(time.time() - start) / 60:.1f} min"
    )

# %%
tabpfn_rows = [n for n in results if n.startswith("TabPFN")]
best_tabpfn = max(tabpfn_rows, key=lambda n: results[n]["pr_auc"])
blend = (rankdata(p_val["XGBoost, full train"]) + rankdata(p_val[best_tabpfn])) / (
    2 * len(X_val)
)
name = f"Blend: XGBoost + {best_tabpfn} (ranks)"
p_val[name] = blend
results[name] = {k: scores(y_val, blend)[k] for k in METRICS}
results[name]["brier"] = np.nan  # ranks are not probabilities

board = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
board.loc["Random order"] = [y_val.mean(), 0.5, 0.10, y_val.mean(), np.nan]
board["vs XGBoost band"] = (board["pr_auc"] - band.mean()) / band.std()
display(board.round(4))
pd.DataFrame(p_val, index=val["encounter_id"]).assign(y=y_val.to_numpy()).to_csv(
    "tabpfn_validation_predictions.csv"
)

# %% [markdown]
# **Reading the table.** `vs XGBoost band` is the gap to the mean of the 5 XGBoost
# seeds, in standard deviations of that band. It measures only the noise of the
# seed, not the noise of the sample of validation patients, which is larger: see
# Stage 6 for the patient bootstrap.

# %% [markdown]
# ## Stage 6. Conclusions (recorded in D-037)
#
# | Validation, 19,727 discharges | PR-AUC | ROC-AUC | Recall top 10% |
# |---|---:|---:|---:|
# | TabPFN-3.5, one context = the whole train (59,814 rows) | **0.2443** | **0.6839** | 0.2469 |
# | Blend of ranks, XGBoost + TabPFN | 0.2379 | 0.6806 | **0.2496** |
# | Tuned XGBoost, whole train (5 seeds on this machine) | 0.2271 ± 0.0008 | 0.6705 | 0.2367 |
# | Random order | 0.1142 | 0.5000 | 0.1000 |
#
# 1. **The size of the context is what matters.** One context of 10,000 rows: 0.218;
#    six of them averaged: 0.224; one of 20,000: 0.223; 40,000: 0.241; the whole
#    train: 0.244. With the same 9,876 rows TabPFN beats XGBoost by 0.035 (0.218
#    against 0.183): it learns much more from few rows.
# 2. **On the whole train TabPFN ranks better than XGBoost on every metric**: +0.017
#    PR-AUC, +0.013 ROC-AUC, +0.010 recall in the top 10% (about 23 more of the 2,252
#    validation readmissions reached by the High tier).
# 3. **But the gain is not yet proven.** The seed band (± 0.0008) is not the right
#    yardstick: the sample of validation patients is a larger source of noise. A
#    patient bootstrap of the XGBoost predictions (1,000 resamples of the 13,998
#    validation patients, computed locally) gives a standard error of **0.012** for
#    PR-AUC, 0.007 for ROC-AUC and 0.010 for the recall in the top 10%. What decides is
#    the standard error of the *paired difference*, which is smaller because both
#    models score the same patients, but needs the predictions of both models
#    (`tabpfn_validation_predictions.csv`, not kept from this run). Without them the gain
#    is about one to three standard errors, depending on how correlated the two
#    models are. Eight variants were also compared on the same validation set, so the
#    best one is somewhat optimistic.
#    **Settled in Stage 7:** the paired bootstrap, from the predictions saved by a
#    second run, puts the PR-AUC gain between +0.010 and +0.025.
# 4. **The blend does not beat TabPFN alone** in PR-AUC; it has the best recall in the
#    top 10%, by 0.003, which is noise.
# 5. **Calibration out of the box.** TabPFN's Brier score (0.095) is below that of a
#    constant at the base rate (0.101); the raw XGBoost probabilities are inflated by
#    `scale_pos_weight` and are deployed only after isotonic calibration.
#
# **Decision (proposed, D-037): tuned XGBoost stays the deployed model; TabPFN-3.5 with
# the whole train as context is the challenger.** Reasons:
#
# - *Protocol.* The test set was opened once for the final model (D-031, D-032). Swapping
#   the model after a comparison on validation would need its own calibration, capacity
#   cut-offs and explanations rehearsed on validation, and a rule written before a
#   second look at the test (D-015).
# - *Serving.* Scoring the 19,727 validation rows with the whole train as context took
#   57 minutes on an L4 GPU (about 0.17 s per discharge): the 2,000-row worklist of the
#   app would take about 6 minutes on a GPU, and TabPFN does not run at this size on
#   the CPU. XGBoost scores the same rows in under a second on a CPU.
# - *Explanations.* The app shows TreeSHAP reasons per patient (D-029); TabPFN has no
#   exact, fast equivalent (sampling-based SHAP would multiply the GPU time).
# - *Licence and pipeline.* The weights are free for non-commercial use only and need a
#   Prior Labs key; the GitHub pipeline (D-033) trains and checks the model on a CPU
#   runner.
#
# **Next steps if the team wants to pursue it:** keep the predictions of the next run
# and compute the paired patient bootstrap (D-020, option a); try more estimators in
# TabPFN's internal ensemble; then, only if the gain holds, the calibration rehearsal
# and a written rule before any further use of the test set.
#

# %% [markdown]
# ## Stage 7. Paired patient bootstrap (run locally from the saved predictions)
#
# A second run on Colab (L4) repeated Stages 0-2 and the whole-train context of Stage 5
# and saved `tabpfn_validation_predictions.csv`; it reproduced the numbers above to the
# fourth decimal. This cell needs no GPU: it reads the saved predictions and was run on
# a laptop, after Stage 1, with the method of D-036 (1,000 resamples of whole patients,
# the same draws for every model, 95% percentile interval of the paired difference).
#
# **Result.** TabPFN with the whole train as context ranks the validation discharges
# better than tuned XGBoost: PR-AUC +0.018 (95% interval +0.010 to +0.025) and ROC-AUC
# +0.013 (+0.008 to +0.019), positive in every resample. In the top 10% (the High tier)
# it reaches 556 readmissions against 533: +0.010 of recall, but that interval
# (-0.003 to +0.019) still includes 0. The blend gains less in PR-AUC (+0.012) but is the
# only model whose High tier reaches clearly more readmissions than XGBoost (+0.013,
# +0.004 to +0.020; 562 against 533). The paired error of the PR-AUC difference
# (0.004) is a third of the error of one model (0.011), since both score the same
# patients. Two limits remain: the eight variants were compared on this same set, so
# the interval of the best one is optimistic; and the test was not used (D-015).
#
# **What it changes (D-037, update).** The condition of "what would change our mind"
# on the gain is met. The deployment reasons are not: the cost of every prediction on
# a GPU, no exact per-patient reasons, the non-commercial licence of the weights, and a
# second look at the test. XGBoost stays deployed; TabPFN is a challenger with a proven
# gain on validation.

# %%
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

# The predictions saved by Stage 5 (on Colab in the working folder; locally in DC_Models)
PRED = next(
    p
    for p in [Path("tabpfn_validation_predictions.csv"),
              PROJECT / "DC_Models" / "tabpfn_validation_predictions.csv"]
    if p.exists()
)  # fmt: skip
pred = pd.read_csv(PRED)
rows = val.reset_index(drop=True)
assert (pred["encounter_id"].to_numpy() == rows["encounter_id"].to_numpy()).all()
y = rows[TARGET].to_numpy()
assert (pred["y"].to_numpy() == y).all()

columns = {
    "XGBoost": "XGBoost, full train",
    "TabPFN": "TabPFN, 59,814 rows",
    "Blend": "Blend: XGBoost + TabPFN, 59,814 rows (ranks)",
    "XGBoost, 9,876 rows": "XGBoost, 9,876 rows",
    "TabPFN, 9,876 rows": "TabPFN, 9,876 rows",
}
score = {name: pred[col].to_numpy() for name, col in columns.items()}


def recall_top10(y, s):
    """Share of the readmissions among the 10% highest scores (the High tier)."""
    called = np.argsort(-s, kind="stable")[: int(np.ceil(0.10 * len(y)))]
    return y[called].sum() / y.sum()


def metrics(y, s):
    return average_precision_score(y, s), roc_auc_score(y, s), recall_top10(y, s)


# Resample whole patients, 1,000 times, the same draws for every model (as in D-036)
patients = list(rows.groupby(GROUP).indices.values())
rng = np.random.default_rng(42)
draws = [
    np.concatenate(
        [patients[i] for i in rng.integers(len(patients), size=len(patients))]
    )
    for _ in range(1000)
]
boot = {
    name: np.array([metrics(y[i], s[i]) for i in draws]) for name, s in score.items()
}

pairs = [
    ("TabPFN", "XGBoost"),
    ("Blend", "XGBoost"),
    ("TabPFN", "Blend"),
    ("TabPFN, 9,876 rows", "XGBoost, 9,876 rows"),
]
table = {}
for a, b in pairs:
    diff = boot[a] - boot[b]
    low, high = np.percentile(diff, [2.5, 97.5], axis=0)
    point = np.subtract(metrics(y, score[a]), metrics(y, score[b]))
    for j, metric in enumerate(["PR-AUC", "ROC-AUC", "Recall top 10%"]):
        table[(f"{a} minus {b}", metric)] = {
            "difference": point[j],
            "95% low": low[j],
            "95% high": high[j],
            "share > 0": (diff[:, j] > 0).mean(),
        }
print(
    f"{len(y):,} validation discharges, {y.sum():,} readmissions, "
    f"{len(patients):,} patients; 1,000 patient resamples\n"
)
print(pd.DataFrame(table).T.round(4).to_string())
