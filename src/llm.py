"""Data preparation for the language-model classifier (D-036).

A discharge becomes a short text and the model answers "Yes" or "No". This module
decides what the model sees and which patients each step learns from; the training
itself is in `LA_Models/02_nemotron_finetuning.ipynb`.

Against leakage: the text is built from `FEATURES` only, the prompt is fixed (no
statistic taken from the data), and the training patients are cut into separate parts.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from features import FEATURES, GROUP, TARGET

BASE_MODEL = "nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1"
ANSWERS = ("No", "Yes")  # position = value of the target
QUESTION = (
    "Will this patient be readmitted to hospital within 30 days? Answer Yes or No."
)


def discharge_to_text(row):
    """The prompt of one discharge. Only the `FEATURES` of `row` are read."""
    lines = [f"{name.replace('_', ' ')}: {row[name]}" for name in FEATURES]
    header = (
        "Hospital discharge of a patient with diabetes "
        "(age band order 7 means 70 to 79 years)."
    )
    return "\n".join([header, *lines, QUESTION])


def split_training_rows(train, seed=42):
    """Cut the training rows, by patient, into about 85% / 15%.

    Args:
        train (pandas.DataFrame): The training set of the frozen split, and only it.
        seed (int): Seed of the folds.

    Returns:
        dict: "fit" (the weights learn from it) and "calibration" (the calibrator
        and the capacity cut-offs).
    """
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(train), dtype=int)
    for i, (_, rows) in enumerate(folds.split(train, train[TARGET], train[GROUP])):
        fold[rows] = i
    parts = {"fit": train[fold < 17], "calibration": train[fold >= 17]}
    patients = sum(part[GROUP].nunique() for part in parts.values())
    assert patients == train[GROUP].nunique(), "a patient is in two parts"
    return parts


def balanced_sample(fit, seed=42):
    """Every readmitted row of `fit` plus as many others, shuffled.

    For the fit part only, because the trainer has no class weights. The other parts
    keep their natural rate and the calibrator maps the scores back to it.
    """
    positive = fit[fit[TARGET] == 1]
    negative = fit[fit[TARGET] == 0].sample(len(positive), random_state=seed)
    return pd.concat([positive, negative]).sample(frac=1, random_state=seed)


def training_records(df):
    """The rows as `{"prompt", "completion"}` records, the input of the trainer."""
    return [
        {"prompt": discharge_to_text(row), "completion": ANSWERS[row[TARGET]]}
        for row in df.to_dict(orient="records")
    ]
