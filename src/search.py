"""The model families and their search spaces, shared by the model exploration notebooks.

`DC_Models/02_model_exploration` defined them inline, on the 60/20/20 split (D-019).
The re-measurement of D-039 (70/15/15 split) uses the same families, first versions,
search spaces and numbers of combinations, moved here so that both arms of the
comparison, all 37 features and the feature selection of D-038, are built from one
definition:

- `select=False`: the preprocessing of `src/preprocessing.make_pipeline`, as in 02;
- `select=True`: the `prep` step is `SelectedPreprocessor` (`src/selection.py`), which
  votes on the fitting rows of every fit, and the search also chooses `min_votes`
  (4: the variables every method keeps; 3: also the ones the slides say to test).

Nothing here is fitted: every object is an unfitted pipeline, so the searches refit it
(preprocessing and selection included) inside each grouped fold (D-014, D-017).
"""

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from features import CATEGORICAL
from preprocessing import make_pipeline
from selection import SelectedPreprocessor

# Combinations tried per family, as in 02 (0: the first version, not searched)
N_ITER = {
    "hgb": 10,
    "elastic_net": 0,
    "ebm": 0,
    "random_forest": 0,
    "extra_trees": 0,
    "xgboost": 15,
    "lightgbm": 15,
    "catboost": 4,
    "aft": 10,
    "keras": 6,
}

# The choice the search makes for the selection arm (D-038, D-039)
MIN_VOTES_CHOICES = [3, 4]


def pipeline(kind, model, select=False, cache=None):
    """Preprocessing + model, with or without the feature selection.

    Args:
        kind (str): "linear", "onehot", "ordinal" or "none" (the model reads the raw
            columns, categories as text).
        model: An unfitted classifier.
        select (bool): Put `SelectedPreprocessor` in the `prep` step.
        cache (str, optional): Folder where the selection memoises its votes.

    Returns:
        Pipeline: Steps "prep" (absent for "none" without selection) and "model".
    """
    if select:
        prep = SelectedPreprocessor(kind, cache=cache)
        return Pipeline([("prep", prep), ("model", model)])
    if kind == "none":
        return Pipeline([("model", model)])
    return make_pipeline(kind, model)


def baselines(seed):
    """The two baselines of 02 (step 4.2), as name -> (unfitted pipeline, family)."""
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    return {
        "Logistic regression (baseline)": (make_pipeline("linear", lr), "linear"),
        "Gradient boosting (baseline)": (
            make_pipeline("ordinal", _hgb(seed, select=False)),
            "boosting",
        ),
    }


def _hgb(seed, select):
    """The baseline gradient boosting; with the selection its categories come by dtype."""
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        l2_regularization=1.0,
        categorical_features="from_dtype" if select else CATEGORICAL,
        class_weight="balanced",
        early_stopping=False,  # D-017
        random_state=seed,
    )


def families(seed, ratio, select=False, cache=None):
    """Every model family of 02, as (pipeline, search space, combinations, family).

    Args:
        seed (int): The seed of every model.
        ratio (float): Negatives / positives of the training rows (XGBoost's first
            `scale_pos_weight`).
        select (bool): The arm with the feature selection.
        cache (str, optional): Folder where the selection memoises its votes.

    Returns:
        dict: Name -> dict with `pipe` (unfitted), `space` (parameter -> list or
        distribution; `prep__min_votes` added with the selection), `n_iter` and
        `family`. With the selection, a family with `n_iter` 0 still searches
        `min_votes` (2 combinations).
    """
    from interpret.glassbox import ExplainableBoostingClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    from models import CatBoostNativeClassifier, KerasMLPClassifier, XGBAFTClassifier

    forest = dict(
        n_estimators=300,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    table = {
        "Gradient boosting sklearn (tuned)": (
            "hgb",
            "ordinal",
            _hgb(seed, select),
            {
                "model__learning_rate": loguniform(0.02, 0.2),
                "model__max_iter": randint(100, 400),
                "model__max_leaf_nodes": randint(8, 32),
                "model__min_samples_leaf": randint(50, 400),
                "model__l2_regularization": loguniform(0.1, 10),
            },
            "boosting",
        ),
        "Logistic regression (elastic net)": (
            "elastic_net",
            "linear",
            LogisticRegression(
                C=0.1,
                l1_ratio=0.5,
                solver="saga",
                class_weight="balanced",
                max_iter=3000,
                random_state=seed,
            ),
            {},
            "linear",
        ),
        "EBM": (
            "ebm",
            "none",
            ExplainableBoostingClassifier(random_state=seed),
            {},
            "additive",
        ),
        "Random forest": (
            "random_forest",
            "onehot",
            RandomForestClassifier(**forest),
            {},
            "bagging",
        ),
        "Extra trees": (
            "extra_trees",
            "onehot",
            ExtraTreesClassifier(**forest),
            {},
            "bagging",
        ),
        "XGBoost (tuned)": (
            "xgboost",
            "onehot",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=ratio,
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
            ),
            {
                "model__n_estimators": randint(150, 600),
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__max_depth": randint(2, 7),
                "model__min_child_weight": loguniform(1, 50),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(0.1, 20),
                "model__scale_pos_weight": uniform(1, 9),
            },
            "boosting",
        ),
        "LightGBM (tuned)": (
            "lightgbm",
            "onehot",
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
            ),
            {
                "model__n_estimators": randint(150, 600),
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__num_leaves": randint(8, 64),
                "model__min_child_samples": randint(50, 500),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(0.1, 20),
            },
            "boosting",
        ),
        "CatBoost (tuned)": (
            "catboost",
            "none",
            CatBoostNativeClassifier(random_state=seed),
            {
                "model__iterations": randint(300, 700),
                "model__learning_rate": loguniform(0.02, 0.15),
                "model__depth": randint(4, 8),
                "model__l2_leaf_reg": loguniform(1, 20),
            },
            "boosting",
        ),
        "XGBoost AFT (tuned)": (
            "aft",
            "onehot",
            XGBAFTClassifier(random_state=seed),
            {
                "model__distribution": ["normal", "logistic", "extreme"],
                "model__sigma": loguniform(0.5, 2),
                "model__n_estimators": randint(150, 600),
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__max_depth": randint(2, 7),
                "model__min_child_weight": loguniform(1, 50),
            },
            "survival",
        ),
        "Keras MLP (tuned)": (
            "keras",
            "linear",
            KerasMLPClassifier(random_state=seed),
            {
                "model__hidden": [(32,), (64,), (64, 32), (128, 64)],
                "model__dropout": uniform(0.0, 0.5),
                "model__l2": loguniform(1e-5, 1e-2),
                "model__learning_rate": loguniform(3e-4, 3e-3),
                "model__epochs": randint(5, 30),
            },
            "neural",
        ),
    }
    out = {}
    for name, (key, kind, model, space, family) in table.items():
        n_iter = N_ITER[key]
        if select:
            space = space | {"prep__min_votes": MIN_VOTES_CHOICES}
            n_iter = n_iter or len(MIN_VOTES_CHOICES)
        out[name] = {
            "pipe": pipeline(kind, model, select, cache),
            "space": space,
            "n_iter": n_iter,
            "family": family,
        }
    return out
