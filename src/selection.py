"""Feature selection by the consensus of four methods (course slides, "09 Feature Selection").

Every function here LEARNS from the rows it receives, so it must only ever receive the
fitting rows of a split or fold (D-014): `notebooks/04_feature_selection` calls it on the
training rows, and again on the fitting rows of each grouped fold. Nothing here reads the
validation or test set.

The unit is the original variable, not its one-hot columns. Four methods vote for each
variable, one per family:

| method | family | votes for a variable if |
|---|---|---|
| effect size (eta / Cramer's V against the target) | filter | at least `EFFECT_MIN` |
| logistic regression with an L1 penalty | embedded | one of its weights is not 0 |
| recursive feature elimination (logistic regression) | wrapper | it is among the `KEEP` survivors |
| random forest importance | embedded | it is among the `KEEP` most important |

Decision of the slides: 4 votes include, 3 votes are tested, 2 or fewer exclude.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from features import CATEGORICAL, FEATURES, NUMERIC
from preprocessing import make_preprocessor

SEED = 42
EFFECT_MIN = 0.02  # filter: |correlation| or Cramer's V with the target
L1_C = 0.01  # L1 penalty: smaller C, stronger penalty
KEEP = 20  # variables left by the elimination and kept by the forest
REDUNDANT = 0.8  # |Spearman| or Cramer's V above which two variables repeat each other
MIN_VOTES = 3  # variables kept in the model: at least this many votes (D-038)
METHODS = ["filter", "l1", "rfe", "forest"]


def owners(columns, features):
    """The original variable each encoded column comes from (longest name wins)."""
    return pd.Series(
        {
            col: max(
                (f for f in features if col == f or col.startswith(f + "_")), key=len
            )
            for col in columns
        }
    )


def cramers_v(a, b):
    """Cramer's V between two categorical series (0 to 1)."""
    table = pd.crosstab(a, b).to_numpy(float)
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / table.sum() / (min(table.shape) - 1)))


def effect_sizes(coded, y, numeric):
    """Strength of the link between each variable and a binary target, 0 to 1.

    For a number it is the absolute correlation with the target (the square root of the
    share of variance the ANOVA F test explains); for a category it is Cramer's V, which
    for a binary target is the same quantity computed on the groups. Both are on the
    same scale, so one threshold serves both. Unlike a p-value they do not grow with the
    number of rows or of repeated patients.

    Args:
        coded (pandas.DataFrame): The variables with levels coded as integers.
        y (array-like): The binary target of the same rows.
        numeric (list[str]): The columns of `coded` that are numbers.

    Returns:
        pandas.Series: One value per column of `coded`.
    """
    y = np.asarray(y, float)
    out = {}
    for col in coded:
        if col in numeric:
            out[col] = abs(np.corrcoef(coded[col], y)[0, 1])
        else:
            groups = pd.Series(y).groupby(coded[col].fillna(-1).to_numpy())
            n, mean = groups.size(), groups.mean()
            explained = (n * (mean - y.mean()) ** 2).sum()
            out[col] = np.sqrt(explained / (len(y) * y.mean() * (1 - y.mean())))
    return pd.Series(out)


def elimination_rounds(Z, y, features, keep):
    """Recursive feature elimination, one original variable per round.

    Fits a logistic regression, measures how much each variable moves the score (the
    standard deviation of the sum of weight x value over its columns), and removes the
    weakest, until `keep` are left.

    Returns:
        pandas.Series: The round in which each variable was removed (1 = first out);
        NaN for the survivors.
    """
    owner = owners(Z.columns, features)
    alive, rounds = list(features), {}
    while len(alive) > keep:
        cols = [c for c in Z if owner[c] in alive]
        model = LogisticRegression(class_weight="balanced", max_iter=2000)
        model.fit(Z[cols], y)
        effect = (Z[cols] * model.coef_[0]).T.groupby(owner[cols]).sum().T.std()
        worst = effect.idxmin()
        rounds[worst] = len(rounds) + 1
        alive.remove(worst)
    return pd.Series(rounds).reindex(features)


def _setup(X, y, numeric, categorical):
    """The columns, the rows as arrays, and the encoder options shared by the methods."""
    features = numeric + categorical
    levels = ("gender",) if "gender" in categorical else ()
    prep = dict(numeric=numeric, categorical=categorical, all_levels=levels)
    return features, X[features], np.asarray(y), prep


def filter_method(X, y, numeric=NUMERIC, categorical=CATEGORICAL):
    """Method 1, filter: the effect size of each variable against the target.

    Returns:
        pandas.DataFrame: `effect` (0 to 1) and `filter_vote` (1 if at least
        `EFFECT_MIN`), one row per variable.
    """
    features, X, y, prep = _setup(X, y, numeric, categorical)
    # Same rare-level grouping as the model, learned on these rows
    coded = make_preprocessor("ordinal", **prep).fit_transform(X)
    effect = effect_sizes(coded, y, numeric)
    return pd.DataFrame({"effect": effect, "filter_vote": effect >= EFFECT_MIN})


def l1_method(X, y, numeric=NUMERIC, categorical=CATEGORICAL):
    """Method 2, embedded: logistic regression with an L1 penalty.

    Returns:
        pandas.DataFrame: `l1_weight` (sum of the absolute weights of the columns of
        the variable) and `l1_vote` (1 if it is not 0).
    """
    features, X, y, prep = _setup(X, y, numeric, categorical)
    Z = make_preprocessor("linear", **prep).fit_transform(X)
    model = LogisticRegression(
        l1_ratio=1.0,
        C=L1_C,
        solver="liblinear",
        class_weight="balanced",
        random_state=SEED,
    ).fit(Z, y)
    weight = pd.Series(np.abs(model.coef_[0]), index=Z.columns)
    weight = weight.groupby(owners(Z.columns, features)).sum().reindex(features)
    return pd.DataFrame({"l1_weight": weight, "l1_vote": weight > 0})


def rfe_method(X, y, numeric=NUMERIC, categorical=CATEGORICAL, keep=KEEP):
    """Method 3, wrapper: recursive feature elimination with a logistic regression.

    Returns:
        pandas.DataFrame: `rfe_round` (the round the variable was removed, 1 = first
        out, empty for a survivor) and `rfe_vote` (1 for the `keep` survivors).
    """
    features, X, y, prep = _setup(X, y, numeric, categorical)
    Z = make_preprocessor("linear", **prep).fit_transform(X)
    rounds = elimination_rounds(Z, y, features, keep)
    return pd.DataFrame({"rfe_round": rounds, "rfe_vote": rounds.isna()})


def forest_method(X, y, numeric=NUMERIC, categorical=CATEGORICAL, keep=KEEP):
    """Method 4, embedded: the importance of each variable in a random forest.

    Returns:
        pandas.DataFrame: `forest_importance` (summed over the columns of the variable)
        and `forest_vote` (1 for the `keep` most important).
    """
    features, X, y, prep = _setup(X, y, numeric, categorical)
    O = make_preprocessor("onehot", **prep).fit_transform(X)
    forest = RandomForestClassifier(
        300, min_samples_leaf=50, class_weight="balanced", n_jobs=1, random_state=SEED
    ).fit(O, y)
    importance = pd.Series(forest.feature_importances_, index=O.columns)
    importance = importance.groupby(owners(O.columns, features)).sum().reindex(features)
    top = importance.rank(ascending=False, method="first") <= keep
    return pd.DataFrame({"forest_importance": importance, "forest_vote": top})


def kept_by(result):
    """The variables a method votes for: the rows of its result with the vote set."""
    return result.index[result.iloc[:, -1].astype(bool)].tolist()


def vote(X, y, numeric=NUMERIC, categorical=CATEGORICAL, keep=KEEP):
    """The four methods' votes for every variable, on the rows given.

    Args:
        X (pandas.DataFrame): The feature columns of the FITTING rows only.
        y (array-like): The target of the same rows.
        numeric, categorical (list[str]): The feature columns by type.
        keep (int): Survivors of the elimination and forest cut (`KEEP`).

    Returns:
        pandas.DataFrame: One row per variable: its type, the score of each method
        (`effect`, `l1_weight`, `rfe_round`, `forest_importance`), the 0/1 vote of each
        (`*_vote`) and the total `votes` (0 to 4).
    """
    features = numeric + categorical
    table = pd.DataFrame(index=features)
    table["type"] = ["number" if f in numeric else "category" for f in features]
    table["levels"] = X[features].nunique()
    for result in (
        filter_method(X, y, numeric, categorical),
        l1_method(X, y, numeric, categorical),
        rfe_method(X, y, numeric, categorical, keep),
        forest_method(X, y, numeric, categorical, keep),
    ):
        table = table.join(result)
    for m in METHODS:
        table[f"{m}_vote"] = table[f"{m}_vote"].astype(int)
    table["votes"] = table[[f"{m}_vote" for m in METHODS]].sum(axis=1)
    return table


def redundant_pairs(X, features, numeric):
    """Pairs of variables that repeat each other, and their strength (0 to 1).

    Numbers are compared with the absolute Spearman correlation (they are skewed
    counts), categories with Cramer's V.
    """
    pairs = []
    rho = X[[f for f in features if f in numeric]].corr(method="spearman").abs()
    for a, b in combinations(rho.columns, 2):
        pairs.append((a, b, rho.loc[a, b]))
    cats = [f for f in features if f not in numeric]
    for a, b in combinations(cats, 2):
        pairs.append((a, b, cramers_v(X[a], X[b])))
    return [p for p in pairs if p[2] >= REDUNDANT]


def select(table, X, min_votes, numeric=NUMERIC):
    """The variables kept: at least `min_votes`, and one of each redundant pair.

    Of two redundant variables the one with fewer votes goes; on a tie, the one with
    the weaker effect on the target.

    Args:
        table (pandas.DataFrame): The output of `vote`.
        X (pandas.DataFrame): The same fitting rows given to `vote`.
        min_votes (int): 4 (slides: include) or 3 (include the ones to test too).
        numeric (list[str]): The numeric columns.

    Returns:
        list[str]: The kept variables, in the order of `table`.
    """
    kept = [f for f in table.index if table.loc[f, "votes"] >= min_votes]
    dropped = set()
    for a, b, _ in redundant_pairs(X, kept, numeric):
        dropped.add(
            min((a, b), key=lambda f: (table.loc[f, "votes"], table.loc[f, "effect"]))
        )
    return [f for f in kept if f not in dropped]


def cached_vote(cache):
    """`vote`, memoised on disk in the folder `cache` (None: no cache).

    The vote depends only on the rows and the method settings, not on the model that
    follows it, so a hyperparameter search that refits the same fold many times can
    reuse it (D-039). The key is a hash of the rows themselves, so a different fold or
    split never reads another one's vote.
    """
    if cache is None:
        return vote
    from joblib import Memory

    return Memory(cache, verbose=0).cache(vote)


class SelectedPreprocessor(TransformerMixin, BaseEstimator):
    """The preprocessing of the model, on the variables chosen by the consensus.

    `fit` lets the four methods vote on the fitting rows it receives (and only those),
    keeps the variables with at least `min_votes` votes, one of each redundant pair, and
    fits `make_preprocessor` on them. `transform` ignores every other column, so the
    model keeps accepting the full list of `FEATURES`. It replaces the `prep` step of
    `src/preprocessing.make_pipeline`, so the choice is learned inside every split, fold
    and calibration fit, never on rows that are scored (D-014).

    Args:
        kind (str): "linear", "onehot" or "ordinal", as in `make_preprocessor`, or
            "none": the kept columns as they are, for the models that read the
            categories natively (CatBoost, EBM). With "ordinal" the coded categories
            get the pandas `category` dtype, for `HistGradientBoostingClassifier(
            categorical_features="from_dtype")`.
        min_votes (int): The votes a variable needs to stay (4 methods vote).
        numeric, categorical (list[str]): The feature columns by type.
        keep (int): Survivors of the elimination and forest cut (`KEEP`).
        cache (str, optional): A folder where the votes are memoised (`cached_vote`).

    Attributes:
        kept_ (list[str]): The variables kept, learned in `fit`.
        votes_ (pandas.DataFrame): The votes of every variable, learned in `fit`.
    """

    def __init__(
        self,
        kind="onehot",
        min_votes=MIN_VOTES,
        numeric=NUMERIC,
        categorical=CATEGORICAL,
        keep=KEEP,
        cache=None,
    ):
        self.kind = kind
        self.min_votes = min_votes
        self.numeric = numeric
        self.categorical = categorical
        self.keep = keep
        self.cache = cache

    def fit(self, X, y):
        X = X[self.numeric + self.categorical]
        self.votes_ = cached_vote(self.cache)(
            X, np.asarray(y), self.numeric, self.categorical, self.keep
        )
        self.kept_ = select(self.votes_, X, self.min_votes, self.numeric)
        if self.kind == "none":
            self.prep_ = None
            return self
        numeric = [f for f in self.numeric if f in self.kept_]
        categorical = [f for f in self.categorical if f in self.kept_]
        levels = ("gender",) if "gender" in self.kept_ else ()
        self.prep_ = make_preprocessor(
            self.kind, numeric=numeric, categorical=categorical, all_levels=levels
        ).fit(X[self.kept_], y)
        return self

    def transform(self, X):
        if self.prep_ is None:
            return X[self.kept_]
        out = self.prep_.transform(X[self.kept_])
        if self.kind == "ordinal":
            categorical = [f for f in self.categorical if f in self.kept_]
            out = out.astype({f: "category" for f in categorical})
        return out

    def get_feature_names_out(self, input_features=None):
        if self.prep_ is None:
            return np.asarray(self.kept_, dtype=object)
        return self.prep_.get_feature_names_out()
