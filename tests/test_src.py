"""Tests for the shared code in src. Run them from the project folder with:

    python -m unittest

Each test gives the code a small table made by hand, where the right answer is
known, and checks it. No test reads `data/`, so they run on any computer. Most of them
check a rule that protects against leakage, or a bug found while building the
notebooks (a model that cannot be cloned, a model whose training diverges).
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibration import (  # noqa: E402
    capacity_cutoffs,
    holdout_calibration,
    out_of_fold_calibration,
    raw_scores,
    tier_report,
)
from evaluation import (  # noqa: E402
    cv_summary,
    grouped_cv_scores,
    leaderboard,
    paired_patient_bootstrap,
    rate_by,
    scores,
)
from features import (  # noqa: E402
    FEATURES,
    GROUP,
    MEDICATIONS,
    REFERENCE,
    TARGET,
    clean,
    fingerprint,
    first_encounter_only,
    icd9_group,
    prepare_features,
    split_by_patient,
    split_stratified_by_patient,
)
import llm  # noqa: E402
from models import (  # noqa: E402
    CatBoostNativeClassifier,
    KerasMLPClassifier,
    XGBAFTClassifier,
    with_seed,
)
from preprocessing import make_pipeline, make_preprocessor  # noqa: E402
from scoring import contributions  # noqa: E402
import selection  # noqa: E402


def raw_rows(n=6, **columns):
    """A tiny table with every column `clean` needs, as `add_mapping_descriptions`
    returns it. Each keyword replaces one column (a list of n values)."""
    df = pd.DataFrame(
        {
            "encounter_id": range(1, n + 1),
            "patient_nbr": range(101, 101 + n),
            "race": ["Caucasian"] * n,
            "gender": ["Female"] * n,
            "age": ["[70-80)"] * n,
            "weight": [np.nan] * n,
            "admission_type_id": [1] * n,
            "discharge_disposition_id": [1] * n,
            "admission_source_id": [7] * n,
            "time_in_hospital": [3] * n,
            "payer_code": [np.nan] * n,
            "medical_specialty": [np.nan] * n,
            "num_lab_procedures": [40] * n,
            "num_procedures": [1] * n,
            "num_medications": [12] * n,
            "number_outpatient": [0] * n,
            "number_emergency": [1] * n,
            "number_inpatient": [2] * n,
            "diag_1": ["428"] * n,
            "diag_2": ["250.83"] * n,
            "diag_3": [np.nan] * n,
            "number_diagnoses": [7] * n,
            "max_glu_serum": ["None"] * n,
            "A1Cresult": [">8"] * n,
            "change": ["No"] * n,
            "diabetesMed": ["Yes"] * n,
            "readmitted": ["NO"] * n,
            "admission_type_desc": ["Emergency"] * n,
            "discharge_disposition_desc": ["Discharged to home"] * n,
            "admission_source_desc": ["Emergency Room"] * n,
        }
    )
    for drug in MEDICATIONS:
        df[drug] = "No"
    for name, values in columns.items():
        df[name] = values
    id_columns = [
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
    ]
    df[id_columns] = df[id_columns].astype("category")
    return df


class TestIcd9Group(unittest.TestCase):
    """`icd9_group` follows the Strack et al. groups of the project brief."""

    def test_tricky_codes(self):
        """250.xx before the ranges, V/E codes before any numeric conversion."""
        cases = {
            "250.83": "Diabetes",
            "250": "Diabetes",
            "428": "Circulatory",
            "785": "Circulatory",
            "786": "Respiratory",
            "V57": "Other",
            "E888": "Other",
            "153": "Neoplasms",
        }
        for code, group in cases.items():
            self.assertEqual(icd9_group(code), group, code)
        self.assertEqual(icd9_group(np.nan), "Missing")


class TestClean(unittest.TestCase):
    """`clean` applies the decision-log rules row by row."""

    def setUp(self):
        """Six encounters: home, expired (11), hospice (13), expired (20), <30, >30."""
        self.raw = raw_rows(
            discharge_disposition_id=[1, 11, 13, 20, 1, 1],
            readmitted=["NO", "NO", "<30", "NO", "<30", ">30"],
        )

    def test_death_and_hospice_are_removed(self):
        """D-004, D-005: only the three ordinary discharges are left."""
        out = clean(self.raw)
        self.assertEqual(list(out["encounter_id"]), [1, 5, 6])

    def test_hospice_flag_keeps_hospice_but_not_death(self):
        """Alternative of D-005: hospice kept with a flag, expired still removed."""
        out = clean(self.raw, hospice="flag")
        self.assertEqual(list(out["encounter_id"]), [1, 3, 5, 6])
        self.assertEqual(list(out["hospice"]), [0, 1, 0, 0])

    def test_prepare_features_scores_new_rows(self):
        """The derived features need no target and remove no row (expired kept)."""
        rows = self.raw.drop(columns=["readmitted"])
        out = prepare_features(rows)
        self.assertEqual(len(out), len(rows))
        self.assertNotIn(TARGET, out.columns)
        self.assertTrue(set(FEATURES) <= set(out.columns))
        cleaned = clean(self.raw)
        same = out[out["encounter_id"].isin(cleaned["encounter_id"])]
        pd.testing.assert_frame_equal(
            same[FEATURES].reset_index(drop=True), cleaned[FEATURES]
        )

    def test_fingerprint_ignores_row_order(self):
        """The split fingerprint depends on which encounters, not on their order."""
        out = clean(self.raw)
        self.assertEqual(fingerprint(out), fingerprint(out.iloc[::-1]))
        self.assertNotEqual(fingerprint(out), fingerprint(out.iloc[1:]))

    def test_step_log(self):
        """The log follows rows and <30 rate step by step, and changes nothing."""
        log = []
        out = clean(self.raw, log=log)
        pd.testing.assert_frame_equal(out, clean(self.raw))
        steps = {entry["step"][:2]: entry for entry in log}
        self.assertEqual(steps["0."]["rows"], 6)
        self.assertAlmostEqual(steps["0."]["readmitted_30_rate"], 2 / 6)
        self.assertEqual(steps["1a"]["rows"], 4)
        self.assertEqual(steps["1b"]["rows"], 3)
        self.assertAlmostEqual(steps["1b"]["readmitted_30_rate"], 1 / 3)
        self.assertEqual(log[-1]["columns"], out.shape[1])

    def test_target_and_no_answer_left(self):
        """D-011: only "<30" is positive, and the raw outcome is dropped."""
        out = clean(self.raw)
        self.assertEqual(list(out[TARGET]), [0, 1, 0])
        self.assertNotIn("readmitted", out.columns)

    def test_features_never_include_identifiers_or_target(self):
        """D-012: identifiers, reference columns and the target are not features."""
        forbidden = set(REFERENCE) | {GROUP, TARGET, "readmitted"}
        self.assertFalse(forbidden & set(FEATURES))
        self.assertTrue(set(FEATURES) <= set(clean(self.raw).columns))

    def test_explicit_missing_levels(self):
        """D-008: missing payer and specialty become "Unknown", diagnoses "Missing"."""
        out = clean(self.raw)
        self.assertTrue((out["payer_code"] == "Unknown").all())
        self.assertTrue((out["medical_specialty"] == "Unknown").all())
        self.assertTrue((out["diag_3_group"] == "Missing").all())

    def test_medication_counts(self):
        """The summaries count every drug, rare ones included, before dropping them."""
        raw = raw_rows(n=1, insulin=["Up"], tolbutamide=["Steady"])
        out = clean(raw)
        self.assertEqual(out.loc[0, "n_meds_active"], 2)
        self.assertEqual(out.loc[0, "n_meds_changed"], 1)
        self.assertNotIn("tolbutamide", out.columns)

    def test_alternative_options(self):
        """Alternatives of D-007, D-009, D-006 add or change one column each."""
        raw = raw_rows(
            n=2,
            tolbutamide=["Steady", "No"],
            medical_specialty=["Surgery-Neuro", "SomethingNew"],
            weight=["[75-100)", np.nan],
        )
        out = clean(raw, rare_meds="group", specialty="clinical", weight_flag=True)
        self.assertEqual(list(out["other_meds"]), ["Yes", "No"])
        self.assertEqual(list(out["medical_specialty"]), ["Surgery", "Other"])
        self.assertEqual(list(out["weight_recorded"]), [1, 0])


class TestSplits(unittest.TestCase):
    """No patient is ever on both sides of a split."""

    def setUp(self):
        """300 encounters of 100 patients, three each."""
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame(
            {
                "encounter_id": rng.permutation(300),
                GROUP: np.repeat(np.arange(100), 3),
                TARGET: rng.integers(0, 2, 300),
            }
        )

    def test_split_by_patient(self):
        """The three sets share no patient and together hold every row."""
        train, val, test = split_by_patient(self.df, seed=42)
        sets = [set(part[GROUP]) for part in (train, val, test)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(len(train) + len(val) + len(test), len(self.df))

    def test_split_stratified_by_patient(self):
        """70/15/15, no shared patient, every row once, the same `<30` rate (D-039)."""
        rng = np.random.default_rng(1)
        visits = rng.integers(1, 4, 4000)  # 4,000 patients with 1 to 3 encounters
        df = pd.DataFrame(
            {
                "encounter_id": rng.permutation(visits.sum()),
                GROUP: np.repeat(np.arange(4000), visits),
                TARGET: (rng.random(visits.sum()) < 0.11).astype(int),
            }
        )
        parts = split_stratified_by_patient(df, seed=2026)
        sets = [set(part[GROUP]) for part in parts]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(
            sorted(pd.concat(parts)["encounter_id"]), sorted(df["encounter_id"])
        )
        for part, share in zip(parts, (0.70, 0.15, 0.15)):
            self.assertAlmostEqual(len(part) / len(df), share, delta=0.01)
            self.assertAlmostEqual(part[TARGET].mean(), df[TARGET].mean(), delta=0.005)

    def test_first_encounter_only(self):
        """One row per patient: the one with the smallest encounter_id."""
        first = first_encounter_only(self.df)
        self.assertEqual(len(first), 100)
        smallest = self.df.groupby(GROUP)["encounter_id"].min()
        self.assertTrue((first.set_index(GROUP)["encounter_id"] == smallest).all())


class TestPreprocessing(unittest.TestCase):
    """The preprocessing learns its levels from the rows it is fitted on only."""

    def test_rare_and_unseen_levels(self):
        """A level with < 100 fitting rows, or never seen, goes to "infrequent"."""
        fit = pd.DataFrame(
            {"x": [1.0] * 250, "colour": ["red"] * 150 + ["blue"] * 50 + ["green"] * 50}
        )
        prep = make_preprocessor(
            "onehot", numeric=["x"], categorical=["colour"], all_levels=()
        ).fit(fit)
        out = prep.transform(pd.DataFrame({"x": [1.0, 1.0], "colour": ["red", "pink"]}))
        self.assertEqual(
            list(out.columns), ["x", "colour_red", "colour_infrequent_sklearn"]
        )
        self.assertEqual(out["colour_infrequent_sklearn"].tolist(), [0.0, 1.0])

    def test_scaling_uses_fitting_rows(self):
        """Standardised with the mean and std of the fitting rows, not of new rows."""
        fit = pd.DataFrame({"x": [0.0, 2.0, 4.0], "colour": ["a", "a", "a"]})
        prep = make_preprocessor(
            "linear", numeric=["x"], categorical=["colour"], all_levels=()
        ).fit(fit)
        out = prep.transform(pd.DataFrame({"x": [2.0], "colour": ["a"]}))
        self.assertAlmostEqual(out["x"].iloc[0], 0.0)


class TestEvaluation(unittest.TestCase):
    """The metrics and the readable tables."""

    def test_perfect_ranking(self):
        """A model that ranks every positive first gets PR-AUC and ROC-AUC of 1."""
        s = scores(np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.9]))
        self.assertEqual(s["pr_auc"], 1.0)
        self.assertEqual(s["roc_auc"], 1.0)

    def test_paired_bootstrap(self):
        """A model against itself differs by 0; a better one has an interval above 0."""
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(500), 2)
        y = rng.integers(0, 2, 1000)
        good, noise = y + rng.normal(0, 0.8, 1000), rng.normal(size=1000)
        same = paired_patient_bootstrap(y, good, good, groups, n_boot=50)
        self.assertTrue((same.to_numpy() == 0).all())
        better = paired_patient_bootstrap(y, good, noise, groups, n_boot=50)
        self.assertGreater(better.loc["pr_auc", "low"], 0)

    def test_grouped_cv_scores(self):
        """One row per fold, and the folds never share a patient (asserted inside)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.normal(size=600)})
        y = pd.Series((X["x"] + rng.normal(size=600) > 1).astype(int))
        groups = pd.Series(np.repeat(np.arange(200), 3))
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        out = grouped_cv_scores(LogisticRegression(), X, y, groups, cv)
        self.assertEqual(list(out["fold"]), [1, 2, 3, 4, 5])
        self.assertTrue((out["roc_auc"] > 0.6).all())

    def test_tables(self):
        """The leaderboard is sorted by validation PR-AUC; cv_summary is mean ± std."""
        log = pd.DataFrame(
            [
                {
                    "model": m,
                    "family": "f",
                    "dataset": d,
                    "pr_auc": v,
                    "roc_auc": 0.6,
                    "precision_top10": 0.2,
                    "recall_top10": 0.2,
                }
                for m, d, v in [
                    ("A", "train", 0.3),
                    ("A", "validation", 0.20),
                    ("B", "train", 0.3),
                    ("B", "validation", 0.25),
                ]
            ]
        )
        self.assertEqual(list(leaderboard(log, 0.1).data.index), ["B", "A"])
        cv = log.assign(fold=1)
        self.assertIn("±", cv_summary(cv).iloc[0, 0])

    def test_rate_interval_accounts_for_patients(self):
        """Duplicating every patient's encounter keeps the rate, not the evidence."""
        rng = np.random.default_rng(0)
        one = pd.DataFrame(
            {"level": "a", "y": rng.integers(0, 2, 400), "patient": np.arange(400)}
        )
        twice = pd.concat([one, one])
        single = rate_by(one, "level", "y", "patient").loc["a"]
        double = rate_by(twice, "level", "y", "patient").loc["a"]
        p = one["y"].mean()
        binomial = np.sqrt(p * (1 - p) / 400 * 400 / 399)
        self.assertAlmostEqual((single["high"] - single["low"]) / 2, 1.96 * binomial)
        self.assertEqual(double["encounters"], 800)
        self.assertEqual(double["patients"], 400)
        self.assertAlmostEqual(
            double["high"] - double["low"], single["high"] - single["low"]
        )


class TestModelWrappers(unittest.TestCase):
    """The wrappers of src/models.py behave like scikit-learn classifiers."""

    def test_can_be_cloned(self):
        """Every cross-validation clones the model: this failed for raw CatBoost."""
        for model in [
            XGBAFTClassifier(),
            CatBoostNativeClassifier(),
            KerasMLPClassifier(),
        ]:
            self.assertEqual(clone(model).get_params(), model.get_params())

    def test_aft_does_not_diverge(self):
        """With a small sigma, the AFT used to give every row the same score."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2000, 3))
        y = (X[:, 0] + rng.normal(size=2000) > 1.2).astype(int)
        model = XGBAFTClassifier(distribution="extreme", sigma=0.6, n_estimators=50)
        p = model.fit(X, y).predict_proba(X)[:, 1]
        self.assertGreater(scores(y, p)["roc_auc"], 0.7)

    @unittest.skipUnless(
        importlib.util.find_spec("catboost"), "catboost not installed (pipeline CI)"
    )
    def test_catboost_reads_text_columns(self):
        """CatBoostNativeClassifier finds the categorical columns by itself."""
        X = pd.DataFrame({"x": np.arange(40.0), "colour": ["red", "blue"] * 20})
        y = np.array([0, 1] * 20)
        model = CatBoostNativeClassifier(iterations=10).fit(X, y)
        self.assertEqual(model.cat_features_, ["colour"])
        self.assertEqual(model.predict_proba(X).shape, (40, 2))

    def test_with_seed_reaches_nested_models(self):
        """with_seed sets the seed of every model inside an ensemble of pipelines."""
        from sklearn.ensemble import RandomForestClassifier, VotingClassifier
        from sklearn.pipeline import Pipeline

        ensemble = VotingClassifier(
            [
                ("a", Pipeline([("model", RandomForestClassifier(random_state=0))])),
                ("b", XGBAFTClassifier(random_state=0)),
            ]
        )
        reseeded = with_seed(ensemble, 7).get_params()
        self.assertEqual(reseeded["a__model__random_state"], 7)
        self.assertEqual(reseeded["b__random_state"], 7)
        self.assertEqual(ensemble.get_params()["b__random_state"], 0)


class TestCalibration(unittest.TestCase):
    """Calibration and cut-offs learn from patients the model was not fitted on."""

    def setUp(self):
        """3,000 encounters of 750 patients, about 15% positive."""
        rng = np.random.default_rng(0)
        self.X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["a", "b", "c"])
        logit = self.X["a"] + 0.5 * self.X["b"] - 2.2
        self.y = (rng.random(3000) < 1 / (1 + np.exp(-logit))).astype(int)
        self.groups = np.repeat(np.arange(750), 4)

    def pipelines(self):
        """One model with decision_function, one with predict_proba only."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return [
            make_pipeline(
                StandardScaler(), LogisticRegression(class_weight="balanced")
            ),
            make_pipeline(
                RandomForestClassifier(
                    n_estimators=30, min_samples_leaf=20, random_state=0
                )
            ),
        ]

    def test_out_of_fold_reference(self):
        """The reference is the calibrator applied to the scores it was fitted on.

        Isotonic regression keeps the mean of what it is fitted on, so the mean of the
        reference must equal the observed rate. Taking the wrong out-of-fold scores
        (predict_proba instead of decision_function) would break this.
        """
        from sklearn.model_selection import StratifiedGroupKFold

        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        for pipe in self.pipelines():
            model, reference = out_of_fold_calibration(
                pipe, self.X, self.y, self.groups, cv
            )
            self.assertEqual(len(reference), len(self.y))
            self.assertAlmostEqual(reference.mean(), self.y.mean(), places=6)
            self.assertEqual(model.predict_proba(self.X).shape, (3000, 2))

    def test_holdout_calibration_fixes_inflated_risks(self):
        """Balanced weights inflate the risks; calibrated, they match the rate."""
        pipe = self.pipelines()[0]
        fit, cal, new = slice(0, 1500), slice(1500, 2250), slice(2250, 3000)
        raw = clone(pipe).fit(self.X[fit], self.y[fit])
        self.assertGreater(raw.predict_proba(self.X[new])[:, 1].mean(), 0.3)
        model, reference = holdout_calibration(
            pipe, self.X[fit], self.y[fit], self.X[cal], self.y[cal]
        )
        self.assertAlmostEqual(reference.mean(), self.y[cal].mean(), places=6)
        p = model.predict_proba(self.X[new])[:, 1]
        self.assertAlmostEqual(p.mean(), self.y[new].mean(), delta=0.03)

    def test_cutoffs_and_tiers(self):
        """A 10% capacity flags the top 10% of the reference encounters."""
        p = np.linspace(0, 1, 1000, endpoint=False)
        y = (p >= 0.9).astype(int)
        cutoffs = capacity_cutoffs(p, {"High": 0.10})
        report = tier_report(y, p, cutoffs)
        self.assertAlmostEqual(report.loc["High", "share_flagged"], 0.10)
        self.assertEqual(report.loc["High", "observed_rate"], 1.0)
        self.assertEqual(report.loc["High", "recall"], 1.0)
        self.assertEqual(report.loc["All encounters", "share_flagged"], 1.0)

    def test_cutoffs_on_raw_scores_with_tied_risks(self):
        """Isotonic risks have ties; cut-offs on the raw score still flag 10%.

        Risks rounded to one decimal stand in for an isotonic step function: the top
        tenth of the encounters shares its risk with many others, so a cut-off on the
        risk flags too many. On the raw score (same order, no ties) it flags 10%.
        """
        raw = np.linspace(0, 1, 1000, endpoint=False)
        risk = np.floor(raw * 4) / 4  # four steps: 250 encounters per value
        y = (raw >= 0.9).astype(int)
        on_risk = tier_report(y, risk, capacity_cutoffs(risk, {"High": 0.10}))
        self.assertGreater(on_risk.loc["High", "share_flagged"], 0.2)
        cutoffs = capacity_cutoffs(raw, {"High": 0.10})
        on_raw = tier_report(y, risk, cutoffs, score=raw)
        self.assertAlmostEqual(on_raw.loc["High", "share_flagged"], 0.10)
        self.assertEqual(on_raw.loc["High", "recall"], 1.0)

    def test_raw_scores_keep_the_order_of_the_risks(self):
        """Both options return raw scores that rank like the calibrated risks."""
        from scipy.stats import spearmanr
        from sklearn.model_selection import StratifiedGroupKFold

        pipe = self.pipelines()[1]
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
        model, reference, raw = out_of_fold_calibration(
            pipe, self.X, self.y, self.groups, cv, return_raw=True
        )
        self.assertEqual(len(raw), len(reference))
        p = model.predict_proba(self.X)[:, 1]
        score = raw_scores(model, self.X)
        self.assertGreaterEqual(spearmanr(p, score).statistic, 0.95)
        fit, cal = slice(0, 2000), slice(2000, 3000)
        model, reference, raw = holdout_calibration(
            pipe, self.X[fit], self.y[fit], self.X[cal], self.y[cal], return_raw=True
        )
        np.testing.assert_allclose(raw, raw_scores(model, self.X[cal]))


class TestLanguageModelData(unittest.TestCase):
    """The language model sees the features only, and each step its own patients."""

    def test_text_ignores_identifiers_and_outcome(self):
        cleaned = clean(raw_rows(2, readmitted=["<30", "NO"]))
        first, second = llm.training_records(cleaned)
        self.assertEqual(first["prompt"], second["prompt"])
        self.assertEqual((first["completion"], second["completion"]), ("Yes", "No"))
        self.assertNotIn("encounter", first["prompt"])
        self.assertNotIn("patient nbr", first["prompt"])

    def test_parts_and_balanced_sample(self):
        rng = np.random.default_rng(0)
        train = pd.DataFrame(
            {
                "patient_nbr": rng.integers(800, size=2000),
                TARGET: (rng.random(2000) < 0.12).astype(int),
            }
        )
        parts = llm.split_training_rows(train)
        fit, calibration = (set(p["patient_nbr"]) for p in parts.values())
        self.assertFalse(fit & calibration)
        sample = llm.balanced_sample(parts["fit"])
        self.assertEqual(sample[TARGET].mean(), 0.5)
        self.assertTrue(set(sample["patient_nbr"]) <= fit)


class TestSelection(unittest.TestCase):
    """The votes learn only from the rows given, and keep the useful, non-repeated ones."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n = 4000
        signal = rng.normal(size=n)
        cls.y = (signal + rng.normal(size=n) > 1.3).astype(int)
        cls.X = pd.DataFrame(
            {
                "signal": signal,
                "copy": signal * 2 + 1,
                "noise": rng.normal(size=n),
                "useful_group": np.where(cls.y == 1, "a", rng.choice(["a", "b"], n)),
                "noise_group": rng.choice(["x", "y", "z"], n),
            }
        )
        cls.numeric = ["signal", "copy", "noise"]
        cls.categorical = ["useful_group", "noise_group"]

    def votes(self, rows=slice(None)):
        return selection.vote(
            self.X.iloc[rows], self.y[rows], self.numeric, self.categorical, keep=3
        )

    def test_useful_variables_get_more_votes_than_noise(self):
        table = self.votes()
        self.assertGreater(table.loc["signal", "votes"], table.loc["noise", "votes"])
        self.assertGreater(
            table.loc["useful_group", "votes"], table.loc["noise_group", "votes"]
        )

    def test_votes_depend_only_on_the_rows_given(self):
        first = self.votes(slice(0, 2000))
        shuffled_outside = self.X.copy()
        shuffled_outside.iloc[2000:] = (
            shuffled_outside.iloc[2000:].sample(frac=1, random_state=1).to_numpy()
        )
        again = selection.vote(
            shuffled_outside.iloc[:2000],
            self.y[:2000],
            self.numeric,
            self.categorical,
            keep=3,
        )
        pd.testing.assert_frame_equal(first, again)

    def test_a_repeated_variable_is_dropped(self):
        table = self.votes()
        kept = selection.select(table, self.X, 0, numeric=self.numeric)
        self.assertEqual(len({"signal", "copy"} & set(kept)), 1)

    def selector(self):
        return selection.SelectedPreprocessor(
            "onehot", 3, self.numeric, self.categorical, keep=3
        )

    def test_selector_keeps_the_input_format_and_ignores_the_rest(self):
        pre = self.selector().fit(self.X, self.y)
        self.assertTrue({"signal", "copy"} & set(pre.kept_))
        self.assertNotIn("noise_group", pre.kept_)
        dropped = [c for c in self.X if c not in pre.kept_]
        changed = self.X.copy()
        changed[dropped] = changed[dropped].iloc[::-1].to_numpy()
        pd.testing.assert_frame_equal(pre.transform(self.X), pre.transform(changed))
        # The same columns, in the same order, on rows it was not fitted on
        self.assertEqual(
            list(pre.transform(self.X.tail(5)).columns),
            list(pre.transform(self.X.head(5)).columns),
        )

    def test_selector_learns_only_from_the_rows_it_is_fitted_on(self):
        first = self.selector().fit(self.X.iloc[:2000], self.y[:2000])
        other = self.X.copy()
        other.iloc[2000:] = other.iloc[2000:].sample(frac=1, random_state=3).to_numpy()
        again = self.selector().fit(other.iloc[:2000], self.y[:2000])
        self.assertEqual(first.kept_, again.kept_)
        # Cloning gives an unfitted copy: nothing is carried from one fit to the next
        self.assertFalse(hasattr(clone(first), "kept_"))

    def test_selector_for_models_with_native_categories(self):
        """`none` gives the kept raw columns; `ordinal` feeds HGB's native categories."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import Pipeline

        raw = selection.SelectedPreprocessor(
            "none", 3, self.numeric, self.categorical, keep=3
        ).fit(self.X, self.y)
        pd.testing.assert_frame_equal(raw.transform(self.X), self.X[raw.kept_])
        hgb = Pipeline(
            [
                (
                    "prep",
                    selection.SelectedPreprocessor(
                        "ordinal", 3, self.numeric, self.categorical, keep=3
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=10, categorical_features="from_dtype"
                    ),
                ),
            ]
        ).fit(self.X, self.y)
        self.assertTrue(hgb.named_steps["model"].is_categorical_.any())
        self.assertEqual(hgb.predict_proba(self.X.head(5)).shape, (5, 2))

    def test_cached_votes_equal_fresh_votes(self):
        """The memoised vote returns exactly the vote computed from scratch."""
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            cached = selection.cached_vote(folder)
            args = (self.X, self.y, self.numeric, self.categorical, 3)
            first, second = cached(*args), cached(*args)
        pd.testing.assert_frame_equal(first, self.votes())
        pd.testing.assert_frame_equal(second, first)

    @unittest.skipUnless(
        importlib.util.find_spec("interpret") and importlib.util.find_spec("lightgbm"),
        "interpret or lightgbm not installed (pipeline CI)",
    )
    def test_search_builds_both_arms_of_every_family(self):
        """Same families with and without the selection; the selection searches min_votes."""
        import search

        plain = search.families(42, 7.8)
        chosen = search.families(42, 7.8, select=True)
        self.assertEqual(list(plain), list(chosen))
        for name in plain:
            clone(plain[name]["pipe"]), clone(chosen[name]["pipe"])
            self.assertNotIn("prep__min_votes", plain[name]["space"])
            self.assertEqual(
                chosen[name]["space"]["prep__min_votes"], search.MIN_VOTES_CHOICES
            )
            self.assertIsInstance(
                chosen[name]["pipe"].named_steps["prep"], selection.SelectedPreprocessor
            )
            self.assertGreater(chosen[name]["n_iter"], 0)

    def test_the_switch_of_the_final_model(self):
        from sklearn.compose import ColumnTransformer

        import final_model

        off = final_model.build_pipeline(select=False)
        on = final_model.build_pipeline(select=True)
        self.assertIsInstance(off.named_steps["prep"], ColumnTransformer)
        self.assertIsInstance(on.named_steps["prep"], selection.SelectedPreprocessor)
        self.assertEqual(
            off.named_steps["model"].get_params(), on.named_steps["model"].get_params()
        )

    def test_explanations_work_when_a_variable_is_left_out(self):
        from xgboost import XGBClassifier

        numeric, categorical = ["signal", "copy"], ["useful_group"]
        pipe = make_pipeline(
            "onehot",
            XGBClassifier(n_estimators=5, n_jobs=1),
            numeric=numeric,
            categorical=categorical,
            all_levels=(),
        ).fit(self.X, self.y)
        features = list(self.X.columns)
        effect = contributions(pipe, self.X.head(50), features)
        self.assertEqual(list(effect.columns), features + ["bias"])
        self.assertTrue((effect[["noise", "noise_group"]] == 0).all().all())
        raw = pipe.predict_proba(self.X.head(50))[:, 1]
        np.testing.assert_allclose(
            effect.sum(axis=1), np.log(raw / (1 - raw)), atol=1e-4
        )


if __name__ == "__main__":
    unittest.main()
