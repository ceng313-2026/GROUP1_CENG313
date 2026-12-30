"""Offline checks for the Assignment 2 pipeline using only artificial rows."""

import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.data import FEATURES, TARGET, WEIGHT, boosting_inputs, prepare_rows
from src.models import score_date_blocks, weighted_zero_mean_r2
from src.partition_study import run_partition_study, select_model


def synthetic_rows():
    rng = np.random.default_rng(42)
    rows = pd.DataFrame(rng.normal(size=(1200, 79)), columns=FEATURES)
    rows["date_id"] = np.arange(len(rows)) // 100
    rows["time_id"] = np.arange(len(rows)) % 100
    rows["symbol_id"] = 0
    rows[WEIGHT] = rng.uniform(0.5, 2, len(rows))
    rows[TARGET] = rows.feature_06.abs() - 0.8 + rng.normal(0, 0.1, len(rows))
    rows["feature_00"] = np.nan
    rows.loc[::7, "feature_06"] = np.nan
    return rows


class DataAndMetricTests(unittest.TestCase):
    def test_weighted_zero_mean_score(self):
        # Weighted error is 2, and the uncentered denominator is 2 + 4.
        self.assertAlmostEqual(weighted_zero_mean_r2([1, 2], [0, 2], [2, 1]), 1 - 2 / 6)
        self.assertEqual(weighted_zero_mean_r2([1, 2], [0, 0], [2, 1]), 0)
        for y, pred, w in [([0], [0], [1]), ([1], [1], [-1]), ([1], [np.nan], [1])]:
            with self.subTest(y=y, pred=pred, w=w), self.assertRaises(ValueError):
                weighted_zero_mean_r2(y, pred, w)

    def test_cleaning_and_conflicting_keys(self):
        rows = synthetic_rows().iloc[:5].copy()
        rows.loc[1, WEIGHT] = 0
        rows.loc[2, TARGET] = np.nan
        rows.loc[3, "feature_02"] = np.inf
        clean = prepare_rows(pd.concat([rows.iloc[::-1], rows.iloc[:1]]))
        self.assertEqual(clean.time_id.tolist(), [0, 3, 4])
        self.assertTrue(pd.isna(clean.loc[1, "feature_02"]))
        conflict = rows.iloc[:1].copy()
        conflict[TARGET] += 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare_rows(pd.concat([rows, conflict]))

    def test_features_depend_only_on_the_current_predictors(self):
        rows = synthetic_rows().iloc[:2].copy()
        rows.loc[1, "feature_06"] = -3.5
        options = dict(missing_count=True, magnitude=True)
        inputs = boosting_inputs(rows, **options)
        self.assertEqual(inputs.columns.tolist(), FEATURES + ["missing_count", "abs_feature_06"])
        self.assertEqual(inputs.missing_count.tolist(), [2, 1])
        np.testing.assert_allclose(inputs.abs_feature_06, [np.nan, 3.5])
        changed = rows.iloc[[1]].assign(responder_6=99, weight=2, symbol_id=9)
        pd.testing.assert_frame_equal(inputs.iloc[[1]], boosting_inputs(changed, **options))

    def test_date_blocks_require_aligned_predictions(self):
        rows = synthetic_rows().iloc[:200]
        predictions = pd.DataFrame({"Perfect": rows[TARGET]})
        blocks = score_date_blocks(rows, predictions)
        self.assertEqual(blocks["Rows"].tolist(), [100, 100])
        self.assertEqual(blocks["Perfect"].tolist(), [1, 1])
        with self.assertRaisesRegex(ValueError, "index"):
            score_date_blocks(rows, predictions.iloc[::-1])


class PartitionStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(limits=1).restore_original_limits)
        rows = prepare_rows(synthetic_rows())
        cls.train, cls.valid, cls.test_rows = rows.iloc[:600], rows.iloc[600:900], rows.iloc[900:]
        cls.study = run_partition_study(cls.train, cls.valid, cls.test_rows)

    def test_checkpoint_grid_and_selection(self):
        scores = self.study["validation"]
        variants = ["Raw", "Count", "Magnitude", "Both"]
        expected = {f"{v}/{n}" for v in variants for n in (20, 40, 60, 80, 100)}
        self.assertEqual(set(scores), expected | {"Zero", "Ridge"})
        self.assertEqual(self.study["selected"], max(scores, key=scores.get))
        self.assertIn(self.study["selected"], self.study["test"])
        self.assertEqual(select_model({"first": 0.1, "second": 0.1}), "first")
        with self.assertRaises(ValueError):
            select_model({"first": 0.1, "second": np.nan})

    def test_staged_scores_match_separate_fits(self):
        for n in (20, 60, 100):
            with self.subTest(trees=n):
                model = HistGradientBoostingRegressor(
                    max_iter=n, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=100,
                    l2_regularization=1.0, early_stopping=False, random_state=42,
                )
                model.fit(self.train[FEATURES], self.train[TARGET], sample_weight=self.train[WEIGHT])
                pred = model.predict(self.valid[FEATURES])
                score = weighted_zero_mean_r2(self.valid[TARGET], pred, self.valid[WEIGHT])
                self.assertAlmostEqual(self.study["validation"][f"Raw/{n}"], score, places=12)

    def test_selection_ignores_held_out_targets(self):
        altered = self.test_rows.assign(responder_6=-self.test_rows[TARGET])
        rerun = run_partition_study(self.train, self.valid, altered)
        for key in ("selected", "train", "validation"):
            self.assertEqual(self.study[key], rerun[key])
        self.assertNotEqual(self.study["test"], rerun["test"])

    def test_overlapping_dates_are_rejected_at_both_boundaries(self):
        for valid, test in [(self.train, self.test_rows), (self.valid, self.valid)]:
            with self.assertRaisesRegex(ValueError, "dates"):
                run_partition_study(self.train, valid, test)
