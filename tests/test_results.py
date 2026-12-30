"""Check the stability calculations and the saved Assignment 2 measurements."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.partition_study import compare_changes, select_model, summarize_stability


class StabilityTests(unittest.TestCase):
    def setUp(self):
        # The shorter period carries more target energy than the longer period.
        self.blocks = pd.DataFrame({
            "begin": [1, 4], "end": [3, 4], "energy_share": [0.25, 0.75],
            "A": [0.4, -0.2], "B": [0.4, -0.1],
        })

    def test_energy_weighting_and_weakest_period(self):
        summary = summarize_stability(self.blocks, ["A", "B"])
        self.assertAlmostEqual(summary.loc["A", "Pooled"], -0.05)
        self.assertAlmostEqual(summary.loc["A", "Range"], 0.6)
        self.assertEqual(summary.loc["A", "Weakest dates"], "4–4")

    def test_invalid_shares_and_missing_scores(self):
        for shares in ([0.25, 0.5], [1.1, -0.1], [1.0, 0.0]):
            with self.subTest(shares=shares), self.assertRaises(ValueError):
                summarize_stability(self.blocks.assign(energy_share=shares), ["A"])
        with self.assertRaises(ValueError):
            summarize_stability(self.blocks.assign(A=[0.4, np.nan]), ["A"])

    def test_change_direction_and_tied_blocks(self):
        scores = pd.DataFrame({"Validation": [0.5, 0.4], "Test": [-0.05, 0.025]}, index=["A", "B"])
        result = compare_changes(scores, self.blocks, [("B", "A")]).iloc[0]
        self.assertAlmostEqual(result["Validation"], -0.1)
        self.assertAlmostEqual(result["Test"], 0.075)
        self.assertEqual(result["Blocks won"], 1)
        self.assertEqual(result["Smallest change"], 0)


class RecordedResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "results" / "assignment2_scores.json"
        cls.report = json.loads(path.read_text(encoding="utf-8"))
        cls.blocks = pd.DataFrame(cls.report["test_blocks"])
        cls.scores = pd.DataFrame({
            "Validation": cls.report["validation"], "Test": cls.report["test"],
        }).loc[list(cls.report["test"])]

    def test_dates_and_rows_cover_both_holdouts(self):
        parts = self.report["partitions"]
        for n in (1, 2, 3):
            self.assertLess(parts[str(n)]["last"], parts[str(n + 1)]["first"])
        for name, part in [("validation", parts["3"]), ("test", parts["4"])]:
            blocks = self.report[name + "_blocks"]
            dates = [d for b in blocks for d in range(b["begin"], b["end"] + 1)]
            self.assertEqual(dates, list(range(part["first"], part["last"] + 1)))
            self.assertEqual(sum(b["rows"] for b in blocks), part["rows"])

    def test_selection_and_all_seven_test_scores(self):
        self.assertEqual(select_model(self.report["validation"]), self.report["selected"])
        self.assertEqual(len(self.scores), 7)
        pooled = summarize_stability(self.blocks, self.scores.index)["Pooled"]
        rmse = pd.Series(self.report["test_weighted_rmse"]).loc[self.scores.index]
        for recovered in [pooled, 1 - (rmse / rmse["Zero"]) ** 2]:
            np.testing.assert_allclose(recovered, self.scores.Test, rtol=0, atol=1e-12)

    def test_reported_changes_and_stability(self):
        pairs = [("Raw/100", "Raw/60"), ("Count/100", "Raw/100"), ("Count/100", "Ridge")]
        table = compare_changes(self.scores, self.blocks, pairs)
        self.assertEqual(table["Blocks won"].tolist(), [4, 1, 3])
        np.testing.assert_allclose(table.Test, [0.00189167, -0.00005559, -0.00100083],
                                   rtol=0, atol=5e-9)
        self.assertGreater(table["Smallest change"].iloc[0], 0)
        # Independently re-pool the remaining blocks for each omitted period.
        leaders = []
        for i in self.blocks.index:
            rest = self.blocks.drop(i)
            gap = np.average(rest["Count/100"] - rest["Ridge"], weights=rest.energy_share)
            if gap > 0:
                leaders.append((self.blocks.loc[i, "begin"], self.blocks.loc[i, "end"]))
                self.assertAlmostEqual(gap, 0.00068506, places=8)
        self.assertEqual(leaders, [(766, 807)])
