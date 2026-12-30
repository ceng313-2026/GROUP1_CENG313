"""End-to-end checks on small artificial Parquet files. No market data required."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from src.data import FEATURES, TARGET, WEIGHT
from src.experiment_data import find_partitions, inspect_partitions, training_medians
from src.experiment_scores import score_batches
from src.partition_study import CHECKPOINTS, INPUTS, comparison_labels, run_partition_study
from src.run_experiment import run_experiment, verify_report


def synthetic_partition(number):
    rng = np.random.default_rng(number)
    n = 170 * 4
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))).astype("float32"), columns=FEATURES)
    frame["date_id"] = 170 * number + np.arange(n) // 4
    frame["time_id"] = np.arange(n) % 4
    frame["symbol_id"] = 0
    frame[WEIGHT] = rng.uniform(0.1, 2.0, n)
    frame[TARGET] = frame.feature_06.abs() + 0.1 * rng.normal(size=n)
    frame["feature_00"] = np.nan
    frame.loc[::7, "feature_06"] = np.nan
    return frame


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = {}
        for number in range(1, 5):
            folder = self.root / "train.parquet" / f"partition_id={number}"
            folder.mkdir(parents=True)
            path = folder / "part-0.parquet"
            synthetic_partition(number).to_parquet(path, index=False)
            self.paths[number] = path

    def test_flat_download_names_do_not_determine_dates(self):
        flat = self.root / "flat"
        flat.mkdir()
        for number, path in self.paths.items():
            path.rename(flat / f"download-{8 - number}.parquet")
        found = find_partitions(flat)
        self.assertEqual(found[1][0].name, "download-7.parquet")
        self.assertEqual(inspect_partitions(found, batch_size=23)["4"]["first"], 680)
        with self.assertRaises(FileNotFoundError):
            find_partitions(self.root)

    def test_date_bounds_and_cross_batch_duplicates(self):
        paths = find_partitions(self.root)
        with self.assertRaisesRegex(ValueError, "date range"):
            inspect_partitions({**paths, 1: paths[2]})
        rows = synthetic_partition(1)
        rows.iloc[10] = rows.iloc[9]
        rows.to_parquet(self.paths[1], index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inspect_partitions(paths, batch_size=10)

    def test_medians_use_training_only(self):
        files = [self.paths[1], self.paths[2]]
        m = training_medians(files, 1360, batch_size=97)
        column = pd.concat([synthetic_partition(i).feature_06 for i in (1, 2)])
        self.assertEqual(m[0], 0)
        self.assertAlmostEqual(m[6], column.median(), places=6)

    def test_daily_errors_across_batch_boundaries(self):
        # Ridge always predicts one. Zero wins day 1, ties day 2 and loses day 3.
        dates = np.repeat([1, 2, 3], 2)
        x = np.zeros((6, len(FEATURES)))
        y = np.array([0.1, 0.2, 0.5, 0.5, 0.9, 1.1])
        w = np.arange(1, 7)
        ridge = np.zeros(len(FEATURES)), np.r_[np.zeros(len(FEATURES)), 1.0]
        chunks = [(dates[s], x[s], y[s], w[s]) for s in (slice(3), slice(3, None))]
        result = score_batches(chunks, ridge, {}, ["Zero", "Ridge"], "test", "Zero")
        self.assertEqual(result["days_won"], 1)
        self.assertEqual([b["rows"] for b in result["blocks"]], [2, 2, 2])
        expected = np.sqrt(np.average((1 - y) ** 2, weights=w))
        self.assertAlmostEqual(result["weighted_rmse"]["Ridge"], expected)

    def test_existing_outputs_are_safe(self):
        with self.assertRaises(FileExistsError):
            run_experiment(self.root, self.root)

    def test_verification_rejects_incomplete_or_changed_results(self):
        expected = {"scores": [0.25], "winner": "Ridge"}
        verify_report({"scores": [0.25 + 1e-12], "winner": "Ridge"}, expected)
        for changed in [{}, {"scores": [], "winner": "Ridge"}, {"scores": [0.24], "winner": "Ridge"}]:
            with self.assertRaises(ValueError):
                verify_report(changed, expected)

    def test_plan_retains_matching_checkpoints_if_raw_peaks_early(self):
        scores = {f"{label}/{stage}": 0.0 for label in INPUTS for stage in CHECKPOINTS}
        scores.update({"Raw/40": 0.2, "Count/80": 0.3, "Ridge": 0.4, "Zero": 0.0})
        labels = comparison_labels(scores)
        self.assertEqual(len(labels), len(set(labels)))
        self.assertTrue({"Count/80", "Raw/60", "Ridge", "Zero"}.issubset(labels))
        for label in INPUTS:
            self.assertIn(f"{label}/40", labels)
            self.assertIn(f"{label}/100", labels)

    @unittest.skipUnless(sklearn.__version__ == "1.10.0", "Install requirements-experiment.txt")
    def test_cli_matches_independent_in_memory_fits(self):
        output = self.root / "output"
        command = [sys.executable, "-m", "src.run_experiment", "--input", str(self.root),
                   "--output", str(output)]
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        self.assertEqual({p.name for p in output.iterdir()}, {
            "selection.json", "assignment2_scores.json", "tree_diagnostics.png",
            "feature_stability.png", "validation_test.png", "test_periods.png",
        })
        for plot in output.glob("*.png"):
            self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        report = json.loads((output / "assignment2_scores.json").read_text())
        selection = json.loads((output / "selection.json").read_text())
        train = pd.concat([synthetic_partition(i) for i in (1, 2)], ignore_index=True)
        with threadpool_limits(limits=1):
            reference = run_partition_study(train, synthetic_partition(3), synthetic_partition(4))
        self.assertEqual(report["selected"], reference["selected"])
        self.assertEqual(selection["selected"], report["selected"])
        self.assertEqual(selection["evaluated"], list(report["test"]))
        self.assertEqual(len(report["validation"]), 22)
        for split in ["train", "validation", "test"]:
            for name, value in reference[split].items():
                self.assertAlmostEqual(report[split][name], value, places=10)
        for name, value in report["test"].items():
            pooled = sum(b["energy_share"] * b[name] for b in report["test_blocks"])
            self.assertAlmostEqual(pooled, value, places=12)
