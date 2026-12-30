"""Run the chronological Assignment 2 study from local Parquet files."""

import argparse
from datetime import datetime
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from .experiment_data import find_partitions, inspect_partitions, read_batches, training_medians
from .experiment_fit import fit_models
from .experiment_scores import score_batches
from .partition_study import CHECKPOINTS, INPUTS, comparison_labels, select_model


LOG = logging.getLogger(__name__)
REFERENCE = Path(__file__).resolve().parents[1] / "results" / "assignment2_scores.json"


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(directory, output):
    """Fit on 1+2, select on 3, and evaluate the frozen forecasts on 4."""
    from .utils import save_experiment_plots

    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    files = find_partitions(directory)
    parts = inspect_partitions(files)
    output.mkdir(parents=True, exist_ok=True)
    train_files = files[1] + files[2]
    count = parts["1"]["rows"] + parts["2"]["rows"]
    train_batches = partial(read_batches, train_files)
    LOG.info("Computing training medians from %d rows", count)
    medians = training_medians(train_files, count)
    ridge, trees = fit_models(train_batches, count, medians)

    candidates = [f"{name}/{n}" for name in INPUTS for n in CHECKPOINTS]
    LOG.info("Scoring %d checkpoints and two baselines on partition 3", len(candidates))
    valid = score_batches(read_batches(files[3]), ridge, trees, candidates, "validation")
    scores = valid["scores"]
    selected = select_model(scores)
    labels = comparison_labels(scores)
    _save(output / "selection.json", {"selected": selected, "evaluated": labels,
                                      "validation_score": scores[selected]})
    LOG.info("Frozen validation choice: %s. Scoring partition 4", selected)
    test = score_batches(read_batches(files[4]), ridge, trees, labels, "test", selected)
    LOG.info("Scoring training rows with the same fitted models")
    train = score_batches(train_batches(), ridge, trees, labels, "train")
    if (train["rows"], valid["rows"], test["rows"]) != (count, parts["3"]["rows"], parts["4"]["rows"]):
        raise ValueError("Row counts changed during the run.")
    report = {
        "partitions": parts, "selected": selected,
        "train": train["scores"], "validation": scores,
        "validation_blocks": [{k: b[k] for k in ["begin", "end", "rows", *labels]}
                              for b in valid["blocks"]],
        "test": test["scores"], "test_blocks": test["blocks"],
        "test_days_won_vs_ridge": test["days_won"], "test_weighted_rmse": test["weighted_rmse"],
    }
    _save(output / REFERENCE.name, report)
    save_experiment_plots(report, output)
    return report


def verify_report(actual, expected, path="report"):
    """Compare the entire report, allowing only small numerical rounding errors."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Different fields at {path}")
        for key in expected:
            verify_report(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Different list length at {path}")
        for i, item in enumerate(expected):
            verify_report(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=0, atol=1e-10):
            raise ValueError(f"Mismatch at {path}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Mismatch at {path}: {actual} vs {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train.parquet"),
                        help="Training directory or folder of individual Parquet downloads")
    parser.add_argument("--output", type=Path, help="New or empty folder, defaults to a new run under runs/")
    parser.add_argument("--verify", action="store_true", help="Check all aggregates against the saved run")
    args = parser.parse_args()
    output = args.output or Path("runs") / datetime.now().strftime("assignment2-%Y%m%d-%H%M%S-%f")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import matplotlib
    matplotlib.use("Agg")
    pa.set_cpu_count(3)
    try:
        with threadpool_limits(limits=2, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
            report = run_experiment(args.input, output)
        LOG.info("Results saved in %s", output)
        for model, value in report["test"].items():
            LOG.info("Test R² %s %.8f", model, value)
        if args.verify:
            verify_report(report, json.loads(REFERENCE.read_text(encoding="utf-8")))
            LOG.info("All report fields match the recorded experiment.")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")


if __name__ == "__main__":
    main()
