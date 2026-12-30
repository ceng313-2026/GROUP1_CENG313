"""In-memory reference for the chronological four-partition experiment."""

import numpy as np

from .data import FEATURES, TARGET, WEIGHT, boosting_inputs
from .models import _boosting_model, _check_dates, fit_ridge, weighted_zero_mean_r2


INPUTS = {
    "Raw": {},
    "Both": {"missing_count": True, "magnitude": True},
    "Count": {"missing_count": True},
    "Magnitude": {"magnitude": True},
}
CHECKPOINTS = (20, 40, 60, 80, 100)


def select_model(validation_scores):
    """Choose the highest validation score, keeping the first entry on ties."""
    if not validation_scores or not all(np.isfinite(v) for v in validation_scores.values()):
        raise ValueError("Provide finite validation scores for the candidates.")
    return max(validation_scores, key=validation_scores.get)


def _score(rows, ridge, trees, candidates):
    """Score each requested checkpoint while advancing each fitted model once."""
    y, weights = rows[TARGET], rows[WEIGHT]
    scores = {
        "Zero": weighted_zero_mean_r2(y, np.zeros(len(rows)), weights),
        "Ridge": weighted_zero_mean_r2(y, ridge.predict(rows[FEATURES].astype(float)), weights),
    }
    for name, model in trees.items():
        x = boosting_inputs(rows, **INPUTS[name])
        for stage, pred in enumerate(model.staged_predict(x), start=1):
            label = f"{name}/{stage}"
            if label in candidates:
                scores[label] = weighted_zero_mean_r2(y, pred, weights)
    return scores


def run_partition_study(train, validation, test):
    """Use prepared frames for partitions 1+2, 3 and 4, respectively.

    This reference needs enough memory for the training matrix and its copies.
    The fitted models remain fixed after training on the first two partitions.
    """
    _check_dates(train, validation)
    _check_dates(validation, test)
    ridge = fit_ridge(train[FEATURES + [TARGET, WEIGHT]].astype(float))
    trees = {}
    for name, options in INPUTS.items():
        trees[name] = _boosting_model("More rounds").fit(
            boosting_inputs(train, **options), train[TARGET], sample_weight=train[WEIGHT]
        )

    candidates = [f"{name}/{stage}" for name in INPUTS for stage in CHECKPOINTS]
    scores = _score(validation, ridge, trees, candidates)
    selected = select_model(scores)
    best_tree = max(candidates, key=scores.get)
    best_raw = max(CHECKPOINTS, key=lambda stage: scores[f"Raw/{stage}"])

    # Retain the 60-tree reference and hold tree count fixed across feature sets.
    report = {"Raw/60", best_tree} | {f"{name}/{best_raw}" for name in INPUTS}
    return {
        "selected": selected,
        "validation": scores,
        "train": _score(train, ridge, trees, report),
        "test": _score(test, ridge, trees, report),
    }
