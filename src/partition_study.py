"""In-memory reference for the chronological four-partition experiment."""

import numpy as np
import pandas as pd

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


def comparison_labels(validation_scores):
    """Keep the plotted references, matched variants and best validation booster."""
    raw_stage = max(CHECKPOINTS, key=lambda n: validation_scores[f"Raw/{n}"])
    candidates = [f"{name}/{n}" for name in INPUTS for n in CHECKPOINTS]
    best_tree = max(candidates, key=validation_scores.get)
    labels = ["Zero", "Ridge", "Raw/60", "Raw/100", "Count/100", "Magnitude/100", "Both/100"]
    labels.extend(f"{name}/{raw_stage}" for name in INPUTS)
    labels.append(best_tree)
    return list(dict.fromkeys(labels))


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
    report = comparison_labels(scores)
    return {
        "selected": selected,
        "validation": scores,
        "train": _score(train, ridge, trees, report),
        "test": _score(test, ridge, trees, report),
    }


def summarize_stability(blocks, models):
    """Pool block R² by target energy and describe each model's observed range."""
    scores = blocks[list(models)]
    shares = blocks["energy_share"]
    if len(blocks) < 2 or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Provide at least two blocks with finite scores.")
    if not shares.gt(0).all() or not np.isclose(shares.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Positive energy shares must sum to one.")
    dates = blocks["begin"].astype(str) + "–" + blocks["end"].astype(str)
    return pd.DataFrame({
        "Pooled": shares @ scores,
        "Lowest": scores.min(),
        "Highest": scores.max(),
        "Range": scores.max() - scores.min(),
        "Weakest dates": scores.idxmin().map(dates),
    })


def compare_changes(scores, blocks, pairs):
    """Compare fixed forecasts on identical rows. Ties do not count as wins."""
    rows = []
    for candidate, reference in pairs:
        delta = scores.loc[candidate] - scores.loc[reference]
        by_block = blocks[candidate] - blocks[reference]
        rows.append({
            "Comparison": f"{candidate} − {reference}",
            "Validation": delta["Validation"],
            "Test": delta["Test"],
            "Blocks won": int(by_block.gt(0).sum()),
            "Smallest change": by_block.min(),
            "Largest change": by_block.max(),
        })
    return pd.DataFrame(rows).set_index("Comparison")
