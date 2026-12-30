"""Score fixed forecasts in batches, retaining only per-date error totals."""

import numpy as np

from .experiment_data import extend_features


def _tree_predictions(x, trees, checkpoints):
    """Advance each fit once and yield only the requested tree counts."""
    expanded = extend_features(x)
    for name, stages in checkpoints.items():
        model = trees[name]
        if not stages or min(stages) < 1 or max(stages) > model.n_iter_:
            raise ValueError(f"Invalid checkpoints for {name}: {stages}")
        if name == "Magnitude":
            inputs = np.column_stack((x, expanded[:, -1]))
        else:
            # Raw, Count and Both use consecutive prefixes of the 81 columns.
            width = {"Raw": x.shape[1], "Count": x.shape[1] + 1, "Both": x.shape[1] + 2}[name]
            inputs = np.ascontiguousarray(expanded[:, :width])
        if stages == {model.n_iter_}:
            yield f"{name}/{model.n_iter_}", model.predict(inputs)
            continue
        for stage, prediction in enumerate(model.staged_predict(inputs), start=1):
            if stage in stages:
                yield f"{name}/{stage}", prediction
            if stage == max(stages):
                break


def score_batches(batches, ridge, trees, labels, split, selected=None):
    """Pool weighted squared errors across batches before computing any R²."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    names = list(dict.fromkeys(["Zero", "Ridge", *labels]))
    if split == "test" and selected not in names:
        raise ValueError("Specify the validation winner before scoring the test split.")
    checkpoints = {}
    for label in names[2:]:
        name, stage = label.split("/")
        checkpoints.setdefault(name, set()).add(int(stage))

    medians, beta = ridge
    daily = {}
    for dates, x, y, w in batches:
        if not len(dates):
            continue
        days, group = np.unique(dates, return_inverse=True)
        y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
        if not np.isfinite(y).all() or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Expected finite targets and positive finite weights.")
        linear = np.where(np.isnan(x), medians, x) @ beta[:-1] + beta[-1]
        # The zero forecast's error is also the uncentered R² denominator.
        losses = {
            "Zero": np.bincount(group, weights=w * y * y),
            "Ridge": np.bincount(group, weights=w * (linear - y) ** 2),
        }
        for label, pred in _tree_predictions(x, trees, checkpoints):
            losses[label] = np.bincount(group, weights=w * (pred - y) ** 2)
        totals = np.column_stack([np.bincount(group), np.bincount(group, weights=w),
                                  *(losses[name] for name in names)])
        if not np.isfinite(totals).all():
            raise ValueError(f"Non-finite error totals on {split}.")
        for day, row in zip(days, totals):
            if day in daily:
                daily[day] += row
            else:
                daily[day] = row.copy()

    if not daily:
        raise ValueError(f"No rows to score on {split}.")
    dates = np.array(sorted(daily))
    totals = np.stack([daily[d] for d in dates])
    counts, weights = totals[:, 0], totals[:, 1]
    errors = dict(zip(names, totals[:, 2:].T))
    energy = errors["Zero"]

    def scores(index):
        denominator = energy[index].sum()
        if denominator <= 0:
            raise ValueError(f"Zero target energy on {split} dates {dates[index][0]}–{dates[index][-1]}.")
        return {name: 1 - float(loss[index].sum() / denominator) for name, loss in errors.items()}

    indices = np.arange(len(dates))
    pooled = scores(indices)
    blocks = []
    if split != "train":
        for idx in np.array_split(indices, min(4, len(dates))):
            block = {"begin": int(dates[idx[0]]), "end": int(dates[idx[-1]]),
                     "rows": int(counts[idx].sum())}
            if split == "test":
                block["energy_share"] = float(energy[idx].sum() / energy.sum())
            block.update(scores(idx))
            blocks.append(block)
    days_won = None
    if split == "test":
        days_won = int((errors[selected] < errors["Ridge"]).sum())
    return {
        "scores": pooled,
        "blocks": blocks,
        "weighted_rmse": {name: float(np.sqrt(e.sum() / weights.sum())) for name, e in errors.items()},
        "days_won": days_won,
        "rows": int(counts.sum()),
    }
