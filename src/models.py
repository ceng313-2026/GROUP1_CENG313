import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET, WEIGHT, boosting_inputs


def weighted_zero_mean_r2(y, predictions, weights):
    y, predictions, weights = (np.asarray(v, dtype=np.float64) for v in (y, predictions, weights))
    if y.ndim != 1 or y.shape != predictions.shape or y.shape != weights.shape:
        raise ValueError("Expected three equally sized one-dimensional arrays.")
    if not all(np.isfinite(v).all() for v in (y, predictions, weights)) or (weights < 0).any():
        raise ValueError("Scores require finite inputs and nonnegative weights.")
    denominator = np.dot(weights, y ** 2)
    if denominator <= 0:
        raise ValueError("The weighted target sum of squares is zero.")
    return float(1 - np.dot(weights, (y - predictions) ** 2) / denominator)


def fit_ridge(frame, alpha=1.0):
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])
    pipeline.fit(frame[FEATURES], frame[TARGET], ridge__sample_weight=frame[WEIGHT])
    return pipeline


def export_ridge(model, destination):
    np.savez(destination, features=np.asarray(FEATURES), medians=model["impute"].statistics_,
             means=model["scale"].mean_, scales=model["scale"].scale_,
             coefficients=model["ridge"].coef_, intercept=model["ridge"].intercept_)


BOOSTING_GRID = {
    "Reference": (0.05, 60, 7, 100, 1.0),
    "Slower": (0.025, 60, 7, 100, 1.0),
    "More rounds": (0.05, 100, 7, 100, 1.0),
    "More leaves": (0.05, 60, 15, 100, 1.0),
    "Smaller leaves": (0.05, 60, 7, 50, 1.0),
    "Stronger L2": (0.05, 60, 7, 100, 10.0),
}
PARAMETERS = ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")


def _boosting_model(setting):
    """Keep tree settings identical when we change the input features."""
    return HistGradientBoostingRegressor(
        **dict(zip(PARAMETERS, BOOSTING_GRID[setting])),
        loss="squared_error", early_stopping=False, random_state=42,
    )


def fit_boosting(frame, setting="Reference"):
    """Fit a named candidate on the 79 original inputs."""
    return _boosting_model(setting).fit(frame[FEATURES], frame[TARGET], sample_weight=frame[WEIGHT])


def tune_boosting(train):
    """Select on three expanding windows of the outer training dates only."""
    dates = np.sort(train.date_id.unique())
    if len(dates) < 4 or train.date_id.isna().any():
        raise ValueError("Tuning requires at least four distinct, known training dates.")
    width = max(1, round(len(dates) * 0.15))
    records = []
    predictions = {name: [] for name in BOOSTING_GRID}
    held = []
    for fold in range(1, 4):
        start = len(dates) - (4 - fold) * width
        block = dates[start:start + width]
        past = train.loc[train.date_id < block[0]]
        future = train.loc[train.date_id.isin(block)]
        held.append(future[[TARGET, WEIGHT]])
        for name in BOOSTING_GRID:
            model = fit_boosting(past, name)
            pred = model.predict(future[FEATURES])
            predictions[name].append(pred)
            score = (weighted_zero_mean_r2(future[TARGET], pred, future[WEIGHT])
                     if future[TARGET].ne(0).any() else np.nan)
            records.append({"Setting": name, "Fold": fold, "Train end": dates[start - 1],
                            "Valid start": block[0], "Valid end": block[-1],
                            "Rows": len(future), "R2": score})
    rows = pd.concat(held)
    results = pd.DataFrame.from_dict(BOOSTING_GRID, orient="index", columns=PARAMETERS)
    results["Pooled R2"] = [
        weighted_zero_mean_r2(rows[TARGET], np.concatenate(predictions[name]), rows[WEIGHT])
        for name in results.index
    ]
    results = results.sort_values("Pooled R2", ascending=False, kind="stable")
    return results.index[0], results, pd.DataFrame(records)


def score_date_blocks(valid, predictions, n_blocks=4):
    """Score fixed forecasts on consecutive blocks of complete validation dates."""
    dates = np.sort(valid["date_id"].unique())
    if n_blocks < 1 or not len(dates) or valid["date_id"].isna().any():
        raise ValueError("Provide at least one block and known validation dates.")
    if not predictions.index.equals(valid.index):
        raise ValueError("Prediction rows must match the validation index in order.")

    records = []
    for block in np.array_split(dates, min(n_blocks, len(dates))):
        mask = valid["date_id"].isin(block)
        y, w = valid.loc[mask, TARGET], valid.loc[mask, WEIGHT]
        record = {"First date": block[0], "Last date": block[-1], "Rows": len(y),
                  "Symbols": valid.loc[mask, "symbol_id"].nunique()}
        # A block with only zero targets has no defined zero-mean R².
        has_energy = y.ne(0).any()
        for name in predictions:
            pred = predictions.loc[mask, name]
            record[name] = weighted_zero_mean_r2(y, pred, w) if has_energy else np.nan
        records.append(record)
    return pd.DataFrame(records)


def _check_dates(train, valid):
    if any(rows.empty or rows.date_id.isna().any() for rows in (train, valid)):
        raise ValueError("Both splits need rows with known dates.")
    if train.date_id.max() >= valid.date_id.min():
        raise ValueError("Training dates must precede all validation dates.")


def compare_models(train, valid, *, return_predictions=False, setting="Reference"):
    """Score each fit once per split, optionally keeping validation forecasts for analysis."""
    _check_dates(train, valid)
    models = {"Weighted Ridge": fit_ridge(train), "Weighted boosting": fit_boosting(train, setting)}
    scores = {}
    validation_forecasts = None
    for split, rows in [("Train", train), ("Validation", valid)]:
        x = rows[FEATURES]
        forecasts = pd.DataFrame({"Zero forecast": 0.0}, index=rows.index)
        for name, model in models.items():
            forecasts[name] = model.predict(x)
        scores[split] = {
            name: weighted_zero_mean_r2(rows[TARGET], forecasts[name], rows[WEIGHT])
            for name in forecasts
        }
        if split == "Validation":
            validation_forecasts = forecasts
    result = pd.DataFrame(scores)
    return (result, validation_forecasts) if return_predictions else result


def compare_feature_sets(train, valid, *, setting):
    """Fit three variants with the setting chosen on the original training dates."""
    _check_dates(train, valid)
    variants = {
        "Missing count": {"missing_count": True},
        "Magnitude": {"magnitude": True},
        "Both": {"missing_count": True, "magnitude": True},
    }
    scores = {}
    forecasts = pd.DataFrame(index=valid.index)
    for name, options in variants.items():
        x = boosting_inputs(train, **options)
        model = _boosting_model(setting).fit(x, train[TARGET], sample_weight=train[WEIGHT])
        train_score = weighted_zero_mean_r2(train[TARGET], model.predict(x), train[WEIGHT])
        forecasts[name] = model.predict(boosting_inputs(valid, **options))
        scores[name] = {
            "Inputs": x.shape[1],
            "Train": train_score,
            "Validation": weighted_zero_mean_r2(valid[TARGET], forecasts[name], valid[WEIGHT]),
        }
    return pd.DataFrame.from_dict(scores, orient="index"), forecasts
