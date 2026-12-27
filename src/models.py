import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET, WEIGHT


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


def fit_boosting(frame):
    """Fit a small nonlinear model on the same predictors as Assignment 1."""
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=60,
        max_leaf_nodes=7,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,  # Avoid a random internal split of the trading dates.
        random_state=42,
    )
    return model.fit(frame[FEATURES], frame[TARGET], sample_weight=frame[WEIGHT])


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


def compare_models(train, valid, *, return_predictions=False):
    """Score each fit once per split, optionally keeping validation forecasts for analysis."""
    if any(rows.empty or rows.date_id.isna().any() for rows in (train, valid)):
        raise ValueError("Both splits need rows with known dates.")
    if train.date_id.max() >= valid.date_id.min():
        raise ValueError("Training dates must precede all validation dates.")

    models = {"Weighted Ridge": fit_ridge(train), "Weighted boosting": fit_boosting(train)}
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
