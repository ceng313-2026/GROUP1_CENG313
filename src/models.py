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


def compare_models(train, valid):
    """Fit on earlier dates and score all three forecasts on the same prepared rows."""
    if any(rows.empty or rows.date_id.isna().any() for rows in (train, valid)):
        raise ValueError("Both splits need rows with known dates.")
    if train.date_id.max() >= valid.date_id.min():
        raise ValueError("Training dates must precede all validation dates.")

    models = {"Weighted Ridge": fit_ridge(train), "Weighted boosting": fit_boosting(train)}
    scores = {}
    for split, rows in [("Train", train), ("Validation", valid)]:
        x, y, weights = rows[FEATURES], rows[TARGET], rows[WEIGHT]
        scores[split] = {"Zero forecast": weighted_zero_mean_r2(y, np.zeros(len(rows)), weights)}
        for name, model in models.items():
            scores[split][name] = weighted_zero_mean_r2(y, model.predict(x), weights)
    return pd.DataFrame(scores)
