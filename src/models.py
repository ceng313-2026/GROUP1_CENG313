import numpy as np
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
