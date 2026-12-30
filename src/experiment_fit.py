"""Fit the four-partition study with one byte per binned training value."""

import logging
from copy import copy

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .data import FEATURES
from .experiment_data import extend_features
from .models import _boosting_model


LOGGER = logging.getLogger(__name__)
N_RAW = len(FEATURES)


class _BinnedRegressor(HistGradientBoostingRegressor):
    """Use precomputed training bins and ordinary numeric predictors at inference."""

    def _preprocess_X(self, X, *, reset):
        if not reset:
            return super()._preprocess_X(X, reset=False)
        if X.dtype != np.uint8 or not X.flags.f_contiguous or self.early_stopping:
            raise ValueError("Expected column-major training bins with early stopping off.")
        # Initialize sklearn's feature metadata without converting all bins to float64.
        super()._preprocess_X(X[:2], reset=True)
        return X, None

    def _bin_data(self, X, sample_weight, is_training_data):
        if not is_training_data:
            raise ValueError("Validation must be scored separately.")
        self._bin_mapper = self.training_mapper
        return X


def _training_pass(batch_factory, n_rows, *, features=True):
    """Check that each scan visits exactly the expected number of training rows."""
    start = 0
    for _, x, y, w in batch_factory(features=features):
        end = start + len(y)
        if end > n_rows:
            raise ValueError("More training rows than expected.")
        yield slice(start, end), x, y, w
        start = end
    if start != n_rows:
        raise ValueError(f"Expected {n_rows} training rows, read {start}.")


def _ridge_and_mapper(batch_factory, medians, weights, seed):
    """Accumulate weighted normal equations and collect only the binning sample."""
    from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper

    n = len(weights)
    limit = _BinMapper().subsample
    # Match sklearn's weighted draw with replacement. Weights are applied once.
    if n > limit:
        indices = np.random.RandomState(seed).choice(n, limit, p=weights / weights.sum(), replace=True)
    else:
        indices = np.arange(n)
    order = np.argsort(indices)
    indices = indices[order]
    sample = np.empty((len(indices), N_RAW + 2))
    gram = np.zeros((N_RAW + 1, N_RAW + 1))
    rhs = np.zeros(N_RAW + 1)
    sums, squares = np.zeros(N_RAW), np.zeros(N_RAW)
    for span, x, y, w in _training_pass(batch_factory, n):
        lo, hi = np.searchsorted(indices, [span.start, span.stop])
        if hi > lo:
            sample[order[lo:hi]] = extend_features(x[indices[lo:hi] - span.start])
        design = np.ones((len(x), N_RAW + 1))
        raw = design[:, :-1]
        raw[:] = x
        np.copyto(raw, medians, where=np.isnan(x))
        sums += raw.sum(axis=0)
        squares += np.einsum("ij,ij->j", raw, raw)
        gram += design.T @ (w[:, None] * design)
        rhs += design.T @ (w * y)

    # StandardScaler uses unweighted population variances. In original units the
    # alpha=1 penalty scales by variance, and the intercept stays unpenalized.
    variance = squares / n - (sums / n) ** 2
    gram[np.diag_indices(N_RAW)] += np.where(variance > 0, variance, 1.0)
    beta = np.linalg.solve(gram, rhs)
    if not np.isfinite(beta).all():
        raise ArithmeticError("Ridge returned non-finite coefficients.")
    mapper = _BinMapper(subsample=None, random_state=seed, max_n_threads=4)
    mapper.fit(sample, sample_weight=weights if n <= limit else None)
    return beta, mapper


def _feature_mapper(mapper, columns):
    """Keep the thresholds aligned with the input columns of each tree model."""
    subset = copy(mapper)
    subset.bin_thresholds_ = [mapper.bin_thresholds_[j] for j in columns]
    subset.is_categorical_ = mapper.is_categorical_[columns]
    subset.n_bins_non_missing_ = mapper.n_bins_non_missing_[columns]
    return subset


def fit_models(batch_factory, n_rows, medians):
    """Return (medians, original-scale Ridge coefficients) and four fitted models."""
    # This adapter overrides private sklearn methods to avoid a full float64 matrix.
    if sklearn.__version__ != "1.10.0":
        raise RuntimeError("The compact training adapter requires scikit-learn==1.10.0.")
    medians = np.asarray(medians, dtype=np.float64)
    if n_rows < 1 or medians.shape != (N_RAW,) or not np.isfinite(medians).all():
        raise ValueError("Expected training rows and a finite median for each feature.")
    params = _boosting_model("More rounds").get_params()
    seed = np.random.RandomState(params["random_state"]).randint(np.iinfo(np.uint32).max, dtype="u8")
    targets, weights = np.empty(n_rows), np.empty(n_rows)
    for span, _, y, w in _training_pass(batch_factory, n_rows, features=False):
        targets[span], weights[span] = y, w

    with threadpool_limits(limits=2, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        LOGGER.info("Fitting Ridge and learning bin thresholds on %d training rows", n_rows)
        beta, mapper = _ridge_and_mapper(batch_factory, medians, weights, seed)
        LOGGER.info("Binning all training rows in batches")
        bins = np.empty((n_rows, N_RAW + 2), dtype=np.uint8, order="F")
        for span, x, _, _ in _training_pass(batch_factory, n_rows):
            bins[span] = mapper.transform(extend_features(x))

        trees = {}
        count, magnitude = N_RAW, N_RAW + 1
        variants = {"Raw": [], "Both": [count, magnitude], "Count": [count], "Magnitude": [magnitude]}
        for name, extra in variants.items():
            columns = list(range(N_RAW)) + extra
            LOGGER.info("Fitting %s with %d inputs", name, len(columns))
            model = _BinnedRegressor(**params)
            model.training_mapper = _feature_mapper(mapper, columns)
            # The training buffer is local. Reuse its last input slot for the
            # final fit only, after both models that need the count have finished.
            if name == "Magnitude":
                bins[:, count] = bins[:, magnitude]
            model.fit(bins[:, :len(columns)], targets, sample_weight=weights)
            del model.training_mapper
            trees[name] = model
    return (medians, beta), trees
