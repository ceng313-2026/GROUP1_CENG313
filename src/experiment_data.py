"""Read the four chronological partitions without loading entire data frames."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .data import FEATURES, KEY, TARGET, WEIGHT


PARTITIONS = (1, 2, 3, 4)
BATCH_ROWS = 32_768


def _column(batch, name):
    return batch.column(batch.schema.get_field_index(name)).to_numpy(zero_copy_only=False)


def _batches(paths, columns, batch_size):
    for path in paths:
        with pq.ParquetFile(path) as source:
            missing = set(columns).difference(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
            yield from source.iter_batches(batch_size=batch_size, columns=columns)


def find_partitions(directory):
    """Accept the Kaggle directory tree or individual, possibly renamed downloads."""
    root = Path(directory)
    if (root / "train.parquet").is_dir():
        root = root / "train.parquet"
    if not root.is_dir():
        raise FileNotFoundError(f"Training directory not found: {root}")
    files = {}
    if any(root.glob("partition_id=*")):
        for number in PARTITIONS:
            paths = sorted((root / f"partition_id={number}").glob("*.parquet"))
            if paths:
                files[number] = paths
    else:
        # Browser download suffixes do not identify the partition. Each original
        # Jane Street file covers 170 dates starting at 170 * partition_id.
        for path in sorted(root.glob("*.parquet")):
            with pq.ParquetFile(path) as source:
                if "date_id" not in source.schema_arrow.names or not source.metadata.num_rows:
                    continue
                first = next(source.iter_batches(columns=["date_id"], batch_size=1))
                number = int(_column(first, "date_id")[0]) // 170
            if number in PARTITIONS:
                if number in files:
                    raise ValueError(f"Ambiguous files for partition {number}. Use partition_id folders.")
                files[number] = [path]
    missing = sorted(set(PARTITIONS) - files.keys())
    if missing:
        raise FileNotFoundError(f"Missing training partitions {missing} in {root}")
    return files


def inspect_partitions(files, batch_size=BATCH_ROWS):
    """Check keys and coverage only. No test outcomes enter model selection."""
    meta = {}
    for number in PARTITIONS:
        first = number * 170
        counts = np.zeros(170, dtype=np.int64)
        previous = None
        for batch in _batches(files[number], KEY, batch_size):
            day, time, symbol = [_column(batch, key) for key in KEY]
            if any(not np.issubdtype(key.dtype, np.integer) for key in (day, time, symbol)):
                raise ValueError("Date, time and symbol keys must be complete integers.")
            if day.min() < first or day.max() >= first + len(counts):
                raise ValueError(f"Unexpected date range in partition {number}.")
            # Strict lexicographic ordering also catches duplicates across batches.
            present = (day[0], time[0], symbol[0])
            same_day = day[1:] == day[:-1]
            later = (time[1:] > time[:-1]) | (
                (time[1:] == time[:-1]) & (symbol[1:] > symbol[:-1])
            )
            if ((previous is not None and present <= previous)
                    or not ((day[1:] > day[:-1]) | (same_day & later)).all()):
                raise ValueError(f"Duplicate or unordered keys in partition {number}.")
            previous = (day[-1], time[-1], symbol[-1])
            counts += np.bincount(day.astype(np.int64) - first, minlength=len(counts))
        if not counts.all():
            raise ValueError(f"Missing dates in partition {number}. Expected {first}–{first + 169}.")
        meta[str(number)] = {"first": first, "last": first + 169, "rows": int(counts.sum())}
    return meta


def extend_features(x):
    """Append the gap count and absolute feature_06 to the original predictors."""
    result = np.empty((len(x), len(FEATURES) + 2), dtype=np.float64, order="F")
    result[:, :-2] = x
    result[:, -2] = np.isnan(x).sum(axis=1)
    result[:, -1] = np.abs(x[:, FEATURES.index("feature_06")])
    return result


def read_batches(paths, *, features=True, batch_size=BATCH_ROWS):
    columns = ["date_id", TARGET, WEIGHT] + (FEATURES if features else [])
    for batch in _batches(paths, columns, batch_size):
        y = _column(batch, TARGET).astype(np.float64)
        w = _column(batch, WEIGHT).astype(np.float64)
        if not (np.isfinite(y).all() and np.isfinite(w).all() and (w > 0).all()):
            raise ValueError("Expected finite targets and finite positive weights.")
        x = None
        if features:
            x = np.empty((batch.num_rows, len(FEATURES)), dtype=np.float32, order="F")
            for j, name in enumerate(FEATURES):
                x[:, j] = _column(batch, name)
            x[np.isinf(x)] = np.nan
        yield _column(batch, "date_id").astype(np.int64), x, y, w


def training_medians(paths, n_rows, batch_size=BATCH_ROWS):
    """Compute exact training medians eight columns at a time. Empty columns stay zero."""
    medians = np.zeros(len(FEATURES))
    for start in range(0, len(FEATURES), 8):
        names = FEATURES[start:start + 8]
        values = np.empty((len(names), n_rows), dtype=np.float32)
        offset = 0
        for batch in _batches(paths, names, batch_size):
            for j, name in enumerate(names):
                values[j, offset:offset + batch.num_rows] = _column(batch, name)
            offset += batch.num_rows
        if offset != n_rows:
            raise ValueError("Training row count changed between passes.")
        for j in range(len(names)):
            finite = values[j, np.isfinite(values[j])]
            if len(finite):
                medians[start + j] = np.median(finite, overwrite_input=True)
        del values
    return medians
