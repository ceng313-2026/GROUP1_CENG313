from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["date_id", "time_id", "symbol_id"]
TARGET = "responder_6"
WEIGHT = "weight"
FEATURES = [f"feature_{number:02d}" for number in range(79)]
COLUMNS = KEY + [WEIGHT, TARGET] + FEATURES


def resolve_training_files(path):
    root = Path(path)
    if root.is_file() and root.suffix.lower() in {".parquet", ".csv"}:
        return [root]
    if root.is_dir():
        if root.name == "train.parquet" or root.name.startswith("partition_id="):
            files = sorted(root.rglob("*.parquet"))
            if files:
                return files
        for name in ("train.parquet", "train.csv"):
            candidate = root / name
            if candidate.exists():
                return resolve_training_files(candidate)
    raise FileNotFoundError(f"Provide the official train.parquet directory, a training partition, or a training CSV: {root}")


def read_batches(path):
    if path.suffix.lower() == ".csv":
        yield from pd.read_csv(path, usecols=COLUMNS, chunksize=32768)
    else:
        import pyarrow.parquet as parquet

        file = parquet.ParquetFile(path)
        available = set(file.schema_arrow.names)
        missing = sorted(set(COLUMNS) - available)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")
        for batch in file.iter_batches(batch_size=32768, columns=COLUMNS):
            yield batch.to_pandas()


def load_sample(path, fraction=0.005, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError("Sample fraction must be in (0, 1].")
    files = resolve_training_files(path)
    generator = np.random.default_rng(seed)
    parts = []
    rows_seen = 0
    for file in files:
        for batch in read_batches(file):
            rows_seen += len(batch)
            mask = generator.random(len(batch)) < fraction
            if mask.any():
                parts.append(batch.loc[mask, COLUMNS].copy())
    if not parts:
        raise ValueError("No rows were sampled. Increase the sample fraction.")
    sample = pd.concat(parts, ignore_index=True)
    return sample, {"training_files": len(files), "source_rows_scanned": rows_seen, "sample_rows": len(sample), "selected_columns": len(COLUMNS)}


def load_comparison_sample(path, seed=42, expected_rows=200_000):
    """Keep the A1 sampling rule, reducing the rate for large Parquet inputs."""
    files = resolve_training_files(path)
    fraction = 0.10
    if files[0].suffix.lower() == ".parquet":
        import pyarrow.parquet as parquet

        rows = sum(parquet.read_metadata(file).num_rows for file in files)
        if rows:
            fraction = min(fraction, expected_rows / rows)
    sample, coverage = load_sample(path, fraction=fraction, seed=seed)
    coverage["fraction"] = fraction
    return sample, coverage


def prepare_rows(frame):
    missing_keys = frame[KEY].isna().any(axis=1)
    invalid = ~np.isfinite(frame[[TARGET, WEIGHT]]).all(axis=1) | (frame[WEIGHT] <= 0) | missing_keys
    rows = frame.loc[~invalid].drop_duplicates().copy()
    if rows.duplicated(KEY).any():
        raise ValueError("Conflicting rows share a date/time/symbol key. Inspect the source before training.")
    rows[FEATURES] = rows[FEATURES].replace([np.inf, -np.inf], np.nan)
    return rows.sort_values(KEY, kind="stable").reset_index(drop=True)


def boosting_inputs(rows, *, missing_count=False, magnitude=False):
    """Build predictors from the current row after non-finite values become NaN."""
    x = rows[FEATURES].copy()
    if missing_count:
        # Count only the original predictors, before adding the magnitude column.
        x["missing_count"] = x.isna().sum(axis=1).astype("int8")
    if magnitude:
        x["abs_feature_06"] = x["feature_06"].abs()
    return x


def split_by_date(frame, validation_fraction=0.2):
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be in (0, 1).")
    dates = np.sort(frame["date_id"].unique())
    if len(dates) < 2:
        raise ValueError("At least two distinct dates are required.")
    count = min(len(dates) - 1, max(1, int(np.ceil(len(dates) * validation_fraction))))
    cutoff = dates[-count]
    return frame.loc[frame.date_id < cutoff].copy(), frame.loc[frame.date_id >= cutoff].copy()
