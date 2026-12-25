"""Shared training/inference schema; identifiers never enter the estimator."""
import csv
import numpy as np
import pandas as pd

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
MAX_BATCH = 10_000

def read_csv(source, max_rows=None):
    # Detect duplicate headers before pandas can silently rename them.
    if hasattr(source, "read"):
        source.seek(0)
        header = source.readline().decode("utf-8-sig")
        source.seek(0)
    else:
        with open(source, encoding="utf-8-sig", newline="") as handle:
            header = handle.readline()
    columns = next(csv.reader([header]), [])
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate CSV column names are not allowed.")
    return pd.read_csv(source, nrows=None if max_rows is None else max_rows + 1)

def validate_features(frame):
    if frame.empty:
        raise ValueError("No transactions found.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate feature names.")
    missing = [c for c in FEATURES if c not in frame]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(x.to_numpy(dtype=float))
    if invalid.any():
        row, col = np.argwhere(invalid)[0]
        raise ValueError(f"Row {row+1}: {FEATURES[col]} must be a finite numeric value.")
    if (x.Amount < 0).any():
        raise ValueError("Amount must be non-negative.")
    return x.astype(float)

def prepare_training(frame):
    if TARGET not in frame:
        raise ValueError("Training CSV needs Class (0 = legitimate, 1 = fraud).")
    # Unlabelled rows cannot participate in supervised training.
    clean = frame.dropna(subset=[TARGET]).copy()
    x = validate_features(clean)
    y = pd.to_numeric(clean[TARGET], errors="coerce")
    if not y.isin([0, 1]).all():
        raise ValueError("Class must contain only binary labels 0 and 1.")
    data = x.assign(Class=y.astype(int))
    # Identical feature vectors must not straddle partitions.
    if data.duplicated(FEATURES, keep=False).any():
        conflicts = data.groupby(FEATURES, sort=False)["Class"].nunique()
        if (conflicts > 1).any():
            raise ValueError("Identical feature vectors have conflicting Class labels.")
    data = data.drop_duplicates(FEATURES).reset_index(drop=True)
    counts = data.Class.value_counts()
    if len(counts) != 2 or counts.min() < 10:
        raise ValueError("Need at least 10 distinct labelled rows of each class.")
    return data[FEATURES], data.Class, {
        "input_rows": len(frame), "missing_label_rows": len(frame)-len(clean),
        "duplicate_rows_removed": len(clean)-len(data),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
    }
