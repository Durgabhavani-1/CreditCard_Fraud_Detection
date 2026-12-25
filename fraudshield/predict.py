"""Inference and spreadsheet-safe output using the exact training schema."""
import joblib
import numpy as np
import pandas as pd
import sklearn
from .schema import FEATURES, MAX_BATCH, validate_features
from .training import scores

def load_bundle(path):
    # Never accept model uploads: joblib can execute code during deserialization.
    bundle = joblib.load(path)
    if bundle.get("schema_version") != 1 or bundle.get("features") != FEATURES:
        raise ValueError("Model schema mismatch. Retrain using this project.")
    if bundle["report"]["sklearn_version"] != sklearn.__version__:
        raise ValueError("scikit-learn version mismatch. Retrain using installed dependencies.")
    return bundle

def predict(bundle, frame, threshold=None):
    if len(frame) > MAX_BATCH:
        raise ValueError(f"Maximum {MAX_BATCH:,} rows per batch.")
    x = validate_features(frame)
    threshold = bundle["report"]["threshold"] if threshold is None else float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1].")
    p = scores(bundle["model"],x)
    # Export only numeric row position and model outputs; never echo sensitive fields.
    return pd.DataFrame({
        "row_number":np.arange(1,len(x)+1), "amount":x.Amount.to_numpy(),
        "fraud_score":p, "prediction":(p>=threshold).astype(int),
        "decision":np.where(p>=threshold,"Review required","Not flagged"),
        "threshold":threshold, "model":bundle["report"]["model"],
        "source":bundle["report"]["source"],
    })
