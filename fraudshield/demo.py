"""Deterministic synthetic data, not a substitute for real transaction data."""
import numpy as np
import pandas as pd
from .schema import FEATURES

def make_demo(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    labels = rng.binomial(1, 0.08, n)
    values = rng.normal(0, 1, (n, 28))
    values[:, :4] += labels[:, None] * np.array([2.1, -1.8, 1.3, 0.8])
    amounts = rng.lognormal(4.2 + labels * 0.4, 1.0)
    frame = pd.DataFrame(np.column_stack([values, amounts]), columns=FEATURES)
    frame["Class"] = labels
    return frame

def demo_examples():
    # Separate generator/seed from synthetic training.
    data = make_demo(400, 809)
    return pd.concat([data[data.Class == 0].head(4), data[data.Class == 1].head(4)])[FEATURES].reset_index(drop=True)
