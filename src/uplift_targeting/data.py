"""Loading, validation and feature encoding for the Hillstrom experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ARMS, CATEGORICAL, CONTROL, NUMERIC, RAW_CSV, SEED

EXPECTED_COLUMNS = {
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
}


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Hillstrom file is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known typo, enforce types and run basic integrity checks."""
    out = df.copy()
    out["zip_code"] = out["zip_code"].replace({"Surburban": "Suburban"})
    for col in ("visit", "conversion", "mens", "womens", "newbie"):
        out[col] = out[col].astype("int8")
    out["spend"] = out["spend"].astype(float)

    assert out["segment"].isin((CONTROL, *ARMS)).all(), "unexpected treatment label"
    assert (out["spend"] >= 0).all(), "negative spend"
    # Spend should only be positive for converters.
    assert ((out["spend"] > 0) <= (out["conversion"] == 1)).all(), "spend without conversion"
    # A conversion implies a visit in this dataset.
    assert ((out["conversion"] == 1) <= (out["visit"] == 1)).all(), "conversion without visit"
    return out


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals; returns a float matrix of pre-treatment covariates."""
    X = df[NUMERIC].astype(float).copy()
    X["log_history"] = np.log1p(df["history"])
    dummies = pd.get_dummies(df[CATEGORICAL], drop_first=False, dtype=float)
    return pd.concat([X, dummies], axis=1)


def split(df: pd.DataFrame, test_size: float = 0.3, seed: int = SEED):
    """Stratified split on treatment arm so each arm keeps its share in both halves."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df["segment"])


def load() -> pd.DataFrame:
    return clean(load_raw())
