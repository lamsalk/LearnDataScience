"""Loading, cleaning and splitting the credit risk dataset."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from loan_default.config import DATA_PATH, RANDOM_STATE, RAW_FEATURES, TARGET, TEST_SIZE


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV exactly as downloaded."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See README.md -> 'Dataset' for download instructions."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows that are clearly invalid and return a log of what was done.

    Row-level cleaning happens only on the training data. Value-level fixes that
    must also apply at prediction time (e.g. impossible employment length) live in
    ``features.FeatureEngineer`` so the API gets the same treatment.
    """
    log = {"rows_raw": len(df)}

    df = df.drop_duplicates()
    log["duplicates_removed"] = log["rows_raw"] - len(df)

    n = len(df)
    # Ages above 100 (e.g. 123, 144) are data-entry errors
    df = df[df["person_age"] <= 100]
    log["invalid_age_removed"] = n - len(df)

    log["rows_clean"] = len(df)
    log["default_rate"] = round(float(df[TARGET].mean()), 4)
    return df.reset_index(drop=True), log


def split(df: pd.DataFrame):
    """Stratified train/test split so both sets keep the ~22% default rate."""
    X = df[RAW_FEATURES]
    y = df[TARGET].astype(int)
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
