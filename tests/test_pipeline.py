import numpy as np
import pandas as pd

from loan_default.config import RAW_FEATURES
from loan_default.data import clean, load_raw, split
from loan_default.features import FeatureEngineer, build_preprocessor


def _sample():
    return pd.DataFrame({
        "person_age": [25, 30, 40],
        "person_income": [30000, 60000, 90000],
        "person_home_ownership": ["RENT", "OWN", "MORTGAGE"],
        "person_emp_length": [123.0, 5.0, np.nan],
        "loan_intent": ["MEDICAL", "VENTURE", "EDUCATION"],
        "loan_grade": ["D", "A", "A"],
        "loan_amnt": [10000, 5000, 8000],
        "loan_int_rate": [15.0, np.nan, 7.0],
        "loan_percent_income": [0.33, 0.08, 0.09],
        "cb_person_default_on_file": ["Y", "N", "N"],
        "cb_person_cred_hist_length": [3, 6, 12],
    })


def test_clean_removes_duplicates_and_bad_ages():
    df, log = clean(load_raw())
    assert df.duplicated().sum() == 0
    assert df["person_age"].max() <= 100
    assert log["rows_clean"] == len(df)


def test_split_is_stratified():
    df, _ = clean(load_raw())
    X_train, X_test, y_train, y_test = split(df)
    assert list(X_train.columns) == RAW_FEATURES
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_feature_engineer_fixes_values():
    out = FeatureEngineer().fit(_sample()).transform(_sample())
    assert np.isnan(out.loc[0, "person_emp_length"])      # 123 years at age 25 -> missing
    assert out.loc[0, "emp_length_missing"] == 1
    assert out.loc[1, "loan_int_rate"] == 7.0              # filled with grade-A median
    assert out.loc[1, "int_rate_missing"] == 1


def test_preprocessor_output_has_no_nans():
    Xt = build_preprocessor().fit_transform(_sample())
    assert not np.isnan(Xt).any()
