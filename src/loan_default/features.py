"""Feature engineering and preprocessing pipeline.

Everything here is part of the saved scikit-learn Pipeline, so the exact same
transformations run during training, evaluation and in the FastAPI service.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from loan_default.config import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    GRADE_ORDER,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Fixes impossible values, imputes interest rate by loan grade and adds features.

    * Employment length longer than (age - 14) years is impossible -> treated as missing.
    * Missing interest rate is filled with the median rate of the same loan grade,
      learned from the training data only (avoids test-set leakage). Interest rate is
      set almost entirely by grade, so this is far more accurate than a global median.
    * Missing-value indicators are kept as features, because "missingness" itself can
      carry information.
    * Log transforms reduce the heavy right skew of income and loan amount
      (important for Logistic Regression and KNN; harmless for trees).
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.grade_rate_median_ = X.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        self.global_rate_median_ = float(X["loan_int_rate"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()

        max_emp = (X["person_age"] - 14).clip(lower=0)
        X.loc[X["person_emp_length"] > max_emp, "person_emp_length"] = np.nan
        X["emp_length_missing"] = X["person_emp_length"].isna().astype(int)

        X["int_rate_missing"] = X["loan_int_rate"].isna().astype(int)
        fill = X["loan_grade"].map(self.grade_rate_median_).fillna(self.global_rate_median_)
        X["loan_int_rate"] = X["loan_int_rate"].fillna(fill)

        X["log_income"] = np.log1p(X["person_income"])
        X["log_loan_amnt"] = np.log1p(X["loan_amnt"])
        X["income_per_year_of_credit"] = X["person_income"] / (X["cb_person_cred_hist_length"] + 1)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features) + ENGINEERED_FEATURES)


def build_preprocessor() -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ordinal = OrdinalEncoder(
        categories=[GRADE_ORDER], handle_unknown="use_encoded_value", unknown_value=-1
    )

    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES + ENGINEERED_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
            ("ord", ordinal, ORDINAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])


def build_pipeline(model) -> Pipeline:
    """Full pipeline: raw application data in -> default probability out."""
    return Pipeline([("prep", build_preprocessor()), ("model", model)])
