"""Load the trained model and score new loan applications."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from loan_default.config import MODEL_PATH, XGB_MODEL_PATH


def save_model(pipeline: Pipeline, threshold: float, features: list[str],
               path=MODEL_PATH, xgb_path=XGB_MODEL_PATH) -> None:
    """Save the model in two parts.

    * The XGBoost model is saved with XGBoost's own ``save_model`` (JSON). This format is
      portable across operating systems, Python versions and XGBoost versions, unlike a
      pickled booster, which can fail to load elsewhere ("input stream corrupted").
    * The fitted preprocessing steps and the threshold are plain scikit-learn / Python
      objects and are saved with joblib.
    """
    pipeline.named_steps["model"].save_model(str(xgb_path))
    joblib.dump({"prep": pipeline.named_steps["prep"], "threshold": threshold, "features": features}, path)


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH), xgb_path: str = str(XGB_MODEL_PATH)) -> dict:
    """Returns {"pipeline", "threshold", "features"}; cached after the first call."""
    bundle = joblib.load(path)
    model = XGBClassifier()
    model.load_model(xgb_path)
    pipeline = Pipeline([("prep", bundle["prep"]), ("model", model)])
    return {"pipeline": pipeline, "threshold": bundle["threshold"], "features": bundle["features"]}


def risk_band(probability: float) -> str:
    if probability < 0.10:
        return "low"
    if probability < 0.30:
        return "medium"
    if probability < 0.60:
        return "high"
    return "very high"


def predict(records: list[dict], threshold: float | None = None) -> list[dict]:
    bundle = load_model()
    t = bundle["threshold"] if threshold is None else threshold
    X = pd.DataFrame(records)[bundle["features"]]
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    return [
        {
            "default_probability": round(float(p), 4),
            "predicted_default": bool(p >= t),
            "decision": "reject / manual review" if p >= t else "approve",
            "risk_band": risk_band(float(p)),
            "threshold_used": round(float(t), 4),
        }
        for p in proba
    ]


if __name__ == "__main__":
    example = {
        "person_age": 25, "person_income": 35000, "person_home_ownership": "RENT",
        "person_emp_length": 2, "loan_intent": "MEDICAL", "loan_grade": "D",
        "loan_amnt": 12000, "loan_int_rate": 15.5, "loan_percent_income": 0.34,
        "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 3,
    }
    print(predict([example])[0])
