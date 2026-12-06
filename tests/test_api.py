import pytest
from fastapi.testclient import TestClient

from app.main import app
from loan_default.config import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
client = TestClient(app)

RISKY = {
    "person_age": 25, "person_income": 35000, "person_home_ownership": "RENT",
    "person_emp_length": 2, "loan_intent": "MEDICAL", "loan_grade": "D",
    "loan_amnt": 12000, "loan_int_rate": 15.5, "loan_percent_income": 0.34,
    "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 3,
}
SAFE = {
    "person_age": 45, "person_income": 120000, "person_home_ownership": "MORTGAGE",
    "person_emp_length": 15, "loan_intent": "VENTURE", "loan_grade": "A",
    "loan_amnt": 5000, "loan_int_rate": 7.5, "loan_percent_income": 0.04,
    "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 18,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["model_type"] == "XGBClassifier"


def test_predict_returns_probability():
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high", "very high"}


def test_risky_applicant_scores_higher_than_safe():
    risky = client.post("/predict", json=RISKY).json()["default_probability"]
    safe = client.post("/predict", json=SAFE).json()["default_probability"]
    assert risky > safe
    assert safe < 0.10


def test_optional_fields_can_be_missing():
    app_ = {k: v for k, v in SAFE.items()
            if k not in ("person_emp_length", "loan_int_rate", "loan_percent_income")}
    r = client.post("/predict", json=app_)
    assert r.status_code == 200


def test_batch():
    r = client.post("/predict/batch", json={"applications": [RISKY, SAFE]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


@pytest.mark.parametrize("field,value", [
    ("person_age", 150), ("loan_grade", "Z"), ("person_income", -1), ("loan_intent", "CAR"),
])
def test_invalid_input_rejected(field, value):
    r = client.post("/predict", json={**RISKY, field: value})
    assert r.status_code == 422


def test_web_app_is_served():
    r = client.get("/")
    assert r.status_code == 200 and "Loan Risk Studio" in r.text
    for f in ("app.js", "params.js", "styles.css", "reference.json", "sample_applications.csv"):
        assert client.get(f"/static/{f}").status_code == 200


def test_model_metrics():
    r = client.get("/model-metrics")
    assert r.status_code == 200
    body = r.json()
    assert {"cv_comparison", "feature_importance", "test_at_threshold"} <= body.keys()
