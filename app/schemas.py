"""Pydantic request/response models — they validate input and drive the Swagger docs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    person_income: float = Field(..., gt=0, description="Annual income")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float | None = Field(None, ge=0, le=60, description="Years employed (optional)")
    loan_intent: Literal["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount")
    loan_int_rate: float | None = Field(None, gt=0, le=40, description="Interest rate in % (optional)")
    loan_percent_income: float | None = Field(
        None, ge=0, le=5, description="loan_amnt / person_income; computed automatically if omitted"
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(..., description="Previous default on credit bureau file")
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, description="Credit history length in years")

    @model_validator(mode="after")
    def fill_ratio(self):
        if self.loan_percent_income is None:
            self.loan_percent_income = round(self.loan_amnt / self.person_income, 2)
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "person_age": 25, "person_income": 35000, "person_home_ownership": "RENT",
                "person_emp_length": 2, "loan_intent": "MEDICAL", "loan_grade": "D",
                "loan_amnt": 12000, "loan_int_rate": 15.5, "loan_percent_income": 0.34,
                "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 3,
            }
        }
    )


class Prediction(BaseModel):
    default_probability: float = Field(..., description="Estimated probability of default (0-1)")
    predicted_default: bool
    decision: str
    risk_band: Literal["low", "medium", "high", "very high"]
    threshold_used: float


class BatchRequest(BaseModel):
    applications: list[LoanApplication] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_type: str
    threshold: float
    trained_at: str | None = None
    test_roc_auc: float | None = None
    test_recall_at_threshold: float | None = None
    features: list[str]
