---
title: "Loan Default Prediction"
subtitle: "An end-to-end machine-learning system for credit risk assessment, from exploratory analysis to a deployed FastAPI service and web application"
author: ["[Your Name] — [Your ID]"]
date: "December 2026"
subject: "AI/ML Capstone Project"
keywords: [machine learning, credit risk, XGBoost, FastAPI]
lang: "en"
titlepage: true
titlepage-color: "1e3a8a"
titlepage-text-color: "ffffff"
titlepage-rule-color: "ffffff"
titlepage-rule-height: 2
toc: true
toc-own-page: true
toc-depth: 2
numbersections: true
colorlinks: true
linkcolor: "brand"
urlcolor: "brand"
toccolor: "black"
header-includes:
  - \definecolor{brand}{HTML}{1E3A8A}
  - \usepackage{needspace}
header-left: "Loan Default Prediction"
header-right: "AI/ML Capstone Project"
footer-left: "Data Science-AI/ML Path"
table-use-row-colors: true
float-placement-figure: "H"
caption-justification: centering
mainfont: "Inter"
monofont: "DejaVu Sans Mono"
fontsize: 10pt
geometry: margin=2.3cm
...

\Needspace{14\baselineskip}

# Summary {-}

Using 32,411 cleaned historical loans, six algorithms were compared with 5-fold cross-validation.
**XGBoost** performed best (cross-validated ROC-AUC 0.950) and achieved
**ROC-AUC 0.949** on a held-out test set. A decision threshold chosen to minimise business cost
lets the model catch **85.3\% of defaulters**. The model is served through a validated REST API
and an interactive web application (Loan Risk Studio), packaged in Docker.

| Item | Value |
|---|---------|
| Student | [Your Name] ([Your ID]) |
| Program | Data Science-AI/ML Path (3-month program) |
| GitHub repository | https://github.com/[your-username]/loan-default-prediction |

\Needspace{14\baselineskip}

# Project Introduction

\Needspace{14\baselineskip}

## Problem statement

When a bank approves a loan, it takes the risk that the borrower will not pay it back. A loan that *defaults*
can cost the bank most of the amount lent, while rejecting a reliable borrower loses only the interest the bank
would have earned. Loan officers traditionally decide using rules and experience, which is slow, inconsistent
and hard to scale. The question this project answers is: **given the information available when someone applies
for a loan, how likely is it that they will default?** This is a binary classification problem: each loan is
either repaid (0) or defaulted (1).

\Needspace{14\baselineskip}

## Objectives

- Explore and clean a real-world credit risk dataset, and understand which factors relate to default.
- Build a reproducible preprocessing and feature-engineering pipeline that is identical in training and production.
- Compare several machine-learning algorithms fairly, and justify the choice of the final model.
- Evaluate the model with metrics suited to an imbalanced problem, and choose a decision threshold based on
  business cost rather than the default 0.5.
- Deploy the model as a REST API with input validation (FastAPI + Pydantic) and package it with Docker.
- Build a web application so non-technical users (loan officers) can score applications, upload batches and
  understand both the inputs and the model's performance.

\Needspace{14\baselineskip}

## Motivation

Credit risk is one of the most established and high-impact uses of machine learning in banking, and the course
used banking datasets throughout. A good default model helps a bank reduce losses, make faster and more
consistent decisions, and price loans according to risk. The project exercises nearly every part of the course:
Python and pandas, EDA and visualisation, preprocessing, classification models, ensembles, hyper-parameter
tuning, evaluation metrics, FastAPI, Pydantic, Docker and Git.

\Needspace{14\baselineskip}

# Dataset Description

\Needspace{14\baselineskip}

## Source

The **Credit Risk Dataset** published on Kaggle by Lao Tse
(<https://www.kaggle.com/datasets/laotse/credit-risk-dataset>). It contains 32,581 loans with 11 input
features and one target column. The CSV (1.8 MB) is included in the repository under `data/raw/`, with download
instructions in the README.

\Needspace{14\baselineskip}

## Features and target

| Feature | Type | Description |
|------|----|----------|
| person_age | Numeric | Applicant age (years) |
| person_income | Numeric | Annual income |
| person_home_ownership | Categorical | RENT, OWN, MORTGAGE, OTHER |
| person_emp_length | Numeric | Employment length (years); 895 missing |
| loan_intent | Categorical | Education, medical, venture, personal, debt consolidation, home improvement |
| loan_grade | Ordinal | Lender-assigned risk grade, A (best) to G (worst) |
| loan_amnt | Numeric | Loan amount |
| loan_int_rate | Numeric | Interest rate (%); 3,116 missing (9.6%) |
| loan_percent_income | Numeric | Loan amount divided by income |
| cb_person_default_on_file | Binary | Has the applicant defaulted before? (Y/N) |
| cb_person_cred_hist_length | Numeric | Length of credit history (years) |
| **loan_status** | **Target** | **1 = defaulted, 0 = repaid** |

![Target distribution: only about 22% of loans default (class imbalance).](figures/eda_target_distribution.png){ width=55% }


\Needspace{14\baselineskip}

## Data quality issues found during EDA

- **Duplicates:** 165 identical rows.
- **Impossible ages:** 5 applicants aged over 100 (values such as 123 and 144).
- **Impossible employment lengths:** values up to 123 years, longer than the applicant has been alive.
- **Missing values:** 9.6% of interest rates and 2.7% of employment lengths.
- **Skewed variables:** income ranges from 4,000 to 6,000,000, a heavy right tail.

![Box plots showing outliers in age, income (log scale) and employment length.](figures/eda_outliers.png){ width=100% }


\Needspace{14\baselineskip}

## Preprocessing

| Problem | Treatment | Reason |
|------|------|--------|
| Duplicate rows | Removed | Would over-weight some loans and can leak between train and test |
| Age > 100 | Rows removed (training data) | Clearly data-entry errors; only 5 rows |
| Employment length > age − 14 | Set to missing inside the pipeline | The same rule must apply to API requests |
| Missing interest rate | Median rate of the same loan grade | Rates are set by grade; learned from training data only |
| Other missing values | Median imputation + missing-indicator flag | Missingness itself may carry information |
| Skewed income / amount | Added log-transformed versions | Helps Logistic Regression and KNN |
| Different numeric scales | StandardScaler | Needed by distance-based and regularised linear models |
| loan_grade (A–G) | Ordinal encoding 0–6 | Keeps the natural order of risk |
| Nominal categories | One-hot encoding | No natural order; unseen categories ignored safely |

After cleaning, **32,411** loans remained (default rate 21.9\%). They were split with
stratification into a training set of 25,928 and a test set of 6,483 (80/20), so both keep
the same default rate. Two engineered features were also added: income per year of credit history, and the
missing-value indicators described above.

\Needspace{14\baselineskip}

# Approach

The project follows the standard machine-learning workflow. Every transformation is part of one scikit-learn
`Pipeline`, so exactly the same steps run during cross-validation, final training and in the API. This prevents
data leakage and training/serving mismatch.

![The complete project workflow.](figures/ml_workflow.png){ width=100% }


| Step | Stage | What was done |
|-|-----|-------------|
| 1 | Exploratory data analysis | Notebook `01_eda.ipynb`: structure, missing values, outliers, class balance, default rates, distributions, correlations |
| 2 | Cleaning and splitting | Remove duplicates and invalid ages; stratified 80/20 split with seed 42; test set locked away |
| 3 | Feature engineering pipeline | Custom `FeatureEngineer` transformer, then a `ColumnTransformer` for scaling and encoding |
| 4 | Model comparison | Six algorithms with stratified 5-fold CV on the training set only |
| 5 | Hyper-parameter tuning | 40-iteration `RandomizedSearchCV` over 8 XGBoost hyper-parameters |
| 6 | Threshold selection | Out-of-fold probabilities used to find the threshold that minimises expected cost |
| 7 | Final evaluation | Final pipeline evaluated once on the test set; permutation importance |
| 8 | Saving the model | XGBoost in its portable JSON format; preprocessing and threshold with joblib |
| 9 | Deployment | FastAPI + Pydantic, web app (Loan Risk Studio), 16 automated tests, Dockerfile |

\Needspace{14\baselineskip}

## Key findings from EDA

![Default rate by loan grade, home ownership and loan purpose (dashed line = overall rate).](figures/eda_default_rate_by_category.png){ width=100% }


- **Loan grade** is the strongest single signal: the default rate rises from about 10% for grade A to 98% for
  grade G, with a sharp jump between C (21%) and D (59%).
- **Renters** default at 32%, compared with 13% for mortgage holders and 8% for owners.
- **Debt-consolidation, medical and home-improvement** loans are riskier (26–29%) than venture or education loans (15–17%).
- Applicants with a **previous default** default about twice as often (38% vs 18%).
- Defaulters borrow a much larger **share of their income** (correlation 0.38 with default) and pay higher
  interest rates (0.34). Above 30% of income, the default rate jumps from 22% to 69%.

![Distributions of key numeric features for repaid (0) and defaulted (1) loans.](figures/eda_numeric_distributions.png){ width=100% }


\Needspace{14\baselineskip}

## System architecture

The system has two parts. An **offline training pipeline** runs once and writes the model artifacts. An
**online service**, a FastAPI application running inside one Docker container, loads those artifacts at start-up
and serves both the web application and the REST API.

![Overall system architecture.](figures/architecture.png){ width=90% }


| Component | Files | Responsibility |
|----|------|-------|
| Offline training | data.py, features.py, train.py, evaluate.py | Clean, compare, tune, choose threshold, evaluate, save |
| Model artifacts | xgb_model.json, loan_default_model.joblib, metrics.json | Portable XGBoost model; preprocessing and threshold; results |
| Prediction service | predict.py | Load the model once; return probability, decision and risk band |
| API routes | app/main.py, app/schemas.py | REST endpoints; Pydantic rejects invalid input with HTTP 422 |
| Web frontend | app/static/ | Browser pages that call the API with JavaScript `fetch()` |
| Container | Dockerfile | Code, model and dependencies run the same everywhere |

| Endpoint | Method | Purpose |
|----|--|-------|
| / | GET | Web application (Loan Risk Studio) |
| /predict | POST | Score one application |
| /predict/batch | POST | Score up to 1,000 applications |
| /model-info | GET | Model type, threshold and headline test metrics |
| /model-metrics | GET | Full evaluation results used by the web app |
| /health | GET | Service and model status |
| /docs | GET | Interactive Swagger documentation |

\Needspace{14\baselineskip}

## Application flow

When a user edits the form, the browser checks the fields, waits 300 ms so it does not send a request on every
keystroke, computes the loan-to-income ratio and calls `POST /predict`. Pydantic validates the request (for
example, age must be 18–100 and grade must be A–G); invalid input returns HTTP 422 and the error is shown. Valid
input passes through the same preprocessing pipeline used in training, XGBoost returns a probability, and the
0.155 threshold and risk bands turn it into a decision.

![What happens when one application is scored.](figures/request_flow.png){ width=70% }


Example response for a 25-year-old renter asking for a grade D medical loan of 34% of income, with a previous default:

```json
{"default_probability": 0.9901, "predicted_default": true, "decision": "reject / manual review",
 "risk_band": "very high", "threshold_used": 0.155}
```

\Needspace{14\baselineskip}

## Web application: Loan Risk Studio

The web application is plain HTML, CSS and JavaScript served by the same FastAPI service, so it needs no extra
installation and is included in the Docker image automatically.

| Page | What the user can do |
|---|---------|
| Assess applicant | See the default probability on a gauge, the decision and risk band, updated live; example presets and historical default rates give context |
| Batch scoring | Upload a CSV (or a 25-row sample), view a sortable table, filter flagged rows and download the scores; invalid rows are reported, not fatal |
| Model insights | Test metrics, algorithm comparison, feature importance, interactive confusion matrix, threshold explanation |
| Field guide | Meaning, accepted values, typical range and historical default rate of each of the 11 inputs; also shown as help pop-ups beside each field |

![Assess applicant page: live risk score, decision and context.](figures/web_app_assess.png){ width=90% }


\Needspace{14\baselineskip}

# Algorithm Selection

Several algorithms covered in the course were compared, from simple and interpretable to complex. Comparing them
under the same conditions (same pipeline, same folds, same metrics) shows whether extra complexity is worth it.

| Algorithm | Why it was included |
|----|--------|
| Majority-class baseline | Always predicts "repaid"; shows why accuracy misleads (78% accurate, 0% of defaults caught) |
| Logistic Regression | The standard, highly interpretable credit-scoring model; a strong linear benchmark |
| K-Nearest Neighbours | Non-parametric; no assumption about the shape of the relationship |
| Decision Tree | Captures non-linear rules (such as the jump at grade D); easy to explain |
| Random Forest | Bagging ensemble of trees; reduces the high variance of a single tree |
| XGBoost | Gradient-boosting ensemble: trees built sequentially, each correcting earlier errors |

\Needspace{14\baselineskip}

## Cross-validation results

| Model | ROC-AUC (mean ± std) | PR-AUC | Recall @0.5 | Precision @0.5 | F1 @0.5 |
|-------|-----|---|---|---|---|
| Baseline (majority class) | 0.500 ± 0.000 | 0.219 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.875 ± 0.003 | 0.719 | 0.531 | 0.748 | 0.621 |
| KNN (k=25) | 0.896 ± 0.002 | 0.807 | 0.568 | 0.892 | 0.693 |
| Decision Tree | 0.912 ± 0.002 | 0.853 | 0.704 | 0.957 | 0.811 |
| Random Forest | 0.936 ± 0.002 | 0.890 | 0.713 | 0.970 | 0.822 |
| XGBoost | 0.950 ± 0.003 | 0.907 | 0.731 | 0.972 | 0.835 |

![Cross-validated ROC-AUC of each algorithm on the training set.](figures/cv_model_comparison.png){ width=75% }


\Needspace{14\baselineskip}

## Why XGBoost was chosen

- **Best performance on every metric:** highest ROC-AUC (0.950) and PR-AUC
  (0.907). The gap to Random Forest
  (0.015) is about five times the fold-to-fold
  standard deviation, so it is a real difference, not noise.
- **The data is non-linear:** Logistic Regression (0.875) is clearly behind
  the tree models. Risk jumps between grades and factors interact; boosted trees learn these patterns automatically.
- **Suited to tabular data with mixed feature types**, robust to outliers and skew, and handles feature redundancy
  (age and credit history length, correlation 0.86).
- **Fast enough:** about 0.9 s per fold versus 4.6 s
  for Random Forest; predictions take milliseconds in the API.
- **Well-calibrated probabilities** (Section 5), which matters because the bank needs an actual probability of default.

Trade-off acknowledged: XGBoost is less transparent than Logistic Regression. This is addressed with permutation
feature importance; a real deployment would add per-applicant explanations such as SHAP values.

\Needspace{14\baselineskip}

## Hyper-parameter tuning

A 40-iteration `RandomizedSearchCV` explored n_estimators, learning_rate, max_depth, min_child_weight, subsample,
colsample_bytree, gamma and reg_lambda. The best tuned configuration reached a CV ROC-AUC of
0.9500, while the starting configuration had scored 0.9504. Because
the tuned model was not better, the training script automatically kept the starting configuration
(n_estimators = 400, learning_rate = 0.05, max_depth = 6,
subsample = 0.9, colsample_bytree = 0.9). The difference is smaller than the
fold-to-fold standard deviation: the model is already close to the best these features allow.

\Needspace{14\baselineskip}

# Model Evaluation

\Needspace{14\baselineskip}

## Choice of metrics

Because only 22% of loans default, **accuracy is misleading**: predicting "repaid" for everyone is 78% accurate but
catches no defaults. The metrics used were:

- **ROC-AUC** (main selection metric): the probability that a randomly chosen defaulter is ranked as riskier than a
  randomly chosen good borrower. Independent of the threshold.
- **PR-AUC** (average precision): focuses on the minority (default) class.
- **Recall:** share of actual defaulters caught. Missing a defaulter is the most expensive mistake.
- **Precision:** of the applicants flagged as risky, how many really default.
- **F1-score, confusion matrix and Brier score** (accuracy of the probabilities themselves).

\Needspace{14\baselineskip}

## Results on the held-out test set

All numbers come from the 6,483 test loans, never used for training, selection, tuning or threshold choice.

| Model (threshold 0.5) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|-------|---|---|---|---|---|---|
| Logistic Regression | 0.870 | 0.719 | 0.859 | 0.750 | 0.533 | 0.623 |
| Random Forest | 0.934 | 0.888 | 0.932 | 0.969 | 0.714 | 0.822 |
| XGBoost (final) | 0.949 | 0.907 | 0.939 | 0.976 | 0.738 | 0.841 |

The test results closely match cross-validation (XGBoost ROC-AUC 0.949 on test vs
0.950 in CV), which shows that the model generalises and is not overfitted.

![ROC and precision-recall curves on the test set.](figures/roc_pr_curves.png){ width=100% }


\Needspace{14\baselineskip}

## Choosing the decision threshold

The default threshold of 0.5 assumes both mistakes cost the same, which is not true in lending. Approving a loan
that defaults (**false negative**) loses much of the principal, whereas rejecting a good customer (**false positive**)
loses only the interest margin. This project assumes a missed default costs
**5×** as much as a false alarm. The threshold that minimises expected cost
was found on out-of-fold training predictions (not the test set) and is **0.155**. For comparison, the threshold
that maximises F1 would be 0.46.

![Left: precision, recall and F1 by threshold. Right: expected cost per application.](figures/threshold_tradeoff.png){ width=100% }


| Test-set result | Threshold 0.50 | F1-optimal 0.46 | Cost-optimal 0.155 |
|------|---|---|---|
| Defaults caught (recall) | 73.8\% | 74.3\% | **85.3\%** |
| Precision | 97.6\% | 96.3\% | 67.5\% |
| Missed defaults (FN) | 371 | 364 | **208** |
| Good customers flagged (FP) | 26 | 40 | 584 |
| Expected cost per application | 0.290 | 0.287 | **0.251** |

**Interpretation.** Lowering the threshold to 0.155 catches 163 more defaulters (missed
defaults fall from 371 to 208, a 44% reduction), at the price of
558 more good applicants being flagged. Under the 5:1 cost assumption this cuts expected cost per
application by 14% compared with 0.5. In practice, flagged applications would go to manual review
rather than automatic rejection, and the threshold is one setting the bank can change.

![Confusion matrix at 0.50](figures/confusion_matrix_0.50.png){ width=45% }
![Confusion matrix at the cost-optimal threshold](figures/confusion_matrix_tuned.png){ width=45% }

\Needspace{14\baselineskip}

## Calibration

The Brier score is 0.051 (lower is better; Logistic Regression scored 0.104).
The calibration curve lies close to the diagonal: when the model predicts a 30% default probability, roughly 30% of
such applicants actually default. Class weighting was deliberately not used, because it distorts probabilities;
imbalance was handled with stratification, imbalance-aware metrics and threshold selection instead.

![Calibration curve of the final model on the test set.](figures/calibration_curve.png){ width=45% }


\Needspace{14\baselineskip}

## Which features matter?

![Permutation importance: drop in test ROC-AUC when each input is shuffled.](figures/feature_importance.png){ width=70% }


The five most important inputs are person_income, person_home_ownership, loan_percent_income, loan_grade, loan_intent. These match the EDA findings and lending sense: ability to repay,
financial stability, the lender's own risk grade and the loan purpose. *cb_person_default_on_file* has almost no
importance even though it doubles the default rate in the EDA: its information is already captured by the loan
grade.

\Needspace{14\baselineskip}

# Challenges Faced

| Challenge | How it was addressed |
|----|----------|
| Class imbalance (22% defaults) | Stratified splits and folds, ROC-AUC / PR-AUC / recall, and a cost-based threshold instead of re-weighting |
| Dirty data | Rows removed only where clearly invalid; value-level fixes placed inside the pipeline so the API applies them too |
| Missing interest rates (9.6%) | Custom transformer imputes by grade, fitted on training data only |
| Avoiding data leakage | All preprocessing inside a Pipeline refitted per CV fold; out-of-fold threshold; test set used once |
| Tuning gave no improvement | The script compares tuned and starting settings, keeps the better one, and the result is reported honestly |
| Training/serving consistency | Fitted preprocessing saved with the model; Pydantic rejects impossible inputs |
| Model failed to load on another computer | A pickled XGBoost model raised "input stream corrupted" on Windows / Python 3.14; fixed by saving XGBoost in its portable JSON format; predictions verified identical |
| Making the model usable | Web app with live scoring, batch upload, input help and model insights, served by the same FastAPI service |
| Reproducibility | Fixed seeds, pinned versions, installable package and 16 automated tests (pipeline, API and web app) |

\Needspace{14\baselineskip}

## Limitations

- **Assumed cost ratio.** The 5:1 cost of a missed default versus a false alarm is an assumption; real costs should
  come from the bank.
- **Loan grade is assigned by the lender** and is itself a risk assessment. The model is most useful as a second
  opinion alongside the existing grading process.
- **No time dimension.** The dataset has no dates, so the model could not be tested on later periods.
- **Limited features and unknown origin.** No credit score, existing debts or repayment history; the data's country
  and period are not documented.
- **Fairness.** Age is used as a feature; its use in lending is regulated in many jurisdictions, so a real system
  would need a fairness review.

\Needspace{14\baselineskip}

# Conclusion

\Needspace{14\baselineskip}

## Key findings

- XGBoost predicts loan default with ROC-AUC 0.949 on unseen data, clearly better than Logistic
  Regression (0.870) because the relationships are non-linear.
- Income, home ownership, loan-to-income ratio, loan grade and loan purpose drive most predictions.
- Choosing the threshold from business costs raised recall from 73.8\% to 85.3\% and
  reduced expected cost by 14%.
- The model is deployed as a validated, documented, tested and containerised REST API with a web application that
  non-technical users can operate.

\Needspace{14\baselineskip}

## Lessons learned

- Good data cleaning and a leakage-free pipeline matter more than algorithm tuning; tuning added nothing here.
- The right metric depends on the business problem; accuracy and even F1 can point to the wrong decision.
- Saving the whole pipeline, validating inputs and writing tests turn a notebook into a usable product.
- Reporting a negative result (tuning did not help) honestly is more useful than hiding it.
- Use a model library's own portable save format; pickled models can break on a different machine.
- A simple interface and clear explanations of the inputs matter as much as accuracy for real users.

\Needspace{14\baselineskip}

## Future improvements

- Add **SHAP explanations** per applicant so loan officers can see why an application was flagged.
- Agree real costs with the business and add a **fairness analysis** across age groups.
- Try **LightGBM / CatBoost** and stacking; collect richer features (credit score, debt-to-income, payment history).
- Add **MLOps**: experiment tracking (MLflow), CI/CD with GitHub Actions, drift monitoring and scheduled retraining.
- Store applications and predictions in **PostgreSQL** and deploy the container to a cloud service.

\Needspace{14\baselineskip}

# Appendix: How to run the project {-}

```bash
git clone https://github.com/[your-username]/loan-default-prediction.git
cd loan-default-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m loan_default.train      # train (about 5 min; a trained model is included)
pytest -q                         # 16 tests
uvicorn app.main:app --reload     # web app: http://127.0.0.1:8000/   API docs: /docs

docker build -t loan-default-api .
docker run -p 8000:8000 loan-default-api
```

**Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter, FastAPI, Pydantic,
HTML/CSS/JavaScript, Uvicorn, pytest, Docker, Git and GitHub.
