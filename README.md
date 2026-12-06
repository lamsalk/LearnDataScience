# Loan Default Prediction — End-to-End ML Project

Predict whether a loan applicant will **default**, using 32,581 historical loans. The project covers the full
machine-learning lifecycle:
- exploratory data analysis, data cleaning and feature engineering
- comparison of six algorithms, hyper-parameter tuning and cost-based threshold selection
- evaluation on a held-out test set
- deployment as a **FastAPI** service with a browser **web app (Loan Risk Studio)**, packaged with **Docker**

> AI/ML Capstone Project — Data Science-AI/ML Path

**Contents:** [Results](#results-at-a-glance) · [Architecture](#system-architecture) ·
[Web app](#web-app-loan-risk-studio) · [Training pipeline](#offline-training-pipeline) ·
[Project structure](#project-structure) · [Dataset](#dataset) · [How to run](#how-to-run) ·
[API](#api-reference) · [Tests](#tests) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

## Results at a glance

| Model (5-fold CV on training set) | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline (always "repaid") | 0.500 | 0.219 |
| Logistic Regression | 0.875 | 0.719 |
| KNN (k=25) | 0.896 | 0.807 |
| Decision Tree | 0.912 | 0.853 |
| Random Forest | 0.936 | 0.890 |
| **XGBoost (selected)** | **0.950** | **0.908** |

Final XGBoost model on the **held-out test set** (6,483 loans never seen during training or tuning):

| Metric | Threshold 0.50 | Cost-optimal threshold 0.155 |
|---|---|---|
| ROC-AUC | 0.949 | 0.949 |
| Recall (defaults caught) | 73.8% | **85.3%** |
| Precision | 97.6% | 67.5% |
| Missed defaults (FN) | 371 | **208** |
| Expected cost / application* | 0.290 | **0.251** (−14%) |

\* assuming a missed default costs 5× a wrongly rejected good customer (see the report, section 5).

Most influential inputs (permutation importance): annual income, home ownership, loan-to-income ratio,
loan grade, loan purpose.

![Model comparison](reports/figures/cv_model_comparison.png)

## System architecture

The system has two halves that only share the files in `models/`:

- **Offline training pipeline** — run once with `python -m loan_default.train`. It cleans the data, compares
  models, tunes, chooses the threshold, evaluates and writes the model artifacts and figures.
- **Online service** — one FastAPI application (Uvicorn server, port 8000), usually inside Docker. It loads the
  artifacts at start-up and serves both the web app and the REST API.

![System architecture](reports/figures/architecture.png)

| Component | Files | Responsibility |
|---|---|---|
| Offline training | `src/loan_default/data.py`, `features.py`, `train.py`, `evaluate.py` | Clean, engineer features, compare and tune models, pick threshold, evaluate, save |
| Model artifacts | `models/xgb_model.json`, `models/loan_default_model.joblib`, `models/metrics.json` | XGBoost model (portable JSON); fitted preprocessing + threshold; evaluation results |
| Prediction service | `src/loan_default/predict.py` | Load the model once, rebuild the pipeline, return probability, decision and risk band |
| API routes | `app/main.py`, `app/schemas.py` | REST endpoints; Pydantic validation rejects invalid input with HTTP 422 |
| Web frontend | `app/static/` | Browser pages that call the API with `fetch()` |
| Container | `Dockerfile` | Packages code, model and dependencies so the service runs the same everywhere |

### Application flow: scoring one applicant

![Request flow](reports/figures/request_flow.png)

1. The user edits the form on the **Assess applicant** page.
2. The browser checks the fields, waits 300 ms after the last keystroke and computes `loan_amnt / person_income`.
3. It sends the application as JSON to `POST /predict`.
4. **Pydantic** validates the request. Invalid input (for example age 150 or grade "Z") returns HTTP 422, and the
   message is shown on the page.
5. The **same preprocessing pipeline used in training** fixes impossible values, imputes, encodes and scales.
6. **XGBoost** returns the probability of default.
7. The 0.155 threshold turns it into a decision (approve / flag for manual review) and a risk band
   (low < 10%, medium 10–30%, high 30–60%, very high ≥ 60%).
8. The browser draws the gauge, the decision and the historical context.

The other flows:
- **Batch scoring:** the browser parses the CSV, marks invalid rows and sends valid rows to `POST /predict/batch`
  in chunks of 1,000.
- **Model insights:** reads `GET /model-metrics`, which serves `models/metrics.json`. No model is run.
- **Field guide:** built entirely in the browser from `app/static/params.js`.

## Web app: Loan Risk Studio

The web app is served by the same FastAPI service at **http://127.0.0.1:8000/**, with no extra installation:

| Page | What it does |
|---|---|
| **Assess applicant** | Enter an application and get the default probability (gauge), decision and risk band; updates live as you type. Includes low/high-risk example presets and historical default rates for context. |
| **Batch scoring** | Upload a CSV of applications (or try the 25-row sample), see sortable results, filter flagged rows and download the scores as CSV. Invalid rows are reported instead of breaking the batch. |
| **Model insights** | Test metrics, algorithm comparison, feature importance, an interactive confusion matrix and the cost-based threshold explanation. |
| **Field guide** | Explains all 11 input parameters: meaning, required/optional, accepted values, typical range, historical default rate by group and practical tips. The same details appear as ⓘ pop-ups beside every form field. |

The front end is plain HTML, CSS and JavaScript (`index.html`, `styles.css`, `app.js`, `params.js`) in `app/static/`.

![Web app: assess applicant](reports/figures/web_app_assess.png)

![Web app: model insights](reports/figures/web_app_insights.png)

## Offline training pipeline

![ML workflow](reports/figures/ml_workflow.png)

| # | Step | Where | What happens |
|---|---|---|---|
| 1 | Load and clean | `data.py` | 32,581 rows → remove 165 duplicates and 5 impossible ages → **32,411** loans (21.9% default) |
| 2 | Split | `data.py` | Stratified 80/20, `random_state=42` → 25,928 train / 6,483 test. The test set is locked away. |
| 3 | Preprocessing pipeline | `features.py` | `FeatureEngineer` (fix impossible employment length, grade-aware interest-rate imputation, missing flags, log features) + `ColumnTransformer` (median impute + scale, one-hot, ordinal grade) |
| 4 | Compare 6 algorithms | `train.py` | Stratified 5-fold CV on the training set only; XGBoost best (ROC-AUC 0.950) |
| 5 | Tune XGBoost | `train.py` | 40-iteration `RandomizedSearchCV`; the better of the tuned and starting configurations is kept (here: the starting one, 400 trees, learning rate 0.05, depth 6) |
| 6 | Choose threshold | `train.py`, `evaluate.py` | Out-of-fold predictions; threshold that minimises expected cost (missed default = 5× false alarm) → **0.155** |
| 7 | Final evaluation | `evaluate.py` | Evaluated **once** on the test set; ROC/PR curves, confusion matrices, calibration, threshold trade-off |
| 8 | Explain | `train.py` | Permutation feature importance on the test set |
| 9 | Save | `predict.py` | `xgb_model.json`, `loan_default_model.joblib`, `metrics.json`, CSV tables, figures |

Because every preprocessing step lives inside the scikit-learn `Pipeline`, cross-validation, final training and
the API all prepare data identically, so there is no data leakage and no training/serving skew.

**Why two model files?** XGBoost is saved with its own `save_model()` JSON format, which is portable across
operating systems and Python versions. The scikit-learn preprocessing steps and the threshold are saved with
joblib. An earlier version pickled the whole pipeline, and it failed to load on Windows / Python 3.14 with
`XGBoostError: input stream corrupted`.

## Project structure

```
loan-default-prediction/
├── app/                     FastAPI service + web app
│   ├── main.py              routes: web app (/), /predict, /predict/batch, /model-info, /model-metrics, /health
│   ├── schemas.py           Pydantic request/response models with validation
│   └── static/              front end: index.html, styles.css, app.js, params.js (field descriptions),
│                            reference.json (historical default rates), sample_applications.csv
├── data/raw/                credit_risk_dataset.csv (included, 1.8 MB)
├── models/                  xgb_model.json, loan_default_model.joblib, metrics.json, cv_comparison.csv,
│                            feature_importance.csv
├── notebooks/01_eda.ipynb   exploratory data analysis (executed, with outputs)
├── reports/
│   ├── figures/             all charts, architecture diagrams and web-app screenshots
│   └── Capstone_Report.pdf  project report
├── src/loan_default/
│   ├── config.py            paths, feature lists, cost assumption, constants
│   ├── data.py              loading, cleaning, stratified split
│   ├── features.py          FeatureEngineer + preprocessing pipeline
│   ├── evaluate.py          metrics, threshold selection, plots
│   ├── train.py             full training run
│   └── predict.py           save/load model, score applications
├── tests/                   pytest tests for the pipeline, API and web app
├── Dockerfile
├── requirements.txt         full development environment
├── requirements-api.txt     minimal runtime deps for Docker
└── pyproject.toml           package definition and pytest settings
```

## Dataset

**Credit Risk Dataset** (Kaggle, by Lao Tse): <https://www.kaggle.com/datasets/laotse/credit-risk-dataset>

The CSV is already included at `data/raw/credit_risk_dataset.csv`. To download it yourself, sign in to Kaggle,
download `credit_risk_dataset.csv` from the link above and place it in `data/raw/`, or use the Kaggle CLI:

```bash
kaggle datasets download -d laotse/credit-risk-dataset -p data/raw --unzip
```

### Input parameters

| Column | Description | Required | Accepted values | Typical range |
|---|---|---|---|---|
| `person_age` | Age in years | Yes | 18 – 100 | 22 – 40 (median 26) |
| `person_income` | Annual income | Yes | > 0 | 22,900 – 138,000 (median 55,000) |
| `person_home_ownership` | Housing situation | Yes | RENT, OWN, MORTGAGE, OTHER | RENT 50%, MORTGAGE 41% |
| `person_emp_length` | Years in current job | No | 0 – 60 or blank | 0 – 13 (median 4) |
| `loan_intent` | Loan purpose | Yes | EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT | 11 – 20% each |
| `loan_grade` | Lender's risk grade | Yes | A (best) – G (worst) | A 33%, B 32%, C 20% |
| `loan_amnt` | Loan amount | Yes | > 0 | 2,000 – 24,000 (max seen 35,000) |
| `loan_int_rate` | Interest rate (%) | No | 0.01 – 40 or blank | 6.0 – 16.3% |
| `loan_percent_income` | Loan amount / income | No (auto) | 0 – 5 or blank | 0.04 – 0.38 |
| `cb_person_default_on_file` | Previous default on credit bureau file | Yes | Y, N | N 82% |
| `cb_person_cred_hist_length` | Credit history length (years) | Yes | 0 – 60 | 2 – 14 (median 4) |
| **`loan_status`** | **Target: 1 = default, 0 = repaid** | — | — | 21.9% default |

Optional fields left blank are filled by the pipeline: employment length with the training median, interest rate
with the median for the loan grade, and loan-to-income ratio as `loan_amnt / person_income`. The **Field guide**
page in the web app explains each parameter in detail.

## How to run

Requires Python 3.10+ (developed with Python 3.13; Windows users: use the activate command shown below).

### 1. Set up the environment

```bash
git clone https://github.com/<your-username>/loan-default-prediction.git
cd loan-default-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` also installs this project's own package (`pip install -e .`), so `import loan_default` works
everywhere.

### 2. Explore the data (optional)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 3. Train the model (optional — a trained model is included)

```bash
python -m loan_default.train          # full run, ~5 minutes
python -m loan_default.train --fast   # smaller tuning search, ~2 minutes
```

This rewrites everything in `models/` and the charts in `reports/figures/`. Restart the server afterwards to load
the new model.

### 4. Run the tests

```bash
pytest -q
```

### 5. Start the web app and API

```bash
uvicorn app.main:app --reload
```

| Open | For |
|---|---|
| <http://127.0.0.1:8000/> | **Web app** (Loan Risk Studio) |
| <http://127.0.0.1:8000/docs> | Interactive Swagger API documentation |

### 6. Run with Docker

```bash
docker build -t loan-default-api .
docker run -p 8000:8000 loan-default-api
```

Then open <http://localhost:8000/> (web app) or <http://localhost:8000/docs> (API docs). The image contains only the
runtime dependencies (`requirements-api.txt`), the code, the web app and the trained model, and runs as a
non-root user.

## API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web app (Loan Risk Studio) |
| `/predict` | POST | Score one application |
| `/predict/batch` | POST | Score up to 1,000 applications (`{"applications": [...]}`) |
| `/model-info` | GET | Model type, threshold and headline test metrics |
| `/model-metrics` | GET | Full evaluation results used by the web app |
| `/health` | GET | Service and model status |
| `/docs` | GET | Swagger UI |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"person_age": 25, "person_income": 35000, "person_home_ownership": "RENT",
       "person_emp_length": 2, "loan_intent": "MEDICAL", "loan_grade": "D",
       "loan_amnt": 12000, "loan_int_rate": 15.5, "loan_percent_income": 0.34,
       "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 3}'
```

Response:

```json
{"default_probability": 0.9901, "predicted_default": true,
 "decision": "reject / manual review", "risk_band": "very high", "threshold_used": 0.155}
```

`person_emp_length`, `loan_int_rate` and `loan_percent_income` are optional. Invalid input returns
**HTTP 422** with a message naming the field.

## Tests

16 automated tests (`pytest -q`):

| File | Covers |
|---|---|
| `tests/test_pipeline.py` | Cleaning removes duplicates and bad ages; split is stratified; `FeatureEngineer` fixes impossible values and imputes by grade; preprocessed data has no missing values |
| `tests/test_api.py` | Health and model info; predictions are valid probabilities; a risky applicant scores higher than a safe one; optional fields can be omitted; batch scoring; invalid inputs return 422; the web app and its static files are served; `/model-metrics` works |

## Troubleshooting

| Problem | Fix |
|---|---|
| `XGBoostError: input stream corrupted` | You have an old pickled model. Pull the latest code (the model is now saved as `models/xgb_model.json`) or retrain with `python -m loan_default.train`. |
| `503 Model not trained yet` | `models/xgb_model.json` or `models/loan_default_model.joblib` is missing. Run `python -m loan_default.train`. |
| `ModuleNotFoundError: loan_default` | Activate the virtual environment and run `pip install -r requirements.txt` (it installs the package in editable mode). |
| Port 8000 already in use | Start on another port: `uvicorn app.main:app --port 8001`. |
| Web app shows "API unavailable" | Make sure Uvicorn is running and open the page from the same address and port as the API. |

## Limitations

- The 5:1 cost ratio behind the 0.155 threshold is an assumption; real costs should come from the lender.
- `loan_grade` is itself a lender risk judgement, so the model works best as a second opinion alongside it.
- The dataset has no dates (no time-based validation) and its country and period are not documented.
- `person_age` is used as a feature; its use in lending decisions may be regulated, so a fairness review is needed
  before real use.
- Predictions support, and do not replace, a credit officer's decision.

## Method summary

1. **Cleaning** — removed 165 duplicate rows and 5 rows with impossible ages (123, 144); impossible employment
   lengths are set to missing inside the pipeline.
2. **Feature engineering** — grade-aware imputation of interest rate, missing-value indicators, log of income and
   loan amount, income per year of credit history, ordinal encoding of loan grade, one-hot encoding of categories.
3. **Model selection** — six algorithms compared with stratified 5-fold cross-validation on the training set only.
4. **Tuning** — 40-iteration `RandomizedSearchCV` over XGBoost hyper-parameters; the better of the tuned and
   default configurations is kept.
5. **Threshold** — chosen to minimise expected business cost on out-of-fold predictions, not on the test set.
6. **Evaluation** — one final evaluation on the 20% held-out test set; permutation feature importance.
7. **Deployment** — portable model files, FastAPI + Pydantic service, web app, 16 tests, Docker image.

The full write-up is in [`reports/Capstone_Report.pdf`](reports/Capstone_Report.pdf).

## Tech stack

| Area | Tools |
|---|---|
| Data & ML | Python, pandas, NumPy, scikit-learn, XGBoost, joblib |
| Analysis & visualisation | Jupyter, Matplotlib, Seaborn |
| Serving | FastAPI, Pydantic, Uvicorn |
| Web app | HTML, CSS, JavaScript (no framework, no build step) |
| Quality & delivery | pytest, Docker, Git / GitHub |
