---
title: "Loan Default Prediction"
subtitle: "An end-to-end machine-learning system for credit risk"
author: "[Your Name] · [Your ID]"
institute: "AI/ML Capstone Project · Data Science-AI/ML Path"
date: "December 2026"
theme: "metropolis"
aspectratio: 169
fontsize: 10pt
mainfont: "Inter"
monofont: "DejaVu Sans Mono"
section-titles: false
header-includes:
  - \definecolor{brand}{HTML}{1E3A8A}
  - \definecolor{accent}{HTML}{2563EB}
  - \definecolor{warn}{HTML}{C2410C}
  - \definecolor{paper}{HTML}{F7F8FB}
  - \setbeamercolor{frametitle}{bg=brand, fg=white}
  - \setbeamercolor{normal text}{fg=black!85, bg=paper}
  - \setbeamercolor{alerted text}{fg=accent}
  - \setbeamercolor{progress bar}{fg=accent, bg=brand!20}
  - \setbeamercolor{title separator}{fg=accent}
  - \setbeamercolor{background canvas}{bg=paper}
  - \metroset{progressbar=frametitle, numbering=fraction, block=fill}
  - \setbeamertemplate{caption}{\raggedright\insertcaption\par}
  - \usepackage{tabularx}
  - \newcommand{\bignum}[1]{{\LARGE\bfseries\color{accent}#1}}
  - \newcommand{\bigwarn}[1]{{\LARGE\bfseries\color{warn}#1}}
...

## The problem and the data

:::::: {.columns}
::: {.column width="50%"}
**Which loan applicants will default?**

- A missed default loses much of the loan; rejecting a good customer loses only interest.
- **Binary classification:** predict `loan_status` (1 = default) from data known at application time.
- Output: a **probability**, turned into *approve* or *flag for manual review*.
- **Data:** Kaggle Credit Risk Dataset, 32,581 loans, 11 inputs (applicant, loan, credit history).
:::
::: {.column width="46%"}
**Data quality problems found**

| Problem | Found |
|:----------------------------|------:|
| Duplicate rows (removed) | 165 |
| Ages over 100, e.g. 123, 144 (removed) | 5 |
| Interest rates missing | 9.6\% |
| Longest employment length | 123 years |

After cleaning: **32,411 loans**, 21.9\% defaulted.
:::
::::::

::: notes
The question: given what we know at application time, how likely is this person to default? EDA found
duplicates, impossible values and missing interest rates. Only clearly invalid rows were removed.
:::

## Exploratory data analysis: what separates risk

![](figures/eda_default_rate_by_category.png){ width=95% }

:::::: {.columns}
::: {.column width="24%"}
`\bignum{22\%}`{=latex}\
only 1 loan in 5 defaults: accuracy misleads
:::
::: {.column width="24%"}
`\bignum{10→98\%}`{=latex}\
default rate from grade A to grade G
:::
::: {.column width="24%"}
`\bignum{32 vs 8\%}`{=latex}\
renters vs home owners
:::
::: {.column width="24%"}
`\bignum{22→69\%}`{=latex}\
when the loan is over 30\% of income
:::
::::::

::: notes
Imbalanced data, so accuracy is not used. Grade is the strongest signal, with a jump between C and D.
These non-linear patterns suggested tree models would beat a linear model.
:::

## Approach: from raw CSV to a deployed model

![](figures/ml_workflow.png){ width=78% }

:::::: {.columns}
::: {.column width="33%"}
**Feature pipeline**\
Interest rate imputed by grade median; impossible employment → missing + flag; log income and loan; grade ordinal 0–6; one-hot; scaling.
:::
::: {.column width="32%"}
**No leakage**\
One scikit-learn Pipeline, refitted in each CV fold and saved with the model, so the API prepares data identically.
:::
::: {.column width="32%"}
**Honest evaluation**\
Stratified 80/20 split (25,928 / 6,483); test set used once; fixed seed; one command to retrain.
:::
::::::

## Algorithm selection: XGBoost wins

:::::: {.columns}
::: {.column width="52%"}
**ROC-AUC, stratified 5-fold CV (training set only)**

| Model | ROC-AUC | PR-AUC |
|:----------------|----:|----:|
| **XGBoost** | **0.950** | **0.907** |
| Random Forest | 0.936 | 0.890 |
| Decision Tree | 0.912 | 0.853 |
| KNN (k = 25) | 0.896 | 0.807 |
| Logistic Regression | 0.875 | 0.719 |
| Baseline ("repaid") | 0.500 | 0.219 |
:::
::: {.column width="45%"}
**Why XGBoost**

- **Best on every metric**; lead over Random Forest ≈ 5× the fold-to-fold noise.
- **Learns non-linear risk** (the C→D jump, interactions).
- **Suits tabular data**: mixed types, skew, correlated inputs.
- **Fast, calibrated probabilities** (Brier 0.051).

**Tuning:** 40-iteration random search (0.9500) did not beat the starting settings
(0.9504) → kept 400 trees, learning rate 0.05, depth 6.
:::
::::::

## Model evaluation on 6,483 unseen loans

:::::: {.columns}
::: {.column width="58%"}
![](figures/roc_pr_curves.png){ width=100% }

All figures are from the held-out test set, never used for training, model choice, tuning or the threshold.
:::
::: {.column width="39%"}
| Test metric | Value |
|:------------------|-------:|
| ROC-AUC (CV 0.950) | **0.949** |
| Recall @ 0.155 | **85.3\%** |
| Precision @ 0.155 | 67.5\% |
| PR-AUC (no-skill 0.22) | 0.907 |
| Brier score | 0.051 |

**Top inputs:** income, home ownership, loan-to-income ratio, grade, purpose.
:::
::::::

## From probability to decision: a cost-based threshold

Assumption: a missed default costs **5×** a false alarm. The threshold minimising expected cost on
out-of-fold training predictions is **0.155** (not 0.5).

:::::: {.columns}
::: {.column width="56%"}
![](figures/threshold_tradeoff.png){ width=100% }
:::
::: {.column width="41%"}
| Test set | 0.50 | 0.155 |
|:-------------|---:|---:|
| Defaults caught | 73.8\% | **85.3\%** |
| Missed defaults | 371 | **208** |
| False alarms | 26 | 584 |
| Cost / application | 0.290 | **0.251** |

163 more defaulters caught; cost −14%. Flagged cases go to manual review.
:::
::::::

## Architecture and application flow

:::::: {.columns}
::: {.column width="52%"}
![](figures/architecture.png){ width=100% }
:::
::: {.column width="42%"}
- **Training** writes `xgb_model.json`, a preprocessing `.joblib` and `metrics.json`.
- **One FastAPI app in Docker** serves the API and web app.
- **Scoring:** `POST /predict` → Pydantic check (bad input: HTTP 422) → same preprocessing → XGBoost → threshold + risk band.
- Also `/predict/batch`, `/model-info`, `/model-metrics`, `/health`, `/docs`.
:::
::::::

## Web application: Loan Risk Studio

:::::: {.columns}
::: {.column width="60%"}
![](figures/web_app_assess.png){ width=100% }
:::
::: {.column width="37%"}
**Assess applicant**: live gauge, decision and risk band as you type.

**Batch scoring**: upload a CSV, sort, filter, download; bad rows flagged, not fatal.

**Model insights & field guide**: metrics, confusion matrix, threshold explanation, help for all 11 inputs.

Plain HTML/CSS/JS served by the same FastAPI app; included in Docker.
:::
::::::

## Challenges, limitations and next steps

:::::: {.columns}
::: {.column width="55%"}
| Challenge | Fix |
|:--------------|:----------------------|
| Imbalance (22%) | Stratify; AUC, recall; cost threshold |
| Dirty data | Drop invalid rows; fixes in pipeline |
| Leakage | Per-fold preprocessing; test used once |
| Tuning no gain | Kept better settings, said so |
| Failed on Windows | Pickle → portable JSON |
| Usability | Web app, help, 16 tests |
:::
::: {.column width="42%"}
**Limitations**

- 5 : 1 cost ratio is assumed.
- Grade is the lender's own view: a second opinion.
- No dates; age needs a fairness review.

**Future work**

- SHAP explanations; fairness analysis.
- LightGBM / CatBoost; richer features.
- MLflow, CI/CD, drift monitoring, cloud.
:::
::::::

## Conclusion

\begin{center}
{\Large\bfseries XGBoost predicts default with ROC-AUC 0.949, catches 85\% of defaulters
at a cost-based threshold, and is deployed as a tested API and web app.}
\end{center}

\vspace{10pt}

:::::: {.columns}
::: {.column width="32%"}
\alert{\textbf{Lesson 1}}\
Clean data and a leakage-free pipeline mattered more than tuning.
:::
::: {.column width="32%"}
\alert{\textbf{Lesson 2}}\
The right metric and threshold come from the business, not accuracy.
:::
::: {.column width="32%"}
\alert{\textbf{Lesson 3}}\
Portable model files, validation and tests turn a notebook into a product.
:::
::::::

\vspace{14pt}
\begin{center}{\LARGE\bfseries\color{brand} Thank you · Questions?}\end{center}
