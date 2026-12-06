"""End-to-end training script.

Run from the project root:
    python -m loan_default.train            # full run (about 3-6 minutes on a laptop)
    python -m loan_default.train --fast     # quick run with a smaller tuning search

Steps
1. Load and clean the data, stratified 80/20 train/test split.
2. Compare 6 algorithms with 5-fold stratified cross-validation on the training set.
3. Tune the best algorithm (XGBoost) with RandomizedSearchCV.
4. Choose the decision threshold that minimises expected business cost, using
   out-of-fold predictions on the training set (never the test set).
5. Fit the final pipeline on the whole training set and evaluate ONCE on the test set.
6. Save the model, metrics.json and all figures.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone

import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from loan_default import evaluate as ev
from loan_default.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FEATURES,
)
from loan_default.data import clean, load_raw, split
from loan_default.features import build_pipeline
from loan_default.predict import save_model


def candidate_models() -> dict:
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "KNN (k=25)": KNeighborsClassifier(n_neighbors=25, weights="distance"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }


def compare_models(X_train, y_train, cv) -> pd.DataFrame:
    rows = []
    for name, model in candidate_models().items():
        t0 = time.time()
        scores = cross_validate(
            build_pipeline(model), X_train, y_train, cv=cv, n_jobs=1,
            scoring=["roc_auc", "average_precision", "f1", "recall", "precision"],
        )
        rows.append({
            "model": name,
            "roc_auc_mean": scores["test_roc_auc"].mean(),
            "roc_auc_std": scores["test_roc_auc"].std(),
            "pr_auc_mean": scores["test_average_precision"].mean(),
            "f1_at_0.5": scores["test_f1"].mean(),
            "recall_at_0.5": scores["test_recall"].mean(),
            "precision_at_0.5": scores["test_precision"].mean(),
            "fit_seconds": (time.time() - t0) / CV_FOLDS,
        })
        print(f"  {name:28s} ROC-AUC={rows[-1]['roc_auc_mean']:.4f} ± {rows[-1]['roc_auc_std']:.4f}")
    return pd.DataFrame(rows).round(4)


def tune_xgboost(X_train, y_train, cv, n_iter: int) -> RandomizedSearchCV:
    param_dist = {
        "model__n_estimators": randint(300, 1200),
        "model__learning_rate": loguniform(0.01, 0.1),
        "model__max_depth": randint(3, 10),
        "model__min_child_weight": randint(1, 10),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__gamma": uniform(0, 2),
        "model__reg_lambda": loguniform(0.1, 20),
    }
    base = build_pipeline(XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE))
    search = RandomizedSearchCV(
        base, param_dist, n_iter=n_iter, scoring="roc_auc", cv=cv,
        random_state=RANDOM_STATE, n_jobs=1, refit=True, verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def main(fast: bool = False):
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*ill-defined.*")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("1) Loading and cleaning data")
    df, clean_log = clean(load_raw())
    X_train, X_test, y_train, y_test = split(df)
    print(f"   {clean_log}")
    print(f"   train={len(X_train)}  test={len(X_test)}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print("2) Comparing algorithms with 5-fold cross-validation")
    cv_df = compare_models(X_train, y_train, cv)
    cv_df.to_csv(MODELS_DIR / "cv_comparison.csv", index=False)
    ev.plot_cv_comparison(cv_df[cv_df.model != "Baseline (majority class)"], FIGURES_DIR / "cv_model_comparison.png")

    n_iter = 8 if fast else 40
    print(f"3) Tuning XGBoost with RandomizedSearchCV (n_iter={n_iter})")
    search = tune_xgboost(X_train, y_train, cv, n_iter)
    best_params = {k.replace("model__", ""): (round(float(v), 4) if isinstance(v, float) else int(v))
                   for k, v in search.best_params_.items()}
    print(f"   best CV ROC-AUC = {search.best_score_:.4f}")
    print(f"   best params     = {best_params}")
    default_cv = float(cv_df.loc[cv_df.model == "XGBoost", "roc_auc_mean"].iloc[0])
    if search.best_score_ >= default_cv:
        chosen_cfg, final_model = "tuned", search.best_estimator_
    else:
        # Random search did not beat the hand-picked defaults: keep the better configuration
        chosen_cfg = "default"
        best_params = {k: v for k, v in candidate_models()["XGBoost"].get_params().items()
                       if k in best_params and v is not None}
        final_model = build_pipeline(candidate_models()["XGBoost"]).fit(X_train, y_train)
    print(f"   using {chosen_cfg} XGBoost configuration: {best_params}")

    print("4) Choosing decision threshold from out-of-fold predictions")
    oof_proba = cross_val_predict(
        clone(final_model),
        X_train, y_train, cv=cv, method="predict_proba",
    )[:, 1]
    threshold = ev.min_cost_threshold(y_train, oof_proba, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    f1_threshold = ev.best_f1_threshold(y_train, oof_proba)
    print(f"   cost-optimal threshold = {threshold:.3f}  (F1-optimal would be {f1_threshold:.3f})")

    print("5) Final evaluation on the held-out test set")
    test_proba = final_model.predict_proba(X_test)[:, 1]
    final_at_05 = ev.classification_metrics(y_test, test_proba, 0.5)
    final_at_t = ev.classification_metrics(y_test, test_proba, threshold)
    print(f"   @0.50: {final_at_05}")
    print(f"   @{threshold:.2f}: {final_at_t}")

    # Fit two reference models on the full training set for the test-set comparison plots
    reference = {}
    for name in ["Logistic Regression", "Random Forest"]:
        pipe = build_pipeline(candidate_models()[name]).fit(X_train, y_train)
        reference[name] = pipe.predict_proba(X_test)[:, 1]
    test_comparison = {name: ev.classification_metrics(y_test, p, 0.5) for name, p in reference.items()}
    test_comparison["XGBoost (final)"] = final_at_05

    ev.plot_roc_pr({**reference, "XGBoost (final)": test_proba}, y_test, FIGURES_DIR / "roc_pr_curves.png")
    ev.plot_confusion(y_test, test_proba, 0.5, FIGURES_DIR / "confusion_matrix_0.50.png", "Threshold 0.50")
    ev.plot_confusion(y_test, test_proba, threshold, FIGURES_DIR / "confusion_matrix_tuned.png",
                      f"Tuned threshold {threshold:.2f}")
    ev.plot_threshold(y_test, test_proba, threshold, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE,
                      FIGURES_DIR / "threshold_tradeoff.png")
    cost = {f"threshold_{t:.2f}": round(ev.expected_cost(y_test, test_proba, t, COST_FALSE_NEGATIVE,
                                                          COST_FALSE_POSITIVE), 4)
            for t in [0.5, f1_threshold, threshold]}
    cost["approve_everyone"] = round(ev.expected_cost(y_test, test_proba, 1.01, COST_FALSE_NEGATIVE,
                                                       COST_FALSE_POSITIVE), 4)
    ev.plot_calibration(y_test, test_proba, FIGURES_DIR / "calibration_curve.png")

    print("6) Permutation feature importance")
    perm = permutation_importance(final_model, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": RAW_FEATURES, "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
    imp.round(5).to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    ev.plot_feature_importance(imp, FIGURES_DIR / "feature_importance.png")

    print("7) Saving model and metrics")
    save_model(final_model, threshold, RAW_FEATURES)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "data": {**clean_log, "train_rows": len(X_train), "test_rows": len(X_test)},
        "cv_comparison": cv_df.to_dict(orient="records"),
        "tuning": {"n_iter": n_iter, "best_cv_roc_auc": round(float(search.best_score_), 4),
                   "default_xgb_cv_roc_auc": round(default_cv, 4), "chosen_configuration": chosen_cfg,
                   "final_params": best_params},
        "threshold": round(threshold, 4),
        "f1_optimal_threshold": round(f1_threshold, 4),
        "cost_assumption": {"false_negative": COST_FALSE_NEGATIVE, "false_positive": COST_FALSE_POSITIVE},
        "expected_cost_per_application_test": cost,
        "test_metrics_f1_threshold": ev.classification_metrics(y_test, test_proba, f1_threshold),
        "test_metrics_threshold_0.5": final_at_05,
        "test_metrics_tuned_threshold": final_at_t,
        "test_comparison_at_0.5": test_comparison,
        "feature_importance": imp.round(5).to_dict(orient="records"),
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Done in {metrics['runtime_seconds']} s -> {MODEL_PATH.name}, xgb_model.json, {METRICS_PATH.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the loan default model")
    parser.add_argument("--fast", action="store_true", help="smaller hyper-parameter search")
    main(**vars(parser.parse_args()))
