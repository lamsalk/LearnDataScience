"""Metrics and evaluation plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 for the default class."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def expected_cost(y_true, proba, threshold, cost_fn, cost_fp) -> float:
    """Average cost per application at a given threshold."""
    pred = (proba >= threshold).astype(int)
    y_true = np.asarray(y_true)
    fn = np.sum((pred == 0) & (y_true == 1))
    fp = np.sum((pred == 1) & (y_true == 0))
    return float((cost_fn * fn + cost_fp * fp) / len(y_true))


def min_cost_threshold(y_true, proba, cost_fn, cost_fp) -> float:
    """Threshold that minimises the expected business cost."""
    grid = np.linspace(0.01, 0.99, 197)
    costs = [expected_cost(y_true, proba, t, cost_fn, cost_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cv_comparison(cv_df: pd.DataFrame, path):
    d = cv_df.sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(d["model"], d["roc_auc_mean"], xerr=d["roc_auc_std"], color=BLUE, alpha=0.85)
    for i, v in enumerate(d["roc_auc_mean"]):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC (5-fold cross-validation, mean ± std)")
    ax.set_title("Model comparison on the training set")
    _save(fig, path)


def plot_roc_pr(results: dict, y_true, path):
    """results: {model_name: probabilities on the test set}"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, proba in results.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, proba):.3f})")
        p, r, _ = precision_recall_curve(y_true, proba)
        axes[1].plot(r, p, label=f"{name} (AP={average_precision_score(y_true, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    axes[1].axhline(np.mean(y_true), ls="--", color=GREY, lw=1, label="No-skill baseline")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test set)")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    _save(fig, path)


def plot_confusion(y_true, proba, threshold, path, title):
    pred = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, pred), display_labels=["Repaid (0)", "Default (1)"]
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title, fontsize=11)
    ax.grid(False)
    _save(fig, path)


def plot_threshold(y_true, proba, chosen, cost_fn, cost_fp, path):
    thresholds = np.linspace(0.02, 0.95, 94)
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append((t, precision_score(y_true, pred, zero_division=0), recall_score(y_true, pred),
                     f1_score(y_true, pred), expected_cost(y_true, proba, t, cost_fn, cost_fp)))
    d = pd.DataFrame(rows, columns=["t", "precision", "recall", "f1", "cost"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(d.t, d.precision, label="Precision", color=BLUE)
    ax.plot(d.t, d.recall, label="Recall", color=ORANGE)
    ax.plot(d.t, d.f1, label="F1", color="black", lw=2)
    ax.axvline(chosen, ls="--", color=GREY)
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Precision / recall trade-off (test set)")
    ax.legend(loc="lower center")
    ax = axes[1]
    ax.plot(d.t, d.cost, color=ORANGE, lw=2)
    ax.axvline(chosen, ls="--", color=GREY)
    ax.text(chosen + 0.01, d.cost.max() * 0.9, f"chosen = {chosen:.2f}", color=GREY)
    ax.set(xlabel="Decision threshold", ylabel="Expected cost per application",
           title=f"Business cost (missed default = {cost_fn:g}x false alarm)")
    _save(fig, path)


def plot_feature_importance(imp: pd.DataFrame, path, top=15):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance_mean"], xerr=d["importance_std"], color=BLUE, alpha=0.85)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation feature importance (test set)")
    _save(fig, path)


def plot_calibration(y_true, proba, path):
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", color=BLUE, label="Final model")
    ax.set(xlabel="Predicted default probability", ylabel="Observed default rate", title="Calibration (test set)")
    ax.legend()
    _save(fig, path)
