"""
evaluate.py
-----------
Model evaluation utilities: Precision, Recall, F1, ROC-AUC, confusion matrix,
and diagnostic plots (ROC curves, feature importance, confusion matrices).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

sns.set_style("whitegrid")


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    print(f"\n--- {name} results ---")
    for k, v in metrics.items():
        print(f"{k:12s}: {v}")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

    return metrics


def plot_all_diagnostics(models: dict, X_test, y_test, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- ROC curves, all models on one plot ---
    plt.figure(figsize=(7, 6))
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close()

    # --- Confusion matrices, one subplot per model ---
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Default", "Default"],
                    yticklabels=["No Default", "Default"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close()

    # --- Feature importance for tree-based models ---
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feat_names = X_test.columns
            idx = np.argsort(importances)[-15:]
            plt.figure(figsize=(8, 6))
            plt.barh(range(len(idx)), importances[idx], color="#2c7fb8")
            plt.yticks(range(len(idx)), [feat_names[i] for i in idx])
            plt.xlabel("Importance")
            plt.title(f"Top 15 Feature Importances — {name}")
            plt.tight_layout()
            plt.savefig(out_dir / f"feature_importance_{name}.png", dpi=150)
            plt.close()

    # --- Logistic regression coefficients (interpretability) ---
    for name, model in models.items():
        if hasattr(model, "coef_"):
            coefs = model.coef_[0]
            feat_names = X_test.columns
            idx = np.argsort(np.abs(coefs))[-15:]
            plt.figure(figsize=(8, 6))
            colors = ["#d7191c" if coefs[i] > 0 else "#2c7bb6" for i in idx]
            plt.barh(range(len(idx)), coefs[idx], color=colors)
            plt.yticks(range(len(idx)), [feat_names[i] for i in idx])
            plt.xlabel("Coefficient (log-odds impact)")
            plt.title(f"Top 15 Coefficients — {name}")
            plt.tight_layout()
            plt.savefig(out_dir / f"coefficients_{name}.png", dpi=150)
            plt.close()
