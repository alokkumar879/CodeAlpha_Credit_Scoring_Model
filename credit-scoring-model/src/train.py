"""
train.py
--------
Trains and compares three classification models for credit default prediction:
  1. Logistic Regression (baseline, interpretable)
  2. Decision Tree
  3. Random Forest

Saves the best-performing model (by ROC-AUC) plus the fitted scaler to models/.

Run:
    python src/train.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV

from features import engineer_features, encode_and_scale, TARGET_COL
from evaluate import evaluate_model, plot_all_diagnostics

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    df = engineer_features(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_proc, scaler = encode_and_scale(X_train, fit=True)
    X_test_proc, _ = encode_and_scale(X_test, scaler=scaler, fit=False)

    return X_train_proc, X_test_proc, y_train, y_test, scaler


def get_models_and_grids():
    """Return model instances with small hyperparameter grids for GridSearchCV."""
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            {"C": [0.01, 0.1, 1, 10]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [5, 10, 20]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
            {"n_estimators": [200, 400], "max_depth": [8, 12, None], "min_samples_leaf": [1, 5]},
        ),
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, scaler = load_and_prepare()

    results = {}
    fitted_models = {}

    for name, (model, param_grid) in get_models_and_grids().items():
        print(f"\n=== Training {name} ===")
        grid = GridSearchCV(model, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        print(f"Best params: {grid.best_params_}")

        metrics = evaluate_model(best_model, X_test, y_test, name)
        results[name] = metrics
        fitted_models[name] = best_model

    # Pick best model by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted_models[best_name]
    print(f"\n>>> Best model: {best_name} (ROC-AUC = {results[best_name]['roc_auc']:.4f})")

    # Save artifacts
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(list(X_train.columns), MODELS_DIR / "feature_columns.joblib")

    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # Save all trained models too, for comparison/reproducibility
    for name, model in fitted_models.items():
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

    plot_all_diagnostics(fitted_models, X_test, y_test, REPORTS_DIR / "figures")

    print(f"\nSaved best model to {MODELS_DIR / 'best_model.joblib'}")
    print(f"Saved metrics to {REPORTS_DIR / 'metrics.json'}")
    print(f"Saved plots to {REPORTS_DIR / 'figures'}")


if __name__ == "__main__":
    main()
