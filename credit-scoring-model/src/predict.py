"""
predict.py
----------
Load the saved best model and score a new applicant.

Usage (as a script, edit the `sample_applicant` dict below):
    python src/predict.py

Or import `score_applicant()` into your own code / the Streamlit app.
"""

from pathlib import Path

import joblib
import pandas as pd

from features import engineer_features, encode_and_scale

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.joblib")
    return model, scaler, feature_columns


def score_applicant(applicant: dict, model=None, scaler=None, feature_columns=None) -> dict:
    """
    applicant: dict with the raw fields (see sample below).
    Returns: {"default_probability": float, "predicted_class": int, "risk_band": str}
    """
    if model is None:
        model, scaler, feature_columns = load_artifacts()

    df = pd.DataFrame([applicant])
    df = engineer_features(df)
    X, _ = encode_and_scale(df, scaler=scaler, fit=False)

    # Align columns with training set (handles any missing one-hot categories)
    X = X.reindex(columns=feature_columns, fill_value=0)

    proba = model.predict_proba(X)[0, 1]
    pred = int(proba >= 0.5)

    if proba < 0.2:
        band = "Low Risk"
    elif proba < 0.5:
        band = "Medium Risk"
    else:
        band = "High Risk"

    return {
        "default_probability": round(float(proba), 4),
        "predicted_class": pred,
        "risk_band": band,
    }


if __name__ == "__main__":
    sample_applicant = {
        "age": 34,
        "annual_income": 55000,
        "employment_years": 8,
        "employment_status": 2,       # 0=unemployed,1=part-time,2=full-time,3=self-employed
        "existing_debt": 18000,
        "debt_to_income_ratio": 0.33,
        "num_credit_lines": 4,
        "payment_history_score": 82,
        "late_payments_24m": 1,
        "credit_utilization": 0.35,
        "credit_history_length": 10,
        "loan_amount": 12000,
        "loan_term_months": 36,
        "home_ownership": 1,           # 0=rent,1=mortgage,2=own
        "dependents": 1,
    }

    result = score_applicant(sample_applicant)
    print("Sample applicant risk assessment:")
    for k, v in result.items():
        print(f"  {k}: {v}")
