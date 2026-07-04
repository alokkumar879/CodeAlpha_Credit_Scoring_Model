"""
features.py
------------
Feature engineering for the Credit Scoring Model.

Turns raw financial fields into model-ready features:
- Derived ratios (income-to-loan, disposable income, utilization buckets)
- One-hot encoding for categorical fields
- Scaling for numeric fields (fit on train only, to avoid leakage)
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

CATEGORICAL_COLS = ["employment_status", "home_ownership"]

NUMERIC_COLS = [
    "age",
    "annual_income",
    "employment_years",
    "existing_debt",
    "debt_to_income_ratio",
    "num_credit_lines",
    "payment_history_score",
    "late_payments_24m",
    "credit_utilization",
    "credit_history_length",
    "loan_amount",
    "loan_term_months",
    "dependents",
    "income_to_loan_ratio",
    "disposable_income",
    "monthly_installment_est",
]

TARGET_COL = "defaulted"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features. Returns a new DataFrame (does not mutate input)."""
    df = df.copy()

    # How many times larger the loan is than the borrower's annual income
    df["income_to_loan_ratio"] = df["annual_income"] / df["loan_amount"].replace(0, 1)

    # Rough disposable income after existing debt obligations
    df["disposable_income"] = df["annual_income"] - df["existing_debt"]

    # Estimated monthly installment for the requested loan (simple, no interest)
    df["monthly_installment_est"] = df["loan_amount"] / df["loan_term_months"]

    return df


def encode_and_scale(df: pd.DataFrame, scaler: StandardScaler = None, fit: bool = True):
    """
    One-hot encode categoricals and standard-scale numeric columns.

    Parameters
    ----------
    df : DataFrame with engineered features (output of engineer_features)
    scaler : an existing fitted StandardScaler (for transforming test/new data)
    fit : if True, fits a new scaler on df[NUMERIC_COLS]; if False, uses the
          provided `scaler` to transform only.

    Returns
    -------
    X : processed feature DataFrame
    scaler : the fitted (or reused) StandardScaler
    """
    df = df.copy()

    df_cat = pd.get_dummies(df[CATEGORICAL_COLS].astype("category"), prefix=CATEGORICAL_COLS)

    if fit:
        scaler = StandardScaler()
        scaled_numeric = scaler.fit_transform(df[NUMERIC_COLS])
    else:
        scaled_numeric = scaler.transform(df[NUMERIC_COLS])

    df_num = pd.DataFrame(scaled_numeric, columns=NUMERIC_COLS, index=df.index)

    X = pd.concat([df_num, df_cat], axis=1)
    return X, scaler
