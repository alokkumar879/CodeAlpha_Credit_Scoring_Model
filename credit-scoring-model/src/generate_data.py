"""
generate_data.py
-----------------
Generates a realistic synthetic dataset for the Credit Scoring Model project.

Why synthetic data?
Public credit datasets (e.g. German Credit, LendingClub) are either too small,
licensed, or too large to ship in a GitHub repo. This script builds a
statistically realistic dataset with the same kind of features a real bank
would use, and injects a genuine (non-trivial) relationship between those
features and default risk so the downstream ML pipeline has something
meaningful to learn.

Run:
    python src/generate_data.py
Output:
    data/credit_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SAMPLES = 5000

def generate_dataset(n=N_SAMPLES, seed=RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n)

    # Income correlated loosely with age (career growth) + noise
    base_income = 20000 + (age - 21) * 800
    income = base_income + rng.normal(0, 12000, n)
    income = np.clip(income, 8000, None)

    employment_years = np.clip((age - 21) * rng.uniform(0.1, 0.9, n), 0, 40)

    # Existing debt as a ratio of income, with some households more leveraged
    debt_ratio = np.clip(rng.beta(2, 5, n) * 1.2, 0, 1.5)
    existing_debt = debt_ratio * income

    # Number of open credit lines / cards
    num_credit_lines = rng.poisson(3, n)

    # Payment history score: 0 (always late) - 100 (always on time)
    payment_history_score = np.clip(rng.normal(75, 20, n), 0, 100)

    # Number of late payments in last 24 months (inversely related to score)
    late_payments_24m = np.clip(
        rng.poisson(np.clip((100 - payment_history_score) / 12, 0.05, None)), 0, 20
    )

    # Credit utilization ratio (balance / credit limit)
    credit_utilization = np.clip(rng.beta(2, 3, n), 0, 1)

    # Length of credit history in years
    credit_history_length = np.clip(employment_years + rng.normal(2, 3, n), 0, 45)

    # Loan amount requested
    loan_amount = np.clip(rng.normal(15000, 9000, n), 500, None)

    # Loan term in months
    loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.15, 0.25, 0.3, 0.2, 0.1])

    # Home ownership: 0 = rent, 1 = mortgage, 2 = own
    home_ownership = rng.choice([0, 1, 2], size=n, p=[0.4, 0.4, 0.2])

    # Number of dependents
    dependents = rng.poisson(1, n)

    # Employment status: 0 = unemployed, 1 = part-time, 2 = full-time, 3 = self-employed
    employment_status = rng.choice([0, 1, 2, 3], size=n, p=[0.05, 0.15, 0.65, 0.15])

    # ---- Latent default risk score (ground truth signal, not shown to model) ----
    # Higher risk when: high debt ratio, poor payment history, high utilization,
    # low income, many late payments, unemployed, short credit history.
    z = (
        -4.2
        + 3.0 * debt_ratio
        - 0.030 * (payment_history_score - 75)
        + 2.2 * credit_utilization
        - 0.000015 * (income - 40000)
        + 0.18 * late_payments_24m
        - 0.02 * credit_history_length
        + 0.35 * (employment_status == 0).astype(int)
        + 0.10 * (employment_status == 1).astype(int)
        + 0.000018 * loan_amount
        + 0.10 * dependents
        - 0.25 * (home_ownership == 2).astype(int)
        + rng.normal(0, 0.6, n)  # irreducible noise
    )
    default_prob = 1 / (1 + np.exp(-z))
    defaulted = rng.binomial(1, default_prob)

    df = pd.DataFrame({
        "age": age,
        "annual_income": income.round(2),
        "employment_years": employment_years.round(1),
        "employment_status": employment_status,
        "existing_debt": existing_debt.round(2),
        "debt_to_income_ratio": debt_ratio.round(3),
        "num_credit_lines": num_credit_lines,
        "payment_history_score": payment_history_score.round(1),
        "late_payments_24m": late_payments_24m,
        "credit_utilization": credit_utilization.round(3),
        "credit_history_length": credit_history_length.round(1),
        "loan_amount": loan_amount.round(2),
        "loan_term_months": loan_term_months,
        "home_ownership": home_ownership,
        "dependents": dependents,
        "defaulted": defaulted,
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "credit_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(f"Default rate: {df['defaulted'].mean():.2%}")
