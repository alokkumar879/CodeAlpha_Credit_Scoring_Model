"""
app.py
------
Streamlit demo app for the Credit Scoring Model.

Run locally:
    streamlit run app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from predict import load_artifacts, score_applicant  # noqa: E402

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Credit Scoring Model", page_icon="💳", layout="wide")

st.title("💳 Credit Scoring Model")
st.caption("Predicting individual creditworthiness from financial history — Logistic Regression / Decision Tree / Random Forest")

tab1, tab2 = st.tabs(["🔍 Score an Applicant", "📊 Model Performance"])

with tab1:
    st.subheader("Applicant Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 21, 70, 34)
        annual_income = st.number_input("Annual Income ($)", 8000, 300000, 55000, step=1000)
        employment_years = st.slider("Years Employed", 0.0, 40.0, 8.0)
        employment_status = st.selectbox(
            "Employment Status",
            options=[0, 1, 2, 3],
            format_func=lambda x: {0: "Unemployed", 1: "Part-time", 2: "Full-time", 3: "Self-employed"}[x],
            index=2,
        )
        dependents = st.slider("Number of Dependents", 0, 6, 1)

    with col2:
        existing_debt = st.number_input("Existing Debt ($)", 0, 300000, 18000, step=500)
        debt_to_income_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.5, 0.33)
        num_credit_lines = st.slider("Number of Open Credit Lines", 0, 15, 4)
        payment_history_score = st.slider("Payment History Score (0-100)", 0, 100, 82)
        late_payments_24m = st.slider("Late Payments (last 24 months)", 0, 20, 1)

    with col3:
        credit_utilization = st.slider("Credit Utilization Ratio", 0.0, 1.0, 0.35)
        credit_history_length = st.slider("Credit History Length (years)", 0.0, 45.0, 10.0)
        loan_amount = st.number_input("Loan Amount Requested ($)", 500, 200000, 12000, step=500)
        loan_term_months = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60], index=2)
        home_ownership = st.selectbox(
            "Home Ownership",
            options=[0, 1, 2],
            format_func=lambda x: {0: "Rent", 1: "Mortgage", 2: "Own"}[x],
            index=1,
        )

    if st.button("Assess Credit Risk", type="primary"):
        applicant = {
            "age": age,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "employment_status": employment_status,
            "existing_debt": existing_debt,
            "debt_to_income_ratio": debt_to_income_ratio,
            "num_credit_lines": num_credit_lines,
            "payment_history_score": payment_history_score,
            "late_payments_24m": late_payments_24m,
            "credit_utilization": credit_utilization,
            "credit_history_length": credit_history_length,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "home_ownership": home_ownership,
            "dependents": dependents,
        }

        try:
            model, scaler, feature_columns = load_artifacts()
            result = score_applicant(applicant, model, scaler, feature_columns)

            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("Default Probability", f"{result['default_probability']:.1%}")
            c2.metric("Prediction", "Default" if result["predicted_class"] == 1 else "No Default")

            band_color = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
            c3.metric("Risk Band", f"{band_color[result['risk_band']]} {result['risk_band']}")

            st.progress(min(result["default_probability"], 1.0))

        except FileNotFoundError:
            st.error("Model artifacts not found. Please run `python src/train.py` first to train and save the model.")

with tab2:
    st.subheader("Model Comparison")

    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics_data = json.load(f)

        st.info(f"Best model selected: **{metrics_data['best_model']}** (by ROC-AUC)")

        results_df = pd.DataFrame(metrics_data["results"]).T
        results_df.index.name = "model"
        st.dataframe(results_df.style.highlight_max(axis=0, color="#d4f7dc"), use_container_width=True)

        fig_dir = ROOT / "reports" / "figures"
        colA, colB = st.columns(2)
        if (fig_dir / "roc_curves.png").exists():
            colA.image(str(fig_dir / "roc_curves.png"), caption="ROC Curve Comparison")
        if (fig_dir / "confusion_matrices.png").exists():
            colB.image(str(fig_dir / "confusion_matrices.png"), caption="Confusion Matrices")

        if (fig_dir / "feature_importance_random_forest.png").exists():
            st.image(str(fig_dir / "feature_importance_random_forest.png"), caption="Feature Importance — Random Forest")
    else:
        st.warning("No metrics found. Run `python src/train.py` first.")

st.divider()
st.caption("Built as part of an internship assignment — Credit Scoring Model using classification algorithms (Logistic Regression, Decision Tree, Random Forest).")
