"""
eda.py
------
Quick exploratory data analysis: class balance, correlations, and
distributions of key financial features split by default status.

Run:
    python src/eda.py
Output:
    reports/figures/eda_*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
OUT_DIR = ROOT / "reports" / "figures"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # Class balance
    plt.figure(figsize=(5, 4))
    df["defaulted"].value_counts().sort_index().plot(
        kind="bar", color=["#2c7fb8", "#d7191c"]
    )
    plt.xticks([0, 1], ["No Default", "Default"], rotation=0)
    plt.ylabel("Count")
    plt.title("Class Balance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_class_balance.png", dpi=150)
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close()

    # Key feature distributions split by default status
    key_features = ["debt_to_income_ratio", "payment_history_score",
                     "credit_utilization", "annual_income"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feat in zip(axes.flat, key_features):
        sns.kdeplot(data=df, x=feat, hue="defaulted", fill=True, alpha=0.4, ax=ax,
                    common_norm=False)
        ax.set_title(feat)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_feature_distributions.png", dpi=150)
    plt.close()

    print(f"EDA plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
