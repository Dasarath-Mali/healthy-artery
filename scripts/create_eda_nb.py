"""
Generate 01_eda.ipynb for Healthy Artery.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("""# Healthy Artery - 01. Exploratory Data Analysis (EDA)

This notebook explores the UCI Cleveland Heart Disease dataset for the **Healthy Artery** diagnostic system.

### Objectives:
1. Load cleaned data and examine structural properties.
2. Check class balance between Healthy (0) and Heart Disease (1).
3. Analyze numeric feature distributions and outliers.
4. Calculate correlations between continuous indicators and disease status.
5. Export figures to `reports/figures/`.
"""),
    nbf.v4.new_code_cell("""import os
import sys
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data import load_data
from src.config import TARGET, NUMERIC_FEATURES, ALL_NUMERIC_FEATURES

sns.set_theme(style="whitegrid")
os.makedirs("../reports/figures", exist_ok=True)
"""),
    nbf.v4.new_code_cell("""df = load_data("../data/raw/processed.cleveland.data")
print("Dataset Shape:", df.shape)
df.head()
"""),
    nbf.v4.new_markdown_cell("""## 1. Missing Values and Descriptive Statistics"""),
    nbf.v4.new_code_cell("""print("Missing Values:")
print(df.isna().sum())
df.describe().round(2)
"""),
    nbf.v4.new_markdown_cell("""## 2. Class Balance"""),
    nbf.v4.new_code_cell("""counts = df[TARGET].value_counts()
print(counts)
print(f"Disease prevalence: {counts[1] / len(df) * 100:.2f}%")

plt.figure(figsize=(6, 4))
sns.countplot(x=TARGET, data=df, hue=TARGET, palette=["#2ecc71", "#e74c3c"], legend=False)
plt.title("Healthy Artery: Class Balance")
plt.xlabel("Status (0 = Healthy, 1 = Heart Disease)")
plt.ylabel("Patient Count")
plt.savefig("../reports/figures/class_balance.png", dpi=300)
plt.show()
"""),
    nbf.v4.new_markdown_cell("""## 3. Feature Differences Between Healthy and Disease Groups"""),
    nbf.v4.new_code_cell("""mean_comparison = df.groupby(TARGET)[NUMERIC_FEATURES].mean().T
mean_comparison.columns = ["Healthy (0)", "Disease (1)"]
mean_comparison["Absolute Diff"] = (mean_comparison["Disease (1)"] - mean_comparison["Healthy (0)"]).abs()
mean_comparison["% Relative Diff"] = ((mean_comparison["Disease (1)"] - mean_comparison["Healthy (0)"]) / mean_comparison["Healthy (0)"]) * 100
mean_comparison.sort_values(by="% Relative Diff", ascending=False)
"""),
    nbf.v4.new_markdown_cell("""## 4. Distributions of Continuous Physiological Indicators"""),
    nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()

for idx, col in enumerate(NUMERIC_FEATURES):
    sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=axes[idx],
                 palette=["#2ecc71", "#e74c3c"], element="step", stat="density", common_norm=False)
    axes[idx].set_title(f"Distribution of {col}")

fig.delaxes(axes[5])
plt.tight_layout()
plt.savefig("../reports/figures/numeric_distributions.png", dpi=300)
plt.show()
"""),
    nbf.v4.new_markdown_cell("""## 5. Correlation Analysis"""),
    nbf.v4.new_code_cell("""plt.figure(figsize=(8, 6))
corr = df[NUMERIC_FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Correlation Matrix: Continuous Predictors & Disease")
plt.savefig("../reports/figures/correlation_heatmap.png", dpi=300)
plt.show()
"""),
    nbf.v4.new_markdown_cell("""## 6. Outlier Analysis with Boxplots"""),
    nbf.v4.new_code_cell("""plt.figure(figsize=(12, 6))
melted = pd.melt(df, id_vars=[TARGET], value_vars=NUMERIC_FEATURES)
sns.boxplot(x="variable", y="value", hue=TARGET, data=melted, palette=["#2ecc71", "#e74c3c"])
plt.title("Outlier Identification Across Numeric Features")
plt.savefig("../reports/figures/outlier_boxplots.png", dpi=300)
plt.show()
""")
]

nb.cells = cells

with open("notebooks/01_eda.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Created notebooks/01_eda.ipynb")

