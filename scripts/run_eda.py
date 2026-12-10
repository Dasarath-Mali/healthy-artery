"""
Exploratory Data Analysis script for Healthy Artery.
Generates statistical summaries and saves visualizations to reports/figures/.
"""

import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.data import load_data
from src.config import TARGET, NUMERIC_FEATURES, COLUMNS

def main():
    os.makedirs("reports/figures", exist_ok=True)
    df = load_data()
    
    print("=== Healthy Artery: Dataset Overview ===")
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values per column:")
    print(df.isna().sum())
    
    print("\nSummary statistics:")
    print(df.describe().round(2))
    
    # Class balance
    counts = df[TARGET].value_counts()
    percentages = df[TARGET].value_counts(normalize=True) * 100
    print("\nClass balance:")
    for cls, cnt in counts.items():
        label = "Disease (1)" if cls == 1 else "Healthy (0)"
        print(f"  {label}: {cnt} ({percentages[cls]:.1f}%)")
        
    # 1. Class Balance Plot
    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET, data=df, palette=["#2ecc71", "#e74c3c"])
    plt.title("Healthy Artery: Class Balance (0 = Healthy, 1 = Heart Disease)")
    plt.xlabel("Heart Disease Status")
    plt.ylabel("Patient Count")
    plt.xticks([0, 1], ["Healthy", "Heart Disease"])
    for i, count in enumerate([counts[0], counts[1]]):
        plt.text(i, count / 2, f"{count} ({count/len(df)*100:.1f}%)", ha="center", color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/figures/class_balance.png", dpi=300)
    plt.close()
    
    # 2. Histograms of Numeric Features split by Target
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for idx, col in enumerate(NUMERIC_FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=axes[idx],
                     palette=["#2ecc71", "#e74c3c"], element="step", stat="density", common_norm=False)
        axes[idx].set_title(f"Distribution of {col} by Status")
        axes[idx].set_xlabel(col)
    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig("reports/figures/numeric_distributions.png", dpi=300)
    plt.close()
    
    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df[NUMERIC_FEATURES + [TARGET]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1, linewidths=0.5)
    plt.title("Healthy Artery: Correlation Heatmap (Continuous Features & Target)")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png", dpi=300)
    plt.close()
    
    # 4. Outlier Boxplots
    plt.figure(figsize=(12, 6))
    melted = pd.melt(df, id_vars=[TARGET], value_vars=NUMERIC_FEATURES)
    sns.boxplot(x="variable", y="value", hue=TARGET, data=melted, palette=["#2ecc71", "#e74c3c"])
    plt.title("Healthy Artery: Outlier Detection Boxplots by Status")
    plt.xlabel("Feature")
    plt.ylabel("Standardized Scale / Value")
    plt.tight_layout()
    plt.savefig("reports/figures/outlier_boxplots.png", dpi=300)
    plt.close()
    
    print("\nEDA completed. Plots saved to reports/figures/.")

if __name__ == "__main__":
    main()
