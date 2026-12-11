"""
Plot ROC and Precision-Recall curves for Healthy Artery.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc

from src.config import NUMERIC_FEATURES
from src.data import load_data
from src.preprocess import split

def plot():
    os.makedirs("reports/figures", exist_ok=True)
    df = load_data()
    _, X_test, _, y_test = split(df, NUMERIC_FEATURES)
    
    models = {
        name: joblib.load(f"models/{name}.joblib")
        for name in ["logistic", "random_forest", "xgboost"]
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # 1. ROC Curve
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f"{name.replace('_', ' ').title()} (AUC = {roc_auc:.3f})")
        
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (0.50)")
    axes[0].set_title("Healthy Artery: Receiver Operating Characteristic (ROC)")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curve
    baseline_pr = y_test.sum() / len(y_test)
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{name.replace('_', ' ').title()} (PR-AUC = {pr_auc:.3f})")
        
    axes[1].axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"No Skill Baseline ({baseline_pr:.2f})")
    axes[1].set_title("Healthy Artery: Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = "reports/figures/roc_pr_curves.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

if __name__ == "__main__":
    plot()

