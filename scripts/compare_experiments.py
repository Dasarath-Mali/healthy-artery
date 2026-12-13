"""
Compare Core (5 features) vs Extension (13 features) models for Healthy Artery.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import NUMERIC_FEATURES, ALL_NUMERIC_FEATURES, TARGET
from src.data import load_data
from src.preprocess import split
from src.evaluate import evaluate, repeated_cv_evaluate

def compare_all():
    os.makedirs("reports/figures", exist_ok=True)
    df = load_data()
    
    # 1. Core models
    _, X_test_core, _, y_test_core = split(df, NUMERIC_FEATURES)
    core_models = {
        name: joblib.load(f"models/{name}.joblib")
        for name in ["logistic", "random_forest", "xgboost"]
    }
    
    # 2. Extension models
    _, X_test_ext, _, y_test_ext = split(df, ALL_NUMERIC_FEATURES)
    ext_models = {
        name: joblib.load(f"models/ext_{name}.joblib")
        for name in ["logistic", "random_forest", "xgboost"]
    }
    
    rows = []
    for name in ["logistic", "random_forest", "xgboost"]:
        eval_core = evaluate(core_models[name], X_test_core, y_test_core)
        eval_ext = evaluate(ext_models[name], X_test_ext, y_test_ext)
        
        rows.append({
            "model": name,
            "setting": "Core (5 numeric)",
            **eval_core
        })
        rows.append({
            "model": name,
            "setting": "Extension (13 features)",
            **eval_ext
        })
        
    comp_df = pd.DataFrame(rows)
    print("\n--- Core vs Extension Held-Out Test Set Comparison ---")
    cols = ["model", "setting", "roc_auc", "recall", "precision", "f1", "accuracy", "brier", "FN", "FP"]
    print(comp_df[cols].round(4).to_string(index=False))
    
    # Repeated CV for both
    print("\n--- Repeated 5x5 CV: Core vs Extension ---")
    cv_core = repeated_cv_evaluate(core_models, df[NUMERIC_FEATURES], df[TARGET])
    cv_ext = repeated_cv_evaluate(ext_models, df[ALL_NUMERIC_FEATURES], df[TARGET])
    
    cv_core["Setting"] = "Core (5 features)"
    cv_ext["Setting"] = "Extension (13 features)"
    combined_cv = pd.concat([cv_core, cv_ext])
    print(combined_cv[["Setting", "roc_auc", "recall", "precision", "f1", "accuracy"]].to_string())
    
    # Plot comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    metrics_to_plot = ["roc_auc", "recall"]
    
    for ax, metric in zip(axes, metrics_to_plot):
        data = []
        labels = ["Logistic", "Random Forest", "XGBoost"]
        for m in ["logistic", "random_forest", "xgboost"]:
            c_val = comp_df[(comp_df["model"] == m) & (comp_df["setting"] == "Core (5 numeric)")][metric].values[0]
            e_val = comp_df[(comp_df["model"] == m) & (comp_df["setting"] == "Extension (13 features)")][metric].values[0]
            data.append((c_val, e_val))
            
        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width/2, [d[0] for d in data], width, label="Core (5 continuous)", color="#3498db")
        ax.bar(x + width/2, [d[1] for d in data], width, label="Extension (All 13)", color="#e67e22")
        ax.set_title(f"Comparison: {metric.upper().replace('_', '-')}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    path = "reports/figures/core_vs_extension.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

if __name__ == "__main__":
    compare_all()

