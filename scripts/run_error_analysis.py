"""
Run comprehensive false prediction analysis for Healthy Artery.
Generates all figures and detailed diagnostic insights.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from src.config import NUMERIC_FEATURES, TARGET
from src.data import load_data
from src.preprocess import split
from src.errors import (
    plot_confusion_matrices, collect_errors, analyze_overlap,
    threshold_sweep, profile_errors, plot_calibration, analyze_subgroups
)

def run():
    os.makedirs("reports/figures", exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split(df, NUMERIC_FEATURES)
    
    models = {
        name: joblib.load(f"models/{name}.joblib")
        for name in ["logistic", "random_forest", "xgboost"]
    }
    
    print("\n--- 1. Plotting Confusion Matrices ---")
    plot_confusion_matrices(models, X_test, y_test)
    
    print("\n--- 2. Error Collection & Overlap Analysis ---")
    err_df = collect_errors(models, df, NUMERIC_FEATURES, X_test, y_test)
    summary, err_df = analyze_overlap(err_df, list(models.keys()))
    for k, v in summary.items():
        print(f"  {k}: {v}")
        
    print("\n--- 3. Threshold Sweep Analysis ---")
    sweep_df = threshold_sweep(models, X_test, y_test)
    for name in models.keys():
        m_sweep = sweep_df[sweep_df["model"] == name]
        rec90 = m_sweep[m_sweep["recall"] >= 0.90].iloc[0]
        rec50 = m_sweep[m_sweep["threshold"] == 0.50].iloc[0]
        print(f"Model {name}:")
        print(f"  At threshold 0.50: Recall={rec50['recall']:.2f}, Precision={rec50['precision']:.2f}, FN={rec50['FN']}, FP={rec50['FP']}")
        print(f"  At threshold {rec90['threshold']:.2f} (>=90% Recall): Recall={rec90['recall']:.2f}, Precision={rec90['precision']:.2f}, FN={rec90['FN']}, FP={rec90['FP']}")
        
    print("\n--- 4. Clinical Feature Profiling (FN vs TP) ---")
    for name in models.keys():
        print(f"\nProfile for {name}:")
        prof = profile_errors(err_df, name, NUMERIC_FEATURES)
        print(prof.round(2))
        
    print("\n--- 5. Calibration Curve Plotting ---")
    plot_calibration(models, X_test, y_test)
    
    print("\n--- 6. Subgroup Disparity Analysis ---")
    for name in models.keys():
        print(f"\nSubgroup rates for {name}:")
        sub_df = analyze_subgroups(err_df, name)
        print(sub_df.round(3))
        
    print("\n--- 7. SHAP Explanations (Tree Models) & Coefficients ---")
    # Logistic coefficients
    log_model = models["logistic"].named_steps["clf"]
    scaler = models["logistic"].named_steps["scale"]
    coefs = pd.Series(log_model.coef_[0], index=NUMERIC_FEATURES).sort_values()
    print("\nLogistic Regression Standardized Coefficients:")
    print(coefs.round(4))
    
    # Logistic Odds Ratios
    odds_ratios = np.exp(coefs)
    print("\nLogistic Regression Odds Ratios:")
    print(odds_ratios.round(4))
    
    # SHAP for XGBoost
    xgb_pipe = models["xgboost"]
    imputer = xgb_pipe.named_steps["impute"]
    clf = xgb_pipe.named_steps["clf"]
    X_test_imputed = imputer.transform(X_test)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_imputed)
    
    plt.figure(figsize=(9, 5))
    shap.summary_plot(shap_values, X_test, feature_names=NUMERIC_FEATURES, show=False)
    plt.title("Healthy Artery: SHAP Feature Importance (XGBoost)")
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary_xgb.png", dpi=300)
    plt.close()
    print("Saved reports/figures/shap_summary_xgb.png")
    
    # Save test error dataframe for reference
    err_df.to_csv("reports/test_errors.csv", index=False)
    print("Saved reports/test_errors.csv")

if __name__ == "__main__":
    run()

