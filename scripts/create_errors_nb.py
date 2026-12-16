"""
Generate 03_errors.ipynb for Healthy Artery.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("""# Healthy Artery - 03. False Prediction Analysis & Interpretability

This notebook executes an exhaustive error analysis for **Healthy Artery**:
1. **Confusion Matrices:** Identifying False Negatives (FN) and False Positives (FP).
2. **Error Collection:** Extracting misclassified patient rows.
3. **Overlap:** Identifying hard-to-classify patients shared across models.
4. **Threshold Sweeping:** Adjusting decision boundaries to minimize dangerous False Negatives.
5. **Clinical Profiling:** Comparing physiological profiles of FN cases vs detected disease cases.
6. **Interpretability:** Feature importance, Logistic coefficients, and SHAP explanations.
7. **Calibration:** Assessing confidence reliability.
8. **Subgroup Analysis:** Evaluating disparities across sex and age groups.
"""),
    nbf.v4.new_code_cell("""import os
import sys
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

from src.config import NUMERIC_FEATURES, ALL_NUMERIC_FEATURES, TARGET
from src.data import load_data
from src.preprocess import split
from src.errors import (
    plot_confusion_matrices, collect_errors, analyze_overlap,
    threshold_sweep, profile_errors, plot_calibration, analyze_subgroups
)

sns.set_theme(style="whitegrid")
os.makedirs("../reports/figures", exist_ok=True)
"""),
    nbf.v4.new_markdown_cell("""## 1. Load Data & Saved Models"""),
    nbf.v4.new_code_cell("""df = load_data("../data/raw/processed.cleveland.data")
X_train, X_test, y_train, y_test = split(df, NUMERIC_FEATURES)

models = {
    name: joblib.load(f"../models/{name}.joblib")
    for name in ["logistic", "random_forest", "xgboost"]
}
print("Loaded models:", list(models.keys()))
"""),
    nbf.v4.new_markdown_cell("""## 2. Confusion Matrices"""),
    nbf.v4.new_code_cell("""plot_confusion_matrices(models, X_test, y_test, output_dir="../reports/figures")
"""),
    nbf.v4.new_markdown_cell("""## 3. Detailed Error Collection & Model Overlap"""),
    nbf.v4.new_code_cell("""err_df = collect_errors(models, df, NUMERIC_FEATURES, X_test, y_test)
summary, err_df = analyze_overlap(err_df, list(models.keys()))
print("Error Overlap Summary:")
for k, v in summary.items():
    print(f"  {k}: {v}")

misclassified = err_df[err_df["error_count"] > 0]
print(f"Total misclassified patients: {len(misclassified)}")
misclassified[["actual", "age", "trestbps", "chol", "thalach", "oldpeak", 
               "logistic_err", "random_forest_err", "xgboost_err", "error_count"]]
"""),
    nbf.v4.new_markdown_cell("""## 4. Threshold Sweep: Prioritizing Recall"""),
    nbf.v4.new_code_cell("""sweep_df = threshold_sweep(models, X_test, y_test, output_dir="../reports/figures")

# Identify threshold achieving >= 90% recall
print("Models achieving >= 90% recall:")
high_recall = sweep_df[sweep_df["recall"] >= 0.90].sort_values(by=["model", "threshold"], ascending=[True, False])
print(high_recall.groupby("model").first()[["threshold", "recall", "precision", "FN", "FP"]])
"""),
    nbf.v4.new_markdown_cell("""## 5. Clinical Feature Profiling (FN vs TP)"""),
    nbf.v4.new_code_cell("""for name in models.keys():
    print(f"\n--- Physiological Profile for {name.title()} ---")
    prof = profile_errors(err_df, name, NUMERIC_FEATURES)
    print(prof.round(2))
"""),
    nbf.v4.new_markdown_cell("""## 6. Calibration Analysis"""),
    nbf.v4.new_code_cell("""plot_calibration(models, X_test, y_test, output_dir="../reports/figures")
"""),
    nbf.v4.new_markdown_cell("""## 7. Subgroup Disparity Analysis (Sex and Age)"""),
    nbf.v4.new_code_cell("""for name in models.keys():
    print(f"\n--- Subgroup Performance: {name.title()} ---")
    sub_df = analyze_subgroups(err_df, name)
    print(sub_df.round(3))
"""),
    nbf.v4.new_markdown_cell("""## 8. SHAP & Model Explanations"""),
    nbf.v4.new_code_cell("""# SHAP analysis on XGBoost
xgb_pipe = models["xgboost"]
imputer = xgb_pipe.named_steps["impute"]
clf = xgb_pipe.named_steps["clf"]

X_test_imputed = imputer.transform(X_test)
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test_imputed)

plt.figure(figsize=(8, 5))
shap.summary_plot(shap_values, X_test, feature_names=NUMERIC_FEATURES, show=False)
plt.title("Healthy Artery: SHAP Summary (XGBoost)")
plt.tight_layout()
plt.savefig("../reports/figures/shap_summary_xgb.png", dpi=300)
plt.show()
""")
]

nb.cells = cells

with open("notebooks/03_errors.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Created notebooks/03_errors.ipynb")

