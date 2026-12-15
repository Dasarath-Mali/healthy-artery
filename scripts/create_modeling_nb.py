"""
Generate 02_modeling.ipynb for Healthy Artery.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("""# Healthy Artery - 02. Model Training and Comparison

This notebook trains, tunes, and compares three machine learning classifiers for **Healthy Artery**:
1. **Logistic Regression** (Regularized linear baseline)
2. **Random Forest** (Ensemble of decision trees)
3. **XGBoost** (Gradient boosted decision trees)

All models are trained with identical random seeds, stratified train/test splits, and 5-fold cross-validation.
"""),
    nbf.v4.new_code_cell("""import os
import sys
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import pandas as pd
import joblib

from src.config import NUMERIC_FEATURES, ALL_NUMERIC_FEATURES, TARGET
from src.data import load_data
from src.preprocess import split
from src.models import logistic, random_forest, xgboost
from src.train import tune, save_model
from src.evaluate import evaluate, compare, repeated_cv_evaluate
"""),
    nbf.v4.new_markdown_cell("""## 1. Load Data and Split"""),
    nbf.v4.new_code_cell("""df = load_data("../data/raw/processed.cleveland.data")
X_train, X_test, y_train, y_test = split(df, NUMERIC_FEATURES)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
print("Features:", NUMERIC_FEATURES)
"""),
    nbf.v4.new_markdown_cell("""## 2. Train and Tune Models via GridSearchCV"""),
    nbf.v4.new_code_cell("""models_to_train = {
    "logistic": logistic(),
    "random_forest": random_forest(),
    "xgboost": xgboost()
}

fitted_models = {}
for name, (pipe, grid) in models_to_train.items():
    print(f"Tuning {name}...")
    search = tune(pipe, grid, X_train, y_train, scoring="roc_auc")
    print(f"  Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"  Best Params: {search.best_params_}")
    fitted_models[name] = search.best_estimator_
    save_model(search.best_estimator_, name, folder="../models")
"""),
    nbf.v4.new_markdown_cell("""## 3. Held-Out Test Set Performance"""),
    nbf.v4.new_code_cell("""test_comparison = compare(fitted_models, X_test, y_test)
test_comparison.round(4)
"""),
    nbf.v4.new_markdown_cell("""## 4. Repeated Stratified 5x5 Cross-Validation (Full Dataset)"""),
    nbf.v4.new_code_cell("""X_full, y_full = df[NUMERIC_FEATURES], df[TARGET]
cv_comparison = repeated_cv_evaluate(fitted_models, X_full, y_full)
cv_comparison[["roc_auc", "recall", "precision", "f1", "accuracy", "pr_auc"]]
""")
]

nb.cells = cells

with open("notebooks/02_modeling.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Created notebooks/02_modeling.ipynb")

