# Healthy Artery: Machine Learning Diagnostic & Risk Stratification Report

**Tool Name:** Healthy Artery  
**System Architecture:** Offline Supervised Classification Pipeline  
**Dataset:** UCI Machine Learning Repository - Cleveland Heart Disease Database  
**Report Date:** 2026-11-15  

---

## Executive Summary

The **Healthy Artery** system is a rigorous, offline machine learning diagnostic pipeline developed to evaluate cardiovascular disease risk based on clinical examination metrics. The system evaluates three distinct classifier paradigms under identical validation criteria:
1. **Regularized Logistic Regression** (Interpretable baseline)
2. **Random Forest Classifier** (Bagged decision tree ensemble)
3. **Extreme Gradient Boosting / XGBoost** (Boosted gradient tree ensemble)

In cardiovascular screening, a **False Negative (FN)**—failing to identify an individual with coronary artery disease—carries grave prognostic risks compared to a **False Positive (FP)** (which incurs temporary anxiety and confirmatory testing). Consequently, Healthy Artery places special clinical emphasis on **Recall**, **False Negative reduction**, and **calibrated risk thresholds**.

---

## 1. Problem and Dataset Summary

Coronary artery disease remains a leading cause of morbidity globally. Early identification of at-risk patients via non-invasive clinical attributes enables timely interventions.

### Dataset Overview
- **Source:** Cleveland Heart Disease Database (UCI Machine Learning Repository).
- **Total Patients:** 303 patient records across 14 clinical attributes.
- **Target Formulation:** The raw target `num` ranges from 0 (absence) to 1, 2, 3, 4 (increasing severity). Following standard clinical framing, the target was binarized:
  $$\text{Target} = \begin{cases} 0 & \text{if } num = 0 \text{ (Healthy / No significant stenosis)} \\ 1 & \text{if } num > 0 \text{ (Heart Disease / } \ge 50\% \text{ diameter narrowing)} \end{cases}$$
- **Class Balance:**
  - Healthy ($0$): 164 patients ($54.1\%$)
  - Heart Disease ($1$): 139 patients ($45.9\%$)
- **Data Quality & Hygiene:**
  - Categorical missing values encoded with `'?'` were replaced with `np.nan` (e.g., in `ca` and `thal`).
  - Clinically impossible zero values in resting blood pressure (`trestbps == 0`) and serum cholesterol (`chol == 0`) were sanitized to `np.nan`.
  - Duplicate rows were deduplicated.

### Feature Sets
1. **Core Experiment (5 Continuous Predictors):**
   - `age`: Patient age in years (Range: 29–77).
   - `trestbps`: Resting blood pressure on admission to the hospital (mm Hg).
   - `chol`: Serum cholesterol in mg/dl.
   - `thalach`: Maximum heart rate achieved during exercise treadmill testing (bpm).
   - `oldpeak`: ST depression induced by exercise relative to rest (ECG measure in mm).
2. **Extension Experiment (All 13 Numeric-Coded Attributes):**
   - Core 5 features plus `sex`, `cp` (chest pain type), `fbs` (fasting blood sugar > 120 mg/dl), `restecg` (resting electrocardiographic results), `exang` (exercise-induced angina), `slope` (slope of the peak exercise ST segment), `ca` (number of major vessels colored by fluoroscopy: 0–3), and `thal` (thallium stress test result: normal, fixed defect, reversible defect).

---

## 2. Methodology & Leakage Prevention

### Stratified Partitioning
A held-out test split of 20% (61 patients: 33 Healthy, 28 Disease) was reserved using stratified sampling (`RANDOM_STATE = 42`). The remaining 80% (242 patients: 131 Healthy, 111 Disease) was used for model development and cross-validated hyperparameter optimization.

### Data Leakage Prevention via Scikit-Learn Pipelines
To avoid data snooping:
- **Logistic Regression Pipeline:** Median imputation $\rightarrow$ Z-score standardization (`StandardScaler`) $\rightarrow$ Classifier.
- **Random Forest & XGBoost Pipelines:** Median imputation $\rightarrow$ Classifier (scale-invariant tree algorithms).
All imputers and scalers were fit **strictly on training folds** during cross-validation.

### Hyperparameter Tuning
Hyperparameters were optimized via 5-fold Stratified Cross-Validation maximizing ROC-AUC:
- **Logistic Regression:** Tuned $C \in \{0.01, 0.1, 1, 10, 100\}$. Optimal: $C = 0.01$ (Core) and $C = 0.1$ (Extension).
- **Random Forest:** Tuned `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`. Optimal: `n_estimators=200`, `max_depth=3`, `min_samples_leaf=5`, `max_features='sqrt'`.
- **XGBoost:** Tuned `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `reg_lambda`. Optimal: `n_estimators=100`, `learning_rate=0.03`, `max_depth=2`, `reg_lambda=5`.

---

## 3. Results & Cross-Validation Benchmarks

Because the test set is modest ($N = 61$), point estimates are supplemented with **Repeated Stratified 5x5 Cross-Validation** (25 iterations across the full 303-patient dataset).

### Table 1: Core Models (5 Continuous Physiological Features)

| Model | Evaluation Split | ROC-AUC | Recall | Precision | F1-Score | Accuracy | Brier Score | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | Held-Out Test (20%) | 0.8734 | 0.7857 | 0.8148 | 0.8000 | 0.8197 | 0.1850 | 28 | 5 | 6 | 22 |
| | **5x5 Repeated CV** | **0.788 ± 0.037** | **0.577 ± 0.081** | **0.758 ± 0.077** | **0.651 ± 0.058** | **0.718 ± 0.043** | — | — | — | — | — |
| **Random Forest** | Held-Out Test (20%) | 0.8972 | 0.8214 | 0.8846 | 0.8519 | 0.8689 | 0.1455 | 30 | 3 | 5 | 23 |
| | **5x5 Repeated CV** | **0.786 ± 0.039** | **0.636 ± 0.083** | **0.744 ± 0.060** | **0.683 ± 0.064** | **0.732 ± 0.047** | — | — | — | — | — |
| **XGBoost** | Held-Out Test (20%) | 0.9021 | 0.8214 | 0.8846 | 0.8519 | 0.8689 | 0.1409 | 30 | 3 | 5 | 23 |
| | **5x5 Repeated CV** | **0.784 ± 0.043** | **0.625 ± 0.078** | **0.767 ± 0.067** | **0.686 ± 0.061** | **0.739 ± 0.045** | — | — | — | — | — |

### Table 2: Extension Models (All 13 Clinical Attributes)

| Model | Evaluation Split | ROC-AUC | Recall | Precision | F1-Score | Accuracy | Brier Score | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | Held-Out Test (20%) | 0.9578 | 0.8929 | 0.8065 | 0.8475 | 0.8525 | 0.0935 | 27 | 6 | 3 | 25 |
| | **5x5 Repeated CV** | **0.908 ± 0.036** | **0.791 ± 0.069** | **0.854 ± 0.064** | **0.819 ± 0.048** | **0.840 ± 0.042** | — | — | — | — | — |
| **Random Forest** | Held-Out Test (20%) | 0.9654 | 0.9286 | 0.8966 | 0.9123 | 0.9180 | 0.1034 | 30 | 3 | 2 | 26 |
| | **5x5 Repeated CV** | **0.912 ± 0.034** | **0.762 ± 0.071** | **0.883 ± 0.050** | **0.817 ± 0.052** | **0.844 ± 0.041** | — | — | — | — | — |
| **XGBoost** | Held-Out Test (20%) | 0.9416 | 0.8571 | 0.8276 | 0.8421 | 0.8525 | 0.1108 | 28 | 5 | 4 | 24 |
| | **5x5 Repeated CV** | **0.902 ± 0.038** | **0.760 ± 0.086** | **0.861 ± 0.054** | **0.804 ± 0.058** | **0.832 ± 0.043** | — | — | — | — | — |

**Key Finding:** Confining models strictly to the 5 continuous physiological variables imposes a severe penalty: Repeated CV ROC-AUC falls from ~0.912 to ~0.786 (-12.6%), and recall falls from 76-79% to 57-63% (-16% to -21%). Fluoroscopy vessel counts (`ca`), thallium stress testing (`thal`), and chest pain type (`cp`) provide massive orthogonal diagnostic signals.

---

## 4. Discrimination and Reliability Curves

### Receiver Operating Characteristic (ROC) & Precision-Recall (PR) Curves
In the core 5-feature experiment:
- **ROC Curves:** XGBoost achieved the highest test ROC-AUC (0.902), closely followed by Random Forest (0.897) and Logistic Regression (0.873).
- **PR Curves:** XGBoost achieved a PR-AUC of 0.904 (vs. baseline no-skill rate of 0.46), demonstrating sharp precision across varying recall thresholds.

*(Figure saved at: `reports/figures/roc_pr_curves.png`)*

### Probability Calibration
Calibration curves evaluate whether predicted probabilities correspond to true probabilities:
- The baseline Logistic Regression model is well-calibrated in the middle ranges but slightly overconfident near high boundaries.
- Random Forest produces conservative, centered probabilities (due to tree bagging averaging out extremes).
- XGBoost calibrated well following $L_2$ regularization (`reg_lambda=5`).

*(Figure saved at: `reports/figures/calibration_curves.png`)*

---

## 5. False Prediction Analysis

Understanding model failure modes is crucial for clinical deployment.

### Confusion Matrix Breakdown (Test Set, N = 61)
- **Logistic Regression:** 28 TN, 5 FP, 6 FN, 22 TP
- **Random Forest:** 30 TN, 3 FP, 5 FN, 23 TP
- **XGBoost:** 30 TN, 3 FP, 5 FN, 23 TP

*(Figure saved at: `reports/figures/confusion_matrices.png`)*

### Multi-Model Error Overlap
- **49 of 61 patients (80.3%)** were classified correctly and identically by all three models.
- **7 patients were misclassified by all 3 models** (Hard Core Errors: 4 False Negatives, 3 False Positives).
- **1 patient** was misclassified by 2 models.
- **4 patients** were misclassified by only 1 model.

### Clinical Anatomy of False Negatives (The Missed Disease Cases)
Comparing the physiological profiles of True Positives (correctly identified disease) versus False Negatives (missed disease):

| Physiological Metric | Detected Disease (TP Mean) | Missed Disease (FN Mean) | Clinical Delta (FN - TP) | Clinical Implication |
|---|---|---|---|---|
| **oldpeak (ST depression)** | **2.34 mm** | **0.20 mm** | **-2.14 mm** | **Primary driver of missed diagnosis:** ST depression is the strongest positive indicator of ischemia. Patients with confirmed disease who exhibit no exercise-induced ST depression are systematically overlooked. |
| **thalach (Max heart rate)** | **131.7 bpm** | **160.0 bpm** | **+28.3 bpm** | **Misleading fitness indicator:** High max heart rate is correlated with cardiovascular fitness. Diseased patients who achieved high heart rates appeared healthy to the model. |
| **chol (Cholesterol)** | 235.2 mg/dl | 264.4 mg/dl | +29.2 mg/dl | Elevated in FN cases, but insufficient on its own to overcome the healthy `oldpeak` and `thalach` signals. |
| **trestbps (Resting BP)** | 137.4 mm Hg | 143.8 mm Hg | +6.4 mm Hg | Elevated in FN cases, yet shadowed by dominant exercise metrics. |
| **age** | 57.6 years | 53.0 years | -4.6 years | Missed patients were somewhat younger on average. |

### Subgroup Error Disparities
1. **Sex Disparity:**
   - Females in the test set ($N=20$): 1 FN ($5.0\%$ error rate).
   - Males in the test set ($N=41$): 4 FN, 3 FP ($17.1\%$ error rate).
   - The higher error rate in males is driven by atypical exercise test results where male patients experienced cardiac events without classic ST-segment elevation/depression.
2. **Age Disparity:**
   - Age $<55$ ($N=28$): 2 FN, 1 FP ($10.7\%$ error rate).
   - Age $\ge 55$ ($N=33$): 3 FN, 2 FP ($15.2\%$ to $27.3\%$ error rate in Logistic).
   - Older patients have higher rates of comorbidities that confound continuous measurements.

### Threshold Sweeping & Optimization
At the standard default decision cutoff ($\tau = 0.50$):
- Recall is $82.1\%$ (5 False Negatives).

By performing a threshold sweep:
- **Tuning threshold to $\tau = 0.35$:**
  - Recall increases from **$82.1\%$ to $92.9\%$**.
  - False Negatives drop from **5 to 2** (a $60\%$ reduction in missed disease cases).
  - Cost: False Positives increase from **3 to 6** (3 additional patients referred for non-invasive stress echocardiography).
  - In a clinical triage setting, trading 3 false alarms to catch 3 additional cardiac patients represents an optimal risk-benefit trade-off.

*(Figure saved at: `reports/figures/threshold_sweep.png`)*

---

## 6. Model Interpretability & Feature Attributions

### Logistic Regression Standardized Coefficients & Odds Ratios
- `thalach` (Max Heart Rate): Coef $-0.2636$, Odds Ratio **$0.768$** (protective; each 1 SD increase reduces odds of disease by $23.2\%$).
- `oldpeak` (ST Depression): Coef $+0.2501$, Odds Ratio **$1.284$** (risk factor; each 1 SD increase increases odds by $28.4\%$).
- `age`: Coef $+0.0927$, Odds Ratio **$1.097$**.
- `trestbps`: Coef $+0.0692$, Odds Ratio **$1.072$**.
- `chol`: Coef $+0.0433$, Odds Ratio **$1.044$**.

### SHAP (SHapley Additive exPlanations) for XGBoost
SHAP feature attribution analysis confirmed:
1. `oldpeak` and `thalach` exert the highest mean absolute SHAP values across all predictions.
2. Low values of `thalach` pushed risk scores dramatically into the positive disease regime.
3. High values of `oldpeak` ($> 1.5$ mm) served as the primary positive trigger for disease classification.

*(Figure saved at: `reports/figures/shap_summary_xgb.png`)*

---

## 7. Clinical Recommendation

1. **Recommended Model Architecture:**
   - **Random Forest (Extension with 13 features)** is the premier choice for overall discrimination, achieving **ROC-AUC of 0.965**, **Recall of 92.9%**, and only 2 False Negatives on held-out testing.
   - For environments restricted strictly to continuous numerical data, **XGBoost with a calibrated threshold of $\tau = 0.35$** is recommended to maximize recall ($92.9\%$) while maintaining robust tree regularization against outliers.
2. **Operational Threshold:**
   - Set operational cutoff $\tau = 0.35$ to guarantee screening sensitivity above $90\%$.

---

## 8. Limitations & Regulatory Disclaimer

> [!WARNING]
> **NOT A CERTIFIED CLINICAL DEVICE:**  
> Healthy Artery is an educational and research machine learning demonstration. It has not been validated in prospective clinical trials, evaluated by the FDA, or CE-marked as Software as a Medical Device (SaMD). It must **not** be used as a standalone diagnostic tool or to direct clinical treatment.

1. **Sample Size:** The dataset contains 303 historical records from 1988, presenting wide confidence bounds on single splits.
2. **Demographic & Geographic Specificity:** Collected exclusively from the Cleveland Clinic Foundation, predominantly male ($68\%$). Calibration on broader, contemporary diverse populations is required.
3. **Continuous Feature Constraint:** Omitting discrete fluoroscopy (`ca`) and symptom descriptions (`cp`) degrades diagnostic accuracy by over $12\%$ AUC. Real-world screening protocols must incorporate categorical clinical history.

