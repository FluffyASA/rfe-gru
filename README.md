# GRU + Ensemble Fusion for Diabetes Prediction

A machine learning project that predicts diabetes onset using the **PIMA Indians Diabetes Dataset**. It combines a **GRU (Gated Recurrent Unit) neural network** with a traditional **ensemble of classifiers** (Random Forest, HistGradientBoosting, XGBoost), fusing their predictions for improved accuracy.

---

## Overview

This project explores a hybrid deep learning + ensemble approach to binary classification on tabular medical data. Each feature is treated as a timestep and fed into a GRU model with a self-attention mechanism, while a parallel ensemble model runs on the same preprocessed features. The final prediction is a weighted fusion of both.

---

## Dataset

**PIMA Indians Diabetes Dataset** (`diabetes.csv`)

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | 1 = Diabetic, 0 = Non-diabetic (target) |

---

## Pipeline

```
Raw Data
   │
   ├─ Replace biologically impossible zeros with NaN
   ├─ Train/Test Split (80/20, stratified)
   ├─ Outlier capping (IQR-based)
   ├─ Class-median imputation
   ├─ Yeo-Johnson Power Transform (reduce skewness)
   ├─ RobustScaler normalization
   ├─ SMOTE oversampling (balance classes)
   ├─ RFE feature selection (top 4 features via Random Forest)
   └─ Feature engineering (interaction terms)
          │
          ├──► Ensemble (RF + HGB + XGB) ──────────────┐
          └──► GRU + Self-Attention ───────────────────► Weighted Fusion ──► Prediction
```

---

## Model Architecture

### Ensemble
A weighted blend of three classifiers:
- **Random Forest** (2500 trees) — weight 0.30
- **HistGradientBoosting** (1500 iterations) — weight 0.30
- **XGBoost** (800 estimators) — weight 0.40

Trained using 10-fold Stratified K-Fold cross-validation; the best fold is selected for final evaluation.

### GRU with Self-Attention
- Input reshaped to `(samples, n_features, 1)` — each feature treated as a timestep
- Two stacked GRU layers (128 → 64 units) with dropout
- Self-attention layer to weight important features
- Fully connected head (64 → 32 → 1) with batch normalization and dropout
- Trained with early stopping and learning rate reduction on plateau

### Fusion
Final prediction = `α × ensemble_prob + (1 - α) × gru_prob`

The optimal `α` and decision threshold are tuned on the validation set.

---

## Baseline Models Compared

| Model | Description |
|---|---|
| LR | Logistic Regression |
| RF | Random Forest |
| HGB | HistGradientBoosting |
| XGB | XGBoost |
| KNN | K-Nearest Neighbors |
| NB | Gaussian Naive Bayes |

---

## Requirements

```
tensorflow
scikit-learn
imbalanced-learn
xgboost
numpy
pandas
matplotlib
seaborn
```

Install all dependencies:

```bash
pip install tensorflow scikit-learn imbalanced-learn xgboost numpy pandas matplotlib seaborn
```

---

## Usage

This notebook was originally developed in **Google Colab**. To run it:

1. Upload `diabetes.csv` when prompted (the notebook uses `google.colab.files.upload()`)
2. Run all cells in order

To run locally (outside Colab), replace the file upload cell with:

```python
path = 'diabetes.csv'  # place the CSV in the same directory
```

---

## Results

The **GRU + Ensemble Fused model** outperforms all individual baselines across accuracy, F1, recall, precision, and AUC. ROC curves and confusion matrices for all models are plotted at the end of the notebook.

---

## Project Structure

```
rfe-gru/
├── grumodelefinal.ipynb   # Main notebook
├── diabetes.csv           # Dataset (not included — download separately)
└── README.md
```

> **Dataset source:** [Kaggle — PIMA Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

---

## Author

**FluffyASA**
