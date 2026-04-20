# 🧠 Stroke Prediction — Machine Learning Classification

A comprehensive machine learning pipeline for predicting stroke risk using clinical patient data. The project covers the full workflow from exploratory data analysis and outlier handling to class imbalance correction with SMOTE, multi-model training, hyperparameter tuning, and final model selection.

**Dataset:** [Stroke Prediction Dataset — Kaggle (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset/data)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [Key Findings](#key-findings)

---

## Project Overview

This project applies supervised classification to identify patients at risk of stroke. Because the target variable is severely imbalanced (~4.8% positive class), ROC-AUC Score was chosen as the primary evaluation metric over Accuracy. Eight models were trained and tuned, with **Tuned Logistic Regression** achieving the best ROC-AUC of **0.8418**.

---

## Dataset

| Property | Value |
|---|---|
| Observations | 5,110 |
| Features | 11 (after dropping `id`) |
| Target | `stroke` (binary: 0 / 1) |
| Missing Values | 201 in `bmi` (~3.9%) |
| Class Imbalance | ~95.2% non-stroke / 4.8% stroke |

**Features:**

| Feature | Type | Description |
|---|---|---|
| `gender` | Categorical | Male, Female, Other |
| `age` | Numeric | Patient age |
| `hypertension` | Binary | 0 = No, 1 = Yes |
| `heart_disease` | Binary | 0 = No, 1 = Yes |
| `ever_married` | Categorical | Yes / No |
| `work_type` | Categorical | Private, Self-employed, Govt, Children, Never worked |
| `Residence_type` | Categorical | Urban / Rural |
| `avg_glucose_level` | Numeric | Average blood glucose (mg/dL) |
| `bmi` | Numeric | Body Mass Index |
| `smoking_status` | Categorical | Formerly smoked, Never smoked, Smokes, Unknown |

---

## Requirements

```
Python >= 3.8
```

### Libraries

```
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
imbalanced-learn
xgboost
statsmodels
kagglehub
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/stroke-prediction.git
   cd stroke-prediction
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate       # macOS/Linux
   venv\Scripts\activate          # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook**
   ```bash
   jupyter notebook Stroke_Prediction.ipynb
   ```

> The dataset is downloaded automatically via `kagglehub`. You will need a Kaggle account and `~/.kaggle/kaggle.json` credentials configured.

---

## Project Structure

```
stroke-prediction/
│
├── Stroke_Prediction.ipynb   # Main analysis notebook
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis
- Distribution analysis for `age`, `bmi`, and `avg_glucose_level`
- Categorical variable counts (work type, smoking status, gender)
- Correlation matrix (heatmap)
- Stroke rate breakdowns by gender, hypertension, heart disease, and residence type

### 2. Preprocessing
- **Missing values:** `bmi` median imputation (chosen over KNN due to right-skewed distribution and outlier sensitivity)
- **Encoding:** One-hot encoding for all categorical features; redundant dummy columns dropped to avoid multicollinearity
- **Outlier handling:** IQR-based flagging combined with clinical domain bounds (`bmi`: 10–60, `avg_glucose_level`: 40–500); BMI values above 60 winsorized to the domain ceiling

### 3. Modeling Pipeline
```
Train/Test Split (80/20, stratified)
        ↓
StandardScaler (fit on train, transform both)
        ↓
SMOTE (applied to training set only)
        ↓
Model Training + GridSearchCV (5- or 10-fold CV, scored by ROC-AUC)
```

### 4. Models Trained

| Model | Tuned? |
|---|---|
| Logistic Regression | ✅ |
| K-Nearest Neighbors (KNN) | ✅ |
| Support Vector Machine (SVM) | ✅ |
| Decision Tree (CART) | ✅ |
| Random Forest | ✅ |
| Gradient Boosting Machine (GBM) | ✅ |
| XGBoost | ✅ |
| Artificial Neural Network (MLP) | ✅ |

---

## Results

Models ranked by ROC-AUC Score (primary metric):

| Model | ROC-AUC | Accuracy |
|---|---|---|
| **Logistic Regression (Tuned)** | **0.8418** | — |
| GBM (Base) | ~0.83 | — |
| Random Forest (Tuned) | — | — |
| XGBoost (Tuned) | — | — |
| ANN (Tuned) | — | — |
| SVM (Tuned) | — | — |
| KNN (Tuned) | — | — |
| CART (Tuned) | — | — |

> Exact values for each model are printed in the notebook's **Final Model Decision** section.

---

## Key Findings

- **Best model:** Tuned Logistic Regression (ROC-AUC: 0.8418) — the linear decision boundary proved well-suited to the dataset's largely linear feature relationships.
- **Class imbalance:** SMOTE was critical; without it, models would trivially predict the majority class and inflate Accuracy while failing on actual stroke cases.
- **Important features (GBM):** `age`, `avg_glucose_level`, and `bmi` were the top predictors of stroke.
- **Accuracy vs. ROC-AUC trade-off:** Several tree-based and ensemble models achieved higher Accuracy but lower ROC-AUC, demonstrating that Accuracy is a misleading metric in imbalanced medical classification tasks.
- **Clinical outliers retained:** High glucose values were kept as they carry genuine clinical significance; extreme BMI values (>60) were winsorized rather than dropped.

---

## License

This project is for educational purposes. The dataset is publicly available on Kaggle under its original license.
