# Multi-Model Early Disease Prediction and Risk Classification

> Predict the likelihood of Heart Disease, Diabetes, and COVID-19 ICU admission using five machine learning models with automated best-model selection and patient risk scoring.


---

## Results

| Disease | Best Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|---|
| **Heart Disease** | SVM | 0.78 | **0.81** | **0.86** |
| **Diabetes** | Logistic Regression | 0.74 | 0.57 | **0.84** |
| **COVID-19 (ICU risk)** | Random Forest | 0.89 | 0.33 | **0.89** |

*Best model selected automatically by validation F1-score.*

---

## Heart Disease

### Model Comparison
![Heart F1 Comparison](results/heart_f1_comparison.png)
![Heart ROC-AUC Comparison](results/heart_roc_auc_comparison.png)

### ROC Curves — All Models
![Heart ROC Curves](results/heart_roc_curves.png)

### Confusion Matrix — Best Model (SVM)
![Heart Confusion Matrix](results/heart_confusion_matrix.png)

---

## Diabetes

### Model Comparison
![Diabetes F1 Comparison](results/diabetes_f1_comparison.png)
![Diabetes ROC-AUC Comparison](results/diabetes_roc_auc_comparison.png)

### ROC Curves — All Models
![Diabetes ROC Curves](results/diabetes_roc_curves.png)

### Confusion Matrix — Best Model (Logistic Regression)
![Diabetes Confusion Matrix](results/diabetes_confusion_matrix.png)

---

## COVID-19 ICU Risk

### Model Comparison
![COVID F1 Comparison](results/covid_f1_comparison.png)
![COVID ROC-AUC Comparison](results/covid_roc_auc_comparison.png)

### ROC Curves — All Models
![COVID ROC Curves](results/covid_roc_curves.png)

### Confusion Matrix — Best Model (Random Forest)
![COVID Confusion Matrix](results/covid_confusion_matrix.png)

---

## Diseases & Datasets

| Disease | Dataset | Samples | Features |
|---|---|---|---|
| Heart Disease | UCI Heart Disease (via GitHub) | 303 | Age, cholesterol, chest pain type, ECG, etc. |
| Diabetes | Pima Indians Diabetes | 768 | Glucose, BMI, insulin, pregnancies, etc. |
| COVID-19 | Mexican COVID-19 open dataset | 3,000 | ICU admission, comorbidities, pneumonia, age, etc. |

All datasets are loaded directly from public URLs — no local data files required.

---

## Pipeline Architecture

```
Raw Data (CSV URLs)
       ↓
ColumnTransformer
  ├── Numeric: Median Imputation → StandardScaler
  └── Categorical: Mode Imputation → OneHotEncoder
       ↓
Train / Validation / Test Split  (70% / 10% / 30%)
       ↓
5 Models trained in parallel:
  LogisticRegression | SVM | KNN | DecisionTree | RandomForest
       ↓
Best model selected by Validation F1
       ↓
Final Evaluation on Test Set + ROC-AUC Curve
       ↓
Risk Prediction for new patient input
```

---

## Risk Prediction Output

Each disease module includes a real-time risk scorer:

```
===== DIABETES RISK PREDICTION =====
Probability of Diabetes : 0.5366
Risk Level              : Moderate Risk
Interpretation: Moderate risk. Monitoring & lifestyle improvement advised.

===== COVID-19 ICU RISK PREDICTION =====
Probability of ICU Admission : 0.0000
Risk Level                   : Low Risk
Interpretation: Low ICU risk. Standard monitoring recommended.
```

---

## How to Run

```bash
git clone https://github.com/saisuma1906/early-disease-detection.git
cd early-disease-detection
pip install -r requirements.txt
jupyter notebook Early_Disease_Detection_ML.ipynb
```

No data download needed — datasets are fetched automatically from public GitHub URLs when the notebook runs.

---

## Tech Stack

- **ML Models:** scikit-learn (SVM, RF, KNN, LR, Decision Tree)
- **Preprocessing:** sklearn Pipeline, ColumnTransformer, StandardScaler
- **Evaluation:** ROC-AUC, F1-score, Precision, Recall, Classification Report
- **Visualization:** matplotlib, seaborn (ROC curves, model comparison bar charts)
- **Platform:** Python 3.x, Jupyter Notebook
