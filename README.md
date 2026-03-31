# 🔬 Featurisation & Model Tuning — AIML Module Project

> A full-cycle machine learning project on semiconductor manufacturing sensor data. Covers aggressive feature engineering on **591 noisy signals**, multi-collinearity treatment, class imbalance handling, cross-validation, hyperparameter tuning across multiple classifiers, and final model serialisation.

---

## 📁 Project Structure

```
semiconductor-yield-prediction-feature-selection/
│
├── FMT_project_Jesmine.ipynb        # Main Jupyter Notebook
├── FMT_project_Jesmine.html         # HTML export of the notebook
│
├── signal-data.csv                  # Semiconductor sensor dataset (1567 × 592)
│
├── best_model.pkl                   # Pickled best-performing model (output)
│
└── README.md
```

---

## 🗂️ Project Overview

| Domain | Semiconductor Manufacturing Process |
|--------|--------------------------------------|
| Technique | Feature Selection + Supervised Classification + Hyperparameter Tuning |
| Total Score | 60 Marks |

---

## 🏭 Project Context

A modern semiconductor fabrication plant continuously monitors hundreds of sensor signals across its production line. Not all signals carry useful information — many are noisy, redundant, or entirely constant. Process engineers need to identify the **minimal set of signals** that reliably predict whether a production unit will **Pass or Fail** in-house line testing.

This project builds a classifier to predict the **Pass/Fail yield** and determines which sensor signals are actually essential, enabling higher process throughput, faster learning, and lower per-unit production costs.

---

## 📊 Dataset: `signal-data.csv`

- **Rows:** 1,567 production entities  
- **Columns:** 592 total (1 timestamp + 590 numeric sensor signals + 1 target)  
- **Feature names:** Numerically indexed (`'0'`, `'1'`, `'2'`, … `'589'`)  
- **Timestamp column:** `Time` — datetime string (e.g., `2008-07-19 11:55:00`)

### Target Variable: `Pass/Fail`

| Label | Meaning | Count | Percentage |
|-------|---------|-------|-----------|
| `-1` | Pass | 1,463 | **93.4%** |
| `1` | Fail | 104 | **6.6%** |

> ⚠️ **Severe Class Imbalance:** Only 6.6% of production entities fail. A naive model predicting "Pass" always would achieve 93.4% accuracy — making Recall, Precision, and F1 far more meaningful metrics than Accuracy for this problem.

### Data Quality Summary

| Issue | Detail |
|-------|--------|
| **Total missing values** | 41,951 across 538 features |
| **Features with 0% nulls** | 54 |
| **Features with 0–20% nulls** | 506 → imputed with column mean |
| **Features with 20–50% nulls** | 4 → dropped |
| **Features with 50%+ nulls** | 28 → dropped (max: 91.2% missing in feature `'157'`) |
| **Zero-variance features** | 116 → dropped (identical value for all rows) |
| **Total features to drop (nulls + zero-var)** | ~148 before further selection |

### Feature Types

| Type | Count |
|------|-------|
| Numeric sensor signals (`float64`) | 590 |
| Timestamp (`string`) | 1 (`Time`) |
| Target (`int64`) | 1 (`Pass/Fail`) |

---

## 🔧 Steps & Tasks

### 1. Data Import & Understanding (5 Marks)
- Read `signal-data.csv` as a DataFrame → **(1567, 592)**
- Print 5-point summary across all 591 features
- Share at least 2 statistical observations

### 2. Data Cleansing (15 Marks)

```
Feature Reduction Pipeline:
  Start:         592 features
  → Drop 20%+ null features:    - 32 features  (4 at 20–50%, 28 at 50%+)
  → Impute <20% null features:   mean imputation for 506 features
  → Drop zero-variance features: - 116 features (identical value for all rows)
  → Drop by domain/logic:        - N features   (e.g., Time timestamp)
  → Drop by multicollinearity:   - N features   (high correlation threshold)
  Reduced dataset for modelling
```

- **Null treatment:** for loop checking each feature's null% — drop if ≥20%, impute with mean if <20%
- **Zero-variance drop:** identify and remove all 116 features where `nunique() == 1`
- **Domain-based drops:** e.g., drop `Time` (timestamp, non-predictive)
- **Multicollinearity check:** compute correlation matrix; drop one feature from each highly correlated pair (typically threshold > 0.90 or 0.95)
- **Further logical feature removal** with documented justification

### 3. Data Analysis & Visualisation (5 Marks)
- **Univariate analysis** — distribution plots, skewness, outlier detection for key features
- **Bivariate analysis** — feature distributions split by Pass/Fail class
- **Multivariate analysis** — heatmap of remaining correlations, feature importance indicators

### 4. Data Pre-processing (10 Marks)
- **X / Y split:** features vs. `Pass/Fail` target
- **Class balancing:** address the 93.4% / 6.6% imbalance using SMOTE or oversampling/undersampling
- **Train/test split** + **StandardScaler** standardisation
- **Distribution check:** verify train and test data share similar statistical properties with the original

### 5. Model Training, Testing & Tuning (20 Marks)

| Step | Detail |
|------|--------|
| Base models | Logistic Regression, KNN, SVM, Decision Tree, Random Forest, XGBoost |
| Cross-validation | K-Fold, Stratified K-Fold (critical given class imbalance) |
| Hyperparameter tuning | GridSearchCV / RandomizedSearchCV on each model |
| Performance boosters | PCA / dimensionality reduction, feature selection, target balancing, normalisation |
| Evaluation | Full classification report — Precision, Recall, F1, Support per class |
| Model comparison | All models compared on train vs. test accuracy |

> 💡 **Why Recall matters here:** A missed Fail (`1`) means a defective unit ships downstream, causing higher costs than a false alarm. Maximising Recall for class `1` is the business priority.

### 6. Post Training & Conclusion (5 Marks)
- Comparison table: all models with train & test accuracy
- Final model selection with detailed justification
- Save selected model as `best_model.pkl` using `pickle`
- Written conclusion on results and signal importance

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Notebook:** Jupyter Notebook
- **Libraries:**

```
pandas            # Data manipulation
numpy             # Numerical operations
matplotlib        # Visualisations
seaborn           # Heatmap, distribution plots
scikit-learn      # Preprocessing, models, CV, tuning, metrics, PCA
xgboost           # XGBoost classifier
imbalanced-learn  # SMOTE / class balancing
pickle            # Model serialisation
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/featurisation-model-tuning-project.git
cd featurisation-model-tuning-project

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter

# Launch the notebook
jupyter notebook FMT_project_Jesmine.ipynb
```

### Loading the Saved Model

```python
import pickle

with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Predict on new sensor readings
predictions = model.predict(X_new)  # -1 = Pass, 1 = Fail
```

---

## 📈 Key Findings (Summary)

- **Raw data:** 1,567 production units × 591 sensor signals — heavily redundant and noisy
- **41,951 missing values** spread across 538 of 591 features; 32 features exceed the 20% null threshold and are dropped; the worst feature (`'157'`) has 91.2% missing values
- **116 zero-variance features** carry no discriminative information and are removed immediately
- After full cleansing, the effective feature space is substantially reduced — demonstrating why feature selection is as important as modelling in high-dimensional sensor data
- **Severe class imbalance (93.4% Pass / 6.6% Fail)** requires balancing before training; without it, classifiers will heavily bias toward the majority class and miss most genuine failures
- Recall on the minority Fail class (`1`) is the critical business metric — a missed failure costs more than a false alarm in semiconductor manufacturing

---

## 📋 Submission Checklist

- [x] `.ipynb` notebook with all code, outputs, and markdown explanations
- [x] `.html` export of the notebook
- [x] All code cells have visible outputs
- [x] Insights documented after every analysis step
- [x] `best_model.pkl` saved for deployment
- [x] No plagiarism

---

## 📄 License

This project was completed as part of the **Great Learning AIML Programme** coursework.  
Educational use only.

---

*Made with 🔬 and Python*
