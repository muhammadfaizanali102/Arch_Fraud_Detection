# Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-2E8B57?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)

## Project Information

- **Project:** Task 4 - Credit Card Fraud Detection
- **Internship:** Arch Technologies (Month 2)
- **Language:** Python
- **Category:** Machine Learning, Fraud Detection, Data Science

---

## Project Overview

Credit card fraud detection is a critical real-world binary classification problem where the goal is to distinguish fraudulent transactions (`Class = 1`) from legitimate transactions (`Class = 0`). Because fraud accounts for only a tiny fraction of total activity, standard classifiers trained on raw data tend to favor the majority class and miss fraudulent cases.

This project implements a leakage-free machine learning pipeline using **Scikit-learn** and **Imbalanced-learn**. It compares **Logistic Regression** and **Random Forest** trained with **SMOTE** (Synthetic Minority Over-sampling Technique) applied strictly inside cross-validation/training pipelines, and evaluates both models using imbalance-aware metrics such as Precision, Recall, F1-score, ROC-AUC, and PR-AUC.

---

## Dataset Information

- **Dataset Filename:** `creditcard_alternative.csv`
- **Total Transactions:** `80,000` (31 columns: `Time`, `V1`–`V28`, `Amount`, `Class`)
- **Legitimate Transactions (`Class = 0`):** `79,824` (`99.78%`)
- **Fraudulent Transactions (`Class = 1`):** `176` (`0.22%`)
- **Class Imbalance:** `0.22%` fraud vs. `99.78%` legitimate

> **Note:** `creditcard_alternative.csv` is an alternative synthetic demonstration dataset used to demonstrate the end-to-end fraud detection workflow. It is **not** real banking transaction data.

---

## The Core Challenge: Class Imbalance

In highly imbalanced datasets where only `0.22%` of transactions are fraudulent, overall **accuracy** is a misleading metric. A naive model that predicts every transaction as legitimate would achieve **99.78% accuracy** while failing to detect a single fraudulent transaction (`0%` recall).

To address this, the pipeline:
1. Uses a **stratified** train-test split so the `0.22%` fraud ratio is preserved in both splits.
2. Applies **SMOTE** exclusively to the training fold inside an `imblearn` `Pipeline`, keeping the test set completely untouched.
3. Evaluates models with **Precision**, **Recall**, **F1-score**, **ROC-AUC**, and **PR-AUC**.

![Class Imbalance Analysis](charts/class_imbalance_analysis.png)

---

## Transaction Amount Distribution

Comparing transaction amounts on a logarithmic scale (`Amount > 0`, normalized by density) highlights behavioral differences between classes:

- **Fraudulent transactions** (`#E88D8D`) show a sharp concentration at lower transaction amounts (peaking around `0.7`–`2` on the log scale), reflecting smaller test or probing charges.
- **Legitimate transactions** (`#63B7BE`) follow a broader, smoother distribution across small and moderate amounts.

![Transaction Amount Distribution](charts/transaction_amount_distribution_by_class.png)

---

## Machine Learning Pipeline

The script [`fraud_detection.py`](fraud_detection.py) executes the following stages:

1. **Data Loading & Exploration:** Loads `creditcard_alternative.csv` and prints dataset dimensions, class counts, and fraud percentage.
2. **Data Preprocessing:** Validates required columns (`Time`, `Amount`, `Class`), checks for missing targets, and removes duplicates and `NaN` rows.
3. **Stratified Train-Test Split:** Splits data into `70%` training (`56,000` rows) and `30%` testing (`24,000` rows) with `stratify=y` and `random_state=42`.
4. **Feature Scaling:** Standardizes features using `StandardScaler` fit only on training data.
5. **SMOTE (Training Only):** Oversamples the minority fraud class inside `imblearn.pipeline.Pipeline` so synthetic samples never leak into evaluation.
6. **Logistic Regression:** Linear baseline classifier (`max_iter=1500`, `random_state=42`).
7. **Random Forest:** Ensemble tree classifier (`n_estimators=200`, `max_depth=12`, `random_state=42`).
8. **Model Evaluation & Visualization:** Computes Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC, exports `charts/model_metrics.csv` and `charts/run_summary.txt`, and generates all charts and the combined dashboard.

```python
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=SEED)),
        ("classifier", LogisticRegression(max_iter=1500, random_state=SEED))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=SEED)),
        ("classifier", RandomForestClassifier(
            n_estimators=200, max_depth=12, n_jobs=-1, random_state=SEED,
            class_weight=None
        ))
    ])
}
```

---

## Model Results

Evaluated on the untouched `30%` stratified test set (`24,000` transactions: `23,947` legitimate, `53` fraud) from [`charts/model_metrics.csv`](charts/model_metrics.csv):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9600 | 0.0443 | 0.8302 | 0.0840 | 0.9538 | 0.6652 |
| **Random Forest** | 0.9985 | 0.7742 | 0.4528 | 0.5714 | 0.9498 | 0.6278 |

**Selected Model by F1-score:** `Random Forest` (`F1 = 0.5714`)

---

## Visualizations

### 1. Class Imbalance Analysis
Side-by-side comparison of transaction counts (`79,824` legitimate vs. `176` fraud) and percentage shares (`99.78%` vs. `0.22%`), illustrating the extreme class imbalance.

![Class Imbalance Analysis](charts/class_imbalance_analysis.png)

### 2. Transaction Amount Distribution
Log-scale density histogram comparing legitimate and fraudulent transaction amounts, showing fraud concentrated in smaller transaction amounts.

![Transaction Amount Distribution](charts/transaction_amount_distribution_by_class.png)

### 3. Confusion Matrix (Random Forest)
Displays test-set predictions for the top F1-score model (`Random Forest`): `23,940` true negatives, `7` false positives, `29` false negatives, and `24` true positives.

![Confusion Matrix - Random Forest](charts/02_confusion_matrix.png)

### 4. ROC Curve Comparison
Compares the True Positive Rate vs. False Positive Rate across classification thresholds (`AUC = 0.95` for both Logistic Regression and Random Forest).

![ROC Curve Comparison](charts/03_roc_curve.png)

### 5. Precision-Recall Curve Comparison
Evaluates performance on the minority fraud class without being dominated by true negatives (`AP = 0.67` for Logistic Regression, `AP = 0.63` for Random Forest).

![Precision-Recall Curve Comparison](charts/04_precision_recall_curve.png)

### 6. Feature Importance (Random Forest)
Ranks the top 10 most influential features driving Random Forest fraud predictions (`V21`, `V16`, `V6`, `V25`, `V4`, `V1`, `V13`, `V9`, `Amount`, `V24`).

![Ten Most Influential Features](charts/05_feature_importance.png)

### Combined Dashboard
All project visualizations combined into a single overview image ([`credit_card_fraud_detection_graphs.png`](credit_card_fraud_detection_graphs.png)):

![Credit Card Fraud Detection Dashboard](credit_card_fraud_detection_graphs.png)

---

## Precision-Recall Trade-off

The two models demonstrate a classic precision-recall trade-off on imbalanced fraud data:

- **Logistic Regression** achieves high **Recall (`0.8302`)**, catching 83% of fraudulent transactions in the test set, but at the cost of very low **Precision (`0.0443`)**—meaning many legitimate transactions are flagged as false positives (`F1 = 0.0840`).
- **Random Forest** achieves strong **Precision (`0.7742`)**, meaning nearly 4 out of 5 fraud alerts are genuine fraud, with moderate **Recall (`0.4528`)** and a much higher overall **F1-score (`0.5714`)**.

Depending on business priorities, Logistic Regression favors maximizing fraud capture (when manual review capacity is high), whereas Random Forest minimizes customer disruption from false alarms.

---

## How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/muhammadfaizanali102/Arch_Fraud_Detection.git
cd Arch_Fraud_Detection
```

### 2. Create a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Script
**Windows:**
```powershell
py -3.13 fraud_detection.py
```

**General Python:**
```bash
python fraud_detection.py
```

Generated charts, `model_metrics.csv`, and `run_summary.txt` are saved automatically in the `charts/` directory, and the combined dashboard is saved as `credit_card_fraud_detection_graphs.png`.

---

## Repository Structure

```text
Arch_Fraud_Detection/
├── fraud_detection.py                         # Main ML training, evaluation, and plotting script
├── creditcard_alternative.csv                 # Demonstration dataset (80,000 rows, 31 columns)
├── requirements.txt                           # Python dependencies
├── README.md                                  # Project documentation
├── .gitignore                                 # Git ignore rules (.venv, __pycache__, etc.)
├── credit_card_fraud_detection_graphs.png     # Combined visualization dashboard
└── charts/
    ├── 01_class_distribution.png              # Basic class count bar chart
    ├── 02_confusion_matrix.png                # Confusion Matrix - Random Forest
    ├── 03_roc_curve.png                       # ROC curve comparison
    ├── 04_precision_recall_curve.png          # Precision-Recall curve comparison
    ├── 05_feature_importance.png              # Top 10 Random Forest features
    ├── class_imbalance_analysis.png           # Side-by-side count & percentage imbalance chart
    ├── transaction_amount_distribution_by_class.png  # Log-scale amount distribution by class
    ├── credit_card_fraud_detection_graphs.png # Copy of combined dashboard
    ├── model_metrics.csv                      # Saved evaluation metrics
    └── run_summary.txt                        # Text summary of dataset and model results
```

---

## Conclusion

This project demonstrates a complete, reproducible workflow for **credit card fraud detection** under extreme class imbalance (`0.22%` fraud). By combining stratified splitting, pipeline-encapsulated feature scaling and SMOTE, and imbalance-aware evaluation (Precision, Recall, F1-score, ROC-AUC, and PR-AUC), it provides both quantitative model comparison and clear visual diagnostics without data leakage.
