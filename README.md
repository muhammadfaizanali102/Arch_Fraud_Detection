# Credit Card Fraud Detection

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/your-profile)
[![GitHub](https://img.shields.io/badge/GitHub-Arch__Fraud__Detection-181717?style=flat&logo=github)](https://github.com/muhammadfaizanali102/Arch_Fraud_Detection)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

*End-to-end credit card fraud detection pipeline comparing Logistic Regression and Random Forest with SMOTE on highly imbalanced transaction data.*

| Field | Details |
| :--- | :--- |
| **Project** | Task 4 - Credit Card Fraud Detection |
| **Internship** | Arch Technologies (Month 2) |
| **Language** | Python |
| **Author** | Muhammad Faizan Ali |
| **Category** | Machine Learning, Fraud Detection, Data Science |

This project builds a leakage-free machine learning workflow to identify fraudulent credit card transactions (`Class = 1`) from legitimate activity (`Class = 0`). Using `creditcard_alternative.csv` (`80,000` transactions, `31` features), both **Logistic Regression** and **Random Forest** are trained with **SMOTE** applied strictly inside training pipelines and evaluated on an untouched stratified test set.

> **Dataset Note:** `creditcard_alternative.csv` is an alternative synthetic demonstration dataset used to demonstrate the fraud detection workflow. It is **not** real banking transaction data.

---

## The Core Challenge: Imbalance

Out of `80,000` cleaned transactions in `creditcard_alternative.csv`, `79,824` (`99.78%`) are legitimate and only `176` (`0.22%`) are fraudulent. Because fraud is so rare, accuracy alone is misleading—a model predicting every transaction as legitimate would score `99.78%` accuracy while catching `0%` of fraud.

![Class Imbalance Analysis](charts/class_imbalance_analysis.png)

---

## Pipeline

| Stage | Description |
| :--- | :--- |
| **1. Preprocessing** | Validates `Time`, `Amount`, and `Class` columns; checks missing targets; drops duplicates and `NaN` rows. |
| **2. Stratified Split** | Splits data `70%` train (`56,000`) / `30%` test (`24,000`) with `stratify=y` and `random_state=42`. |
| **3. Feature Scaling** | Applies `StandardScaler` inside each pipeline so scaling parameters are learned from training data only. |
| **4. SMOTE** | Oversamples the minority fraud class strictly on the training split inside `imblearn.pipeline.Pipeline`. |
| **5. Logistic Regression** | Linear baseline model (`max_iter=1500`, `random_state=42`). |
| **6. Random Forest** | Ensemble classifier (`n_estimators=200`, `max_depth=12`, `random_state=42`). |
| **7. Evaluation** | Computes Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC on the untouched test set. |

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

## Results

Model performance on the `30%` stratified test set (`23,947` legitimate, `53` fraud) from `charts/model_metrics.csv`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9600 | 0.0443 | 0.8302 | 0.0840 | 0.9538 | 0.6652 |
| **Random Forest** | 0.9985 | 0.7742 | 0.4528 | 0.5714 | 0.9498 | 0.6278 |

**Selected Model by F1:** `Random Forest` (`F1 = 0.5714`)

### Confusion Matrix

![Confusion Matrix - Random Forest](charts/02_confusion_matrix.png)

### ROC Curve

![ROC Curve Comparison](charts/03_roc_curve.png)

### Precision-Recall Curve

![Precision-Recall Curve Comparison](charts/04_precision_recall_curve.png)

### Feature Importance

![Ten Most Influential Features](charts/05_feature_importance.png)

---

## Transaction Amount Distribution

Comparing positive transaction amounts on a logarithmic scale (normalized by density) shows that fraudulent transactions (`#E88D8D`) cluster more heavily at smaller amounts (peaking around `0.7`–`2`), whereas legitimate transactions (`#63B7BE`) spread more evenly across low and moderate amounts.

![Transaction Amount Distribution](charts/transaction_amount_distribution_by_class.png)

---

## The Precision-Recall Trade-off

- **Logistic Regression** achieves high **Recall (`0.8302`)**, detecting `83.02%` of fraudulent test transactions, but has very low **Precision (`0.0443`)** due to many false positives (`F1 = 0.0840`).
- **Random Forest** achieves strong **Precision (`0.7742`)**, meaning most flagged alerts are actual fraud (`24` true positives vs. `7` false positives), with **Recall (`0.4528`)** and a much higher **F1 (`0.5714`)**.

Logistic Regression is preferable when maximizing fraud capture for manual review, while Random Forest is better when minimizing false alarms for customers.

---

## Run It

```bash
git clone https://github.com/muhammadfaizanali102/Arch_Fraud_Detection.git
cd Arch_Fraud_Detection
pip install -r requirements.txt
python fraud_detection.py
```

On Windows with Python 3.13:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 fraud_detection.py
```

---

## Repository Structure

```text
Arch_Fraud_Detection/
├── fraud_detection.py
├── creditcard_alternative.csv
├── requirements.txt
├── README.md
├── .gitignore
├── credit_card_fraud_detection_graphs.png
└── charts/
    ├── 01_class_distribution.png
    ├── 02_confusion_matrix.png
    ├── 03_roc_curve.png
    ├── 04_precision_recall_curve.png
    ├── 05_feature_importance.png
    ├── class_imbalance_analysis.png
    ├── transaction_amount_distribution_by_class.png
    ├── credit_card_fraud_detection_graphs.png
    ├── model_metrics.csv
    └── run_summary.txt
```
