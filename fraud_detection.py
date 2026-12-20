 #!/usr/bin/env python3
"""
Credit Card Fraud Detection | Internship Task 4

Run:
    pip install pandas numpy matplotlib scikit-learn imbalanced-learn
    python fraud_detection.py

Place the real Kaggle file named creditcard.csv beside this script to use it.
Otherwise, the included creditcard_synthetic.csv is used. The synthetic file is
for demonstrating the workflow and is not real banking transaction data.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay
)

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parent
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)

def plot_confusion_matrix(ax, y_true, y_pred, title):
    """Plot a styled confusion matrix with a blue gradient and contrasting text."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Legitimate (0)", "Fraud (1)"]
    vmax = max(int(cm.max()), 1)
    norm = LogNorm(vmin=1, vmax=vmax)
    display_cm = np.where(cm > 0, cm, 1)

    im = ax.imshow(display_cm, interpolation="nearest", cmap="Blues", norm=norm, aspect="auto")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted", fontsize=10, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=10, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels, fontsize=9)

    # Draw subtle cell borders so all four cells remain clearly delineated.
    ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            intensity = norm(max(val, 1))
            text_color = "white" if intensity > 0.55 else "#0f172a"
            ax.text(
                j, i, f"{val:,}",
                ha="center", va="center",
                color=text_color, fontsize=12, fontweight="bold"
            )
    return im


def plot_amount_distribution(ax, df):
    """Plot overlapping log-scale transaction amount histograms by class."""
    pos_df = df[df["Amount"] > 0]
    legit_amt = pos_df.loc[pos_df["Class"] == 0, "Amount"]
    fraud_amt = pos_df.loc[pos_df["Class"] == 1, "Amount"]

    min_amt = max(pos_df["Amount"].min(), 1e-2)
    max_amt = pos_df["Amount"].max()
    bins = np.logspace(np.log10(min_amt), np.log10(max_amt), 40)

    ax.hist(
        legit_amt, bins=bins, density=True, alpha=0.58,
        color="#63B7BE", label="Legitimate", edgecolor="white", linewidth=0.4
    )
    ax.hist(
        fraud_amt, bins=bins, density=True, alpha=0.58,
        color="#E88D8D", label="Fraud", edgecolor="white", linewidth=0.4
    )
    ax.set_xscale("log")
    ax.set_title("2. Transaction Amount Distribution", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Amount (log scale)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, which="major", linestyle="--", alpha=0.35)


def plot_class_imbalance_panels(ax_count, ax_pct, counts):
    """Plot side-by-side class count and percentage bar charts."""
    labels = ["Legitimate", "Fraud"]
    colors = ["#0796A5", "#E05A6D"]
    total = max(int(counts.sum()), 1)
    pcts = (counts.values / total) * 100

    bars_c = ax_count.bar(labels, counts.values, color=colors, width=0.55)
    ax_count.set_title("Class Balance (Count)", fontsize=11, fontweight="bold", pad=8)
    ax_count.set_ylabel("Transactions", fontsize=10)
    ax_count.set_ylim(0, counts.max() * 1.15)
    ax_count.grid(True, axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(bars_c, counts.values):
        ax_count.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    bars_p = ax_pct.bar(labels, pcts, color=colors, width=0.55)
    ax_pct.set_title("Class Balance (%)", fontsize=11, fontweight="bold", pad=8)
    ax_pct.set_ylabel("Share of transactions", fontsize=10)
    ax_pct.set_ylim(0, 115)
    ax_pct.grid(True, axis="y", linestyle="--", alpha=0.3)
    for bar, pct in zip(bars_p, pcts):
        ax_pct.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{pct:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold"
        )


def load_dataset():
    alternative_file = Path(r"D:\InternShips  Data\11 a Arch Technologies\Arch Month 2\creditcard_alternative.csv")
    real_file = ROOT / "creditcard.csv"
    synthetic_file = ROOT / "creditcard_synthetic.csv"
    if alternative_file.exists():
        print(f"Using dataset: {alternative_file}")
        return pd.read_csv(alternative_file), "creditcard_alternative.csv"
    if real_file.exists():
        print(f"Using real dataset: {real_file.name}")
        return pd.read_csv(real_file), "Real Kaggle creditcard.csv"
    if synthetic_file.exists():
        print(f"Using demonstration dataset: {synthetic_file.name}")
        return pd.read_csv(synthetic_file), "Synthetic demonstration dataset"
    raise FileNotFoundError(
        "No dataset found. Put creditcard_alternative.csv, creditcard.csv, or "
        "creditcard_synthetic.csv in the expected location."
    )

def main():
    df, dataset_name = load_dataset()
    required = {"Time", "Amount", "Class"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain at least these columns: {required}")
    if df["Class"].isna().any():
        raise ValueError("Target column 'Class' contains missing values.")
    df = df.drop_duplicates().dropna().copy()

    print("\\nDataset shape:", df.shape)
    print("\\nClass counts:\\n", df["Class"].value_counts().sort_index())
    print("\\nFraud percentage:", round(df["Class"].mean() * 100, 4), "%")

    # Keep the test set untouched. All learned preprocessing happens on train data.
    X = df.drop(columns="Class")
    y = df["Class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    # Scaling and SMOTE are inside each pipeline, so they fit on training data only.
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

    results = []
    probabilities = {}
    predictions = {}
    for name, model in models.items():
        print(f"\\nTraining {name} ...")
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        probabilities[name] = prob
        predictions[name] = pred
        scores = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "PR-AUC": average_precision_score(y_test, prob)
        }
        results.append(scores)
        print("\\n", name)
        print(classification_report(
            y_test, pred, target_names=["Legitimate", "Fraud"], zero_division=0
        ))

    metrics = pd.DataFrame(results)
    print("\\nModel comparison:\\n", metrics.to_string(index=False))
    metrics.to_csv(CHART_DIR / "model_metrics.csv", index=False)

    # Class distribution chart
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Legitimate", "Fraud"], counts.values)
    ax.set_title("Transaction class distribution")
    ax.set_ylabel("Number of transactions")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_class_distribution.png", dpi=160)
    plt.close(fig)

    # Class imbalance analysis (side-by-side count and percentage)
    fig, (ax_count, ax_pct) = plt.subplots(1, 2, figsize=(11, 4.8))
    plot_class_imbalance_panels(ax_count, ax_pct, counts)
    fig.suptitle("The data is extremely imbalanced", fontsize=14, fontweight="bold", y=0.97)
    fig.text(
        0.5, 0.02, "Figure: The classes are extremely imbalanced.",
        ha="center", fontsize=10, style="italic", color="#475569"
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.08, right=0.97, wspace=0.28)
    fig.savefig(CHART_DIR / "class_imbalance_analysis.png", dpi=160)
    plt.close(fig)

    # Transaction amount distribution by class (log scale)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_amount_distribution(ax, df)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "transaction_amount_distribution_by_class.png", dpi=160)
    plt.close(fig)

    # Select the model with the highest F1-score for the confusion matrix.
    best_name = metrics.sort_values("F1", ascending=False).iloc[0]["Model"]
    best_pred = predictions[best_name]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    plot_confusion_matrix(ax, y_test, best_pred, f"Confusion Matrix - {best_name}")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, prob in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)
    ax.set_title("ROC curve comparison")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, prob in probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_test, prob, name=name, ax=ax)
    ax.set_title("Precision-recall curve comparison")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_precision_recall_curve.png", dpi=160)
    plt.close(fig)

    # Feature importance from the fitted Random Forest pipeline.
    rf = models["Random Forest"].named_steps["classifier"]
    importance = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    importance.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Ten most influential features (Random Forest)")
    ax.set_xlabel("Feature importance")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_feature_importance.png", dpi=160)
    plt.close(fig)

    # Combined dashboard (7 panels in a 4x2 grid with no empty subplot areas)
    fig = plt.figure(figsize=(14, 17))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.95, 1, 1, 1], hspace=0.38, wspace=0.25)

    ax_count = fig.add_subplot(gs[0, 0])
    ax_pct = fig.add_subplot(gs[0, 1])
    plot_class_imbalance_panels(ax_count, ax_pct, counts)

    ax_amt = fig.add_subplot(gs[1, 0])
    plot_amount_distribution(ax_amt, df)

    ax_cm = fig.add_subplot(gs[1, 1])
    plot_confusion_matrix(ax_cm, y_test, best_pred, f"Confusion Matrix - {best_name}")

    ax_roc = fig.add_subplot(gs[2, 0])
    for name, prob in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax_roc)
    ax_roc.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold", pad=10)

    ax_pr = fig.add_subplot(gs[2, 1])
    for name, prob in probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_test, prob, name=name, ax=ax_pr)
    ax_pr.set_title("Precision-Recall Curve Comparison", fontsize=12, fontweight="bold", pad=10)

    ax_fi = fig.add_subplot(gs[3, :])
    importance.sort_values().plot(kind="barh", ax=ax_fi, color="#1d4ed8")
    ax_fi.set_title("Ten Most Influential Features (Random Forest)", fontsize=12, fontweight="bold", pad=10)
    ax_fi.set_xlabel("Feature importance", fontsize=10)

    fig.suptitle("Credit Card Fraud Detection Dashboard", fontsize=15, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.94, bottom=0.04, left=0.10, right=0.96)
    dashboard_path = ROOT / "credit_card_fraud_detection_graphs.png"
    fig.savefig(dashboard_path, dpi=160)
    fig.savefig(CHART_DIR / "credit_card_fraud_detection_graphs.png", dpi=160)
    plt.close(fig)

    with open(CHART_DIR / "run_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name}\\n")
        f.write(f"Rows after cleaning: {len(df)}\\n")
        f.write(f"Fraud transactions: {int(y.sum())}\\n")
        f.write(f"Fraud percentage: {y.mean()*100:.4f}%\\n\\n")
        f.write(metrics.to_string(index=False))
        f.write(f"\\n\\nSelected model by F1: {best_name}\\n")
    print(f"\\nFinished. Charts and metrics are saved in: {CHART_DIR}")

if __name__ == "__main__":
    main()
