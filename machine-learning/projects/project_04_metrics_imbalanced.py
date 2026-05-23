"""
=============================================================================
 PROJECT 4: Metrics on Imbalanced Data — Credit Card Fraud Detection
 Aligned with: Day 4 — Evaluation Metrics — Beyond Accuracy
=============================================================================

 Goal:
   Demonstrate why accuracy is misleading on imbalanced data.
   Build a fraud detector and evaluate it using Precision, Recall, F1,
   and ROC-AUC. Compare a naive baseline vs a real model.

 Skills Practiced:
   - Working with highly imbalanced datasets
   - Understanding the accuracy paradox
   - Confusion matrices
   - Precision, Recall, F1 Score
   - ROC-AUC curves
   - Threshold tuning for business requirements
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)

# ── Configuration ──────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


def print_header(step_num, title):
    print(f"\n{'─' * 60}")
    print(f" Step {step_num}: {title}")
    print(f"{'─' * 60}")


def main():
    print("=" * 60)
    print(" PROJECT 4: Metrics on Imbalanced Data")
    print(" Aligned with Day 4 — Evaluation Metrics")
    print("=" * 60)

    # ── Step 1: Generate imbalanced dataset ────────────────────────────
    print_header(1, "Generate Imbalanced Fraud Dataset")

    X, y = make_classification(
        n_samples=10000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        weights=[0.97, 0.03],  # 97% legit, 3% fraud
        flip_y=0.01,
        random_state=RANDOM_STATE,
    )

    fraud_count = np.sum(y == 1)
    legit_count = np.sum(y == 0)
    print(f"   Total transactions: {len(y)}")
    print(f"   Legitimate: {legit_count} ({legit_count / len(y):.1%})")
    print(f"   Fraudulent: {fraud_count} ({fraud_count / len(y):.1%})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ── Step 2: The Accuracy Paradox ───────────────────────────────────
    print_header(2, "The Accuracy Paradox")

    # Naive model: always predict "not fraud"
    y_pred_naive = np.zeros_like(y_test)
    naive_acc = accuracy_score(y_test, y_pred_naive)

    print(f"   Naive model (always predict 'legit'):")
    print(f"   Accuracy:  {naive_acc:.1%}  ← Looks great!")
    print(f"   Recall:    {recall_score(y_test, y_pred_naive):.1%}  ← Catches ZERO fraud!")
    print(f"   F1 Score:  {f1_score(y_test, y_pred_naive):.3f}")
    print(f"\n   ⚠️  99%+ accuracy but COMPLETELY USELESS for fraud detection!")

    # ── Step 3: Train real models ──────────────────────────────────────
    print_header(3, "Train Real Models")

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    models = {
        "Logistic Regression": (lr, lr.predict(X_test), lr.predict_proba(X_test)[:, 1]),
        "Random Forest": (rf, rf.predict(X_test), rf.predict_proba(X_test)[:, 1]),
    }

    print(f"\n   {'Model':<25} | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'AUC':>6}")
    print(f"   {'─' * 75}")

    for name, (model, y_pred, y_proba) in models.items():
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        print(f"   {name:<25} | {acc:>7.1%} | {prec:>8.1%} | {rec:>5.1%} | {f1:>5.3f} | {auc:>5.3f}")

    # ── Step 4: Confusion matrices ─────────────────────────────────────
    print_header(4, "Confusion Matrices")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, (_, y_pred, _)) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
            ax=ax,
        )
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        ax.set_title(f"{name}")

    plt.suptitle("Confusion Matrices", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("project_04_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("   Saved: project_04_confusion_matrices.png")

    # ── Step 5: ROC & Precision-Recall Curves ──────────────────────────
    print_header(5, "ROC & Precision-Recall Curves")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC Curve
    for name, (_, _, y_proba) in models.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC=0.5)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Precision-Recall Curve
    for name, (_, _, y_proba) in models.items():
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
        axes[1].plot(rec_curve, prec_curve, lw=2, label=name)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].set_xlim(0, 1.05)
    axes[1].set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig("project_04_curves.png", dpi=150)
    plt.show()
    print("   Saved: project_04_curves.png")

    # ── Step 6: Threshold Tuning ───────────────────────────────────────
    print_header(6, "Threshold Tuning (Random Forest)")

    _, _, rf_proba = models["Random Forest"]
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    print(f"\n   {'Threshold':>10} | {'Precision':>9} | {'Recall':>6} | {'F1':>6}")
    print(f"   {'─' * 45}")

    for t in thresholds:
        y_pred_t = (rf_proba >= t).astype(int)
        prec = precision_score(y_test, y_pred_t, zero_division=0)
        rec = recall_score(y_test, y_pred_t)
        f1 = f1_score(y_test, y_pred_t, zero_division=0)
        print(f"   {t:>10.1f} | {prec:>8.1%} | {rec:>5.1%} | {f1:>5.3f}")

    print("\n   💡 Lower threshold → catches more fraud (higher recall)")
    print("      Higher threshold → fewer false alarms (higher precision)")
    print("      Choose based on your BUSINESS REQUIREMENT!")

    print("\n" + "=" * 60)
    print(" ✅ PROJECT 4 COMPLETE!")
    print("    You learned why accuracy lies and how to use real metrics.")
    print("=" * 60)


if __name__ == "__main__":
    main()
