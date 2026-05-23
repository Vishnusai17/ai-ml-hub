"""
=============================================================================
 PROJECT 1: Iris Explorer
 Aligned with: Day 1 — What is Machine Learning?
=============================================================================

 Goal:
   Load a classic ML dataset, explore it, and identify what TYPE of ML
   problem it represents. Then train a simple classifier to see ML in action.

 Skills Practiced:
   - Loading datasets with scikit-learn
   - Exploratory Data Analysis (EDA)
   - Identifying supervised vs unsupervised learning
   - Training your very first model
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── Configuration ──────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="viridis")
RANDOM_STATE = 42


def main():
    print("=" * 60)
    print(" PROJECT 1: Iris Explorer")
    print(" Aligned with Day 1 — What is Machine Learning?")
    print("=" * 60)

    # ── Step 1: Load the dataset ───────────────────────────────────────
    print("\n📦 Step 1: Loading the Iris dataset...")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print(f"   Shape: {df.shape}")
    print(f"   Features: {list(iris.feature_names)}")
    print(f"   Target classes: {list(iris.target_names)}")

    # ── Step 2: Exploratory Data Analysis ──────────────────────────────
    print("\n🔍 Step 2: Exploratory Data Analysis (EDA)")
    print("\n   Statistical Summary:")
    print(df.describe().round(2).to_string())

    print(f"\n   Missing values per column:\n{df.isnull().sum().to_string()}")
    print(f"\n   Class distribution:\n{df['species'].value_counts().to_string()}")

    # ── Step 3: Identify the ML Type ───────────────────────────────────
    print("\n🧠 Step 3: What type of ML problem is this?")
    print("   ✅ We have LABELED data (species names for each flower)")
    print("   ✅ The target is a DISCRETE category (setosa, versicolor, virginica)")
    print("   → This is a SUPERVISED LEARNING — CLASSIFICATION problem!")

    # ── Step 4: Visualize ──────────────────────────────────────────────
    print("\n📊 Step 4: Generating visualizations...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter plot: Sepal dimensions
    for species in iris.target_names:
        subset = df[df["species"] == species]
        axes[0].scatter(
            subset["sepal length (cm)"],
            subset["sepal width (cm)"],
            label=species,
            alpha=0.7,
            edgecolors="w",
            s=80,
        )
    axes[0].set_xlabel("Sepal Length (cm)")
    axes[0].set_ylabel("Sepal Width (cm)")
    axes[0].set_title("Sepal Dimensions by Species")
    axes[0].legend()

    # Scatter plot: Petal dimensions
    for species in iris.target_names:
        subset = df[df["species"] == species]
        axes[1].scatter(
            subset["petal length (cm)"],
            subset["petal width (cm)"],
            label=species,
            alpha=0.7,
            edgecolors="w",
            s=80,
        )
    axes[1].set_xlabel("Petal Length (cm)")
    axes[1].set_ylabel("Petal Width (cm)")
    axes[1].set_title("Petal Dimensions by Species")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("project_01_scatter.png", dpi=150)
    plt.show()
    print("   Saved: project_01_scatter.png")

    # ── Step 5: Train a simple model ───────────────────────────────────
    print("\n🤖 Step 5: Training your first model (Logistic Regression)...")

    X = df[iris.feature_names]
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = LogisticRegression(max_iter=200, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n   Accuracy on test set: {acc:.1%}")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # ── Step 6: Make a custom prediction ───────────────────────────────
    print("🌸 Step 6: Predict on a custom flower!")
    custom = np.array([[5.1, 3.5, 1.4, 0.2]])  # classic setosa measurements
    prediction = model.predict(custom)
    print(f"   Input:  sepal_l=5.1, sepal_w=3.5, petal_l=1.4, petal_w=0.2")
    print(f"   Result: {iris.target_names[prediction[0]]}")

    print("\n" + "=" * 60)
    print(" ✅ PROJECT 1 COMPLETE!")
    print("    You just built your first ML classifier.")
    print("=" * 60)


if __name__ == "__main__":
    main()
