"""
=============================================================================
 PROJECT 2: End-to-End Housing Pipeline
 Aligned with: Day 2 — The ML Workflow
=============================================================================

 Goal:
   Build a complete ML pipeline — from raw data exploration through data
   preparation, model training, evaluation, and comparison — on the
   California Housing dataset.

 Skills Practiced:
   - Full ML workflow (all 7 steps from Day 2)
   - EDA with Pandas and Matplotlib
   - Data cleaning and feature engineering
   - Train/test splitting
   - Training and comparing multiple models
   - Interpreting regression metrics (MAE, RMSE, R²)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Configuration ──────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


def print_header(step_num, title):
    print(f"\n{'─' * 60}")
    print(f" Step {step_num}: {title}")
    print(f"{'─' * 60}")


def evaluate_model(name, y_true, y_pred):
    """Print regression metrics for a model."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    print(f"   {name:30s} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")
    return {"name": name, "MAE": mae, "RMSE": rmse, "R²": r2}


def main():
    print("=" * 60)
    print(" PROJECT 2: End-to-End Housing Pipeline")
    print(" Aligned with Day 2 — The ML Workflow")
    print("=" * 60)

    # ── Step 1: Define the Problem ─────────────────────────────────────
    print_header(1, "Define the Problem")
    print("   Task:   Predict median house value (in $100,000s)")
    print("   Type:   Supervised Learning → Regression")
    print("   Metric: RMSE (penalizes large errors)")

    # ── Step 2: Load & Explore (EDA) ───────────────────────────────────
    print_header(2, "Load & Explore the Data (EDA)")
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df["MedHouseVal"] = housing.target

    print(f"   Shape: {df.shape}")
    print(f"   Features: {list(housing.feature_names)}")
    print(f"\n   First 5 rows:")
    print(df.head().to_string())
    print(f"\n   Statistics:")
    print(df.describe().round(2).to_string())
    print(f"\n   Missing values: {df.isnull().sum().sum()} (total)")

    # Correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0], square=True)
    axes[0].set_title("Feature Correlation Matrix")

    axes[1].hist(df["MedHouseVal"], bins=50, edgecolor="black", alpha=0.7, color="teal")
    axes[1].set_xlabel("Median House Value ($100k)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Target Distribution")

    plt.tight_layout()
    plt.savefig("project_02_eda.png", dpi=150)
    plt.show()
    print("   Saved: project_02_eda.png")

    # ── Step 3: Prepare the Data ───────────────────────────────────────
    print_header(3, "Prepare the Data")
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set:     {X_test.shape[0]} samples")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✅ Features scaled with StandardScaler")

    # ── Step 4: Train Multiple Models ──────────────────────────────────
    print_header(4, "Train & Compare Models")

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (L2 Regularization)": Ridge(alpha=1.0),
        "Random Forest (100 trees)": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results = []
    for name, model in models.items():
        # Use scaled data for linear models, raw for tree-based
        if "Forest" in name:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

        result = evaluate_model(name, y_test, y_pred)
        results.append(result)

    # ── Step 5: Cross-Validation ───────────────────────────────────────
    print_header(5, "Cross-Validation (5-Fold)")
    best_model = RandomForestRegressor(
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
    )
    cv_scores = cross_val_score(
        best_model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
    )
    print(f"   RMSE per fold: {[-s for s in cv_scores]}")
    print(f"   Mean RMSE:     {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Step 6: Visualize Results ──────────────────────────────────────
    print_header(6, "Visualize Predictions vs Actual")
    best_model.fit(X_train, y_train)
    y_pred_final = best_model.predict(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_test, y_pred_final, alpha=0.3, s=10, color="teal")
    axes[0].plot([0, 5], [0, 5], "r--", lw=2, label="Perfect prediction")
    axes[0].set_xlabel("Actual Value ($100k)")
    axes[0].set_ylabel("Predicted Value ($100k)")
    axes[0].set_title("Random Forest: Predicted vs Actual")
    axes[0].legend()

    # Feature importances
    importances = best_model.feature_importances_
    sorted_idx = np.argsort(importances)
    axes[1].barh(
        np.array(housing.feature_names)[sorted_idx],
        importances[sorted_idx],
        color="teal",
    )
    axes[1].set_xlabel("Feature Importance")
    axes[1].set_title("Random Forest Feature Importances")

    plt.tight_layout()
    plt.savefig("project_02_results.png", dpi=150)
    plt.show()
    print("   Saved: project_02_results.png")

    print("\n" + "=" * 60)
    print(" ✅ PROJECT 2 COMPLETE!")
    print("    You built a full end-to-end ML pipeline.")
    print("=" * 60)


if __name__ == "__main__":
    main()
