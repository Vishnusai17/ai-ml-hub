"""
=============================================================================
 PROJECT 3: Bias-Variance Lab
 Aligned with: Day 3 — Train/Val/Test & The Bias-Variance Tradeoff
=============================================================================

 Goal:
   Visually demonstrate underfitting, overfitting, and the sweet spot by
   fitting polynomial models of increasing complexity to synthetic data.
   Then show how cross-validation helps pick the right complexity.

 Skills Practiced:
   - Generating synthetic data
   - Polynomial feature expansion
   - Visualizing underfitting vs overfitting
   - Using cross-validation to select model complexity
   - Understanding regularization (Ridge)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# ── Configuration ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def true_function(x):
    """The hidden ground truth the model is trying to learn."""
    return np.sin(1.5 * x) + 0.5 * x


def print_header(step_num, title):
    print(f"\n{'─' * 60}")
    print(f" Step {step_num}: {title}")
    print(f"{'─' * 60}")


def main():
    print("=" * 60)
    print(" PROJECT 3: Bias-Variance Lab")
    print(" Aligned with Day 3 — Bias-Variance Tradeoff")
    print("=" * 60)

    # ── Step 1: Generate synthetic data ────────────────────────────────
    print_header(1, "Generate Synthetic Data")
    n_samples = 50
    X = np.sort(np.random.uniform(0, 5, n_samples))
    y = true_function(X) + np.random.normal(0, 0.3, n_samples)

    X_plot = np.linspace(0, 5, 300)
    y_true = true_function(X_plot)

    print(f"   Generated {n_samples} noisy samples from: sin(1.5x) + 0.5x")

    # ── Step 2: Fit models of increasing complexity ────────────────────
    print_header(2, "Fit Polynomials of Degree 1, 4, and 15")

    degrees = [1, 4, 15]
    labels = ["Degree 1 (Underfitting)", "Degree 4 (Sweet Spot)", "Degree 15 (Overfitting)"]
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, degree, label, color in zip(axes, degrees, labels, colors):
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X.reshape(-1, 1), y)
        y_pred_plot = model.predict(X_plot.reshape(-1, 1))

        # Training score
        train_score = model.score(X.reshape(-1, 1), y)

        ax.scatter(X, y, alpha=0.5, s=30, color="gray", edgecolors="k", label="Training data")
        ax.plot(X_plot, y_true, "k--", lw=1.5, alpha=0.5, label="True function")
        ax.plot(X_plot, y_pred_plot, color=color, lw=2.5, label=f"Fit (R²={train_score:.2f})")
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("x")
        ax.legend(fontsize=9)
        ax.set_ylim(-2, 5)

    axes[0].set_ylabel("y")
    plt.suptitle("Bias-Variance Tradeoff: Polynomial Regression", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig("project_03_bias_variance.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("   Saved: project_03_bias_variance.png")

    print("\n   Observations:")
    print("   • Degree 1:  Too simple — misses the curve (HIGH BIAS)")
    print("   • Degree 4:  Captures the pattern well (GOOD FIT)")
    print("   • Degree 15: Wiggles through every point (HIGH VARIANCE)")

    # ── Step 3: Use cross-validation to find the best degree ───────────
    print_header(3, "Cross-Validation Across Degrees 1–20")

    max_degree = 20
    cv_means = []
    cv_stds = []
    train_scores = []

    for d in range(1, max_degree + 1):
        model = make_pipeline(PolynomialFeatures(d), LinearRegression())
        # CV score (negative MSE)
        scores = cross_val_score(
            model, X.reshape(-1, 1), y, cv=5, scoring="neg_mean_squared_error"
        )
        cv_means.append(-scores.mean())
        cv_stds.append(scores.std())

        # Training score
        model.fit(X.reshape(-1, 1), y)
        y_train_pred = model.predict(X.reshape(-1, 1))
        train_mse = np.mean((y - y_train_pred) ** 2)
        train_scores.append(train_mse)

    best_degree = np.argmin(cv_means) + 1
    print(f"   Best degree by CV: {best_degree} (CV MSE = {min(cv_means):.4f})")

    fig, ax = plt.subplots(figsize=(10, 5))
    degrees_range = range(1, max_degree + 1)
    ax.plot(degrees_range, train_scores, "o-", color="#2ecc71", label="Training MSE", lw=2)
    ax.plot(degrees_range, cv_means, "s-", color="#e74c3c", label="Cross-Val MSE", lw=2)
    ax.fill_between(
        degrees_range,
        np.array(cv_means) - np.array(cv_stds),
        np.array(cv_means) + np.array(cv_stds),
        alpha=0.15,
        color="#e74c3c",
    )
    ax.axvline(best_degree, color="gray", ls="--", alpha=0.7, label=f"Best degree = {best_degree}")
    ax.set_xlabel("Polynomial Degree", fontsize=12)
    ax.set_ylabel("Mean Squared Error", fontsize=12)
    ax.set_title("Training Error vs Cross-Validation Error", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0, max(cv_means) * 1.3)
    plt.tight_layout()
    plt.savefig("project_03_cv_curve.png", dpi=150)
    plt.show()
    print("   Saved: project_03_cv_curve.png")

    print("\n   Key insight:")
    print("   • Training error always decreases as complexity grows")
    print("   • CV error decreases, hits a minimum, then INCREASES")
    print("   • The gap between them = overfitting")

    # ── Step 4: Regularization demo ────────────────────────────────────
    print_header(4, "Regularization: Ridge vs No Regularization (Degree 15)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, model_class, title in [
        (axes[0], LinearRegression(), "Degree 15 — No Regularization"),
        (axes[1], Ridge(alpha=0.1), "Degree 15 — Ridge (α=0.1)"),
    ]:
        pipe = make_pipeline(PolynomialFeatures(15), model_class)
        pipe.fit(X.reshape(-1, 1), y)
        y_pred_plot = pipe.predict(X_plot.reshape(-1, 1))

        ax.scatter(X, y, alpha=0.5, s=30, color="gray", edgecolors="k")
        ax.plot(X_plot, y_true, "k--", lw=1.5, alpha=0.5, label="True function")
        ax.plot(X_plot, y_pred_plot, color="#3498db", lw=2.5, label="Model fit")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylim(-2, 5)
        ax.legend()

    axes[0].set_ylabel("y")
    plt.tight_layout()
    plt.savefig("project_03_regularization.png", dpi=150)
    plt.show()
    print("   Saved: project_03_regularization.png")
    print("   → Ridge tames the wild overfitting of degree-15 polynomial!")

    print("\n" + "=" * 60)
    print(" ✅ PROJECT 3 COMPLETE!")
    print("    You visualized the bias-variance tradeoff hands-on.")
    print("=" * 60)


if __name__ == "__main__":
    main()
