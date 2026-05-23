# Day 3: Train, Validation, Test & The Bias-Variance Tradeoff

## 🎯 Learning Objective
Understand how to properly split data, what bias and variance mean, and why balancing them is central to building good models.

---

## 📖 Data Splitting

### Why Split?
A model that only performs well on the data it was trained on is useless. We need to test on **unseen data** to estimate real-world performance.

### The Three Splits

| Split | Purpose | Typical Size |
|---|---|---|
| **Training Set** | The model learns from this | 70–80% |
| **Validation Set** | Used to tune hyperparameters and compare models | 10–15% |
| **Test Set** | Final, one-time evaluation of the chosen model | 10–15% |

```
┌─────────────────────────────────────────────────────┐
│                    Full Dataset                     │
├──────────────────────┬───────────┬──────────────────┤
│     Training (70%)   │  Val (15%)│   Test (15%)     │
│  Model learns here   │ Tune here │ Evaluate once    │
└──────────────────────┴───────────┴──────────────────┘
```

### Cross-Validation
When you don't have enough data for a separate validation set, use **K-Fold Cross-Validation**:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
print(f"Mean accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
```

**How it works:** Split training data into K folds. Train on K-1, validate on the remaining fold. Rotate K times. Average the scores.

---

## 📖 Bias vs Variance

These are the two fundamental sources of prediction error.

### Bias (Underfitting)
- The model is **too simple** to capture the true pattern.
- **High training error**, high test error.
- Example: Fitting a straight line to a curve.

### Variance (Overfitting)
- The model is **too complex** and memorizes noise.
- **Low training error**, but high test error.
- Example: A polynomial of degree 20 that wiggles through every training point.

```
Error
  │
  │  ╲ Total Error          ╱
  │   ╲                   ╱
  │    ╲    ─────────   ╱
  │     ╲  ╱  Sweet  ╲╱
  │      ╲╱   Spot
  │      ╱╲
  │    ╱    ╲  Variance
  │  ╱       ╲──────────────
  │╱  Bias
  └───────────────────────── Model Complexity
    Simple                   Complex
```

### The Tradeoff
You cannot simultaneously minimize both:
- **Increase complexity** → Bias ↓ but Variance ↑
- **Decrease complexity** → Variance ↓ but Bias ↑

The **sweet spot** is the model complexity that minimizes **total error** (Bias² + Variance).

---

## 🛠️ How to Detect and Fix

| Problem | Symptom | Fixes |
|---|---|---|
| **High Bias** (Underfitting) | Training & test error both high | More features, more complex model, less regularization |
| **High Variance** (Overfitting) | Training error low, test error high | More data, simpler model, regularization (L1/L2), dropout, ensemble methods |

### Regularization — The Key Tool
Regularization penalizes overly complex models:

```python
from sklearn.linear_model import Ridge, Lasso

# L2 Regularization (Ridge) — shrinks all coefficients
ridge = Ridge(alpha=1.0)

# L1 Regularization (Lasso) — drives some coefficients to zero (feature selection)
lasso = Lasso(alpha=0.1)
```

---

## 🔑 Key Takeaways

1. **Always hold out a test set** that your model never sees during development.
2. **Cross-validation** gives a more robust estimate of performance than a single validation split.
3. **Underfitting** (high bias) = model is too simple → add complexity.
4. **Overfitting** (high variance) = model is too complex → regularize or get more data.
5. **The goal is generalization** — performance on data the model has never seen.

---

## ✅ Quick Check

1. Your model scores 98% on training data but 62% on test data. Is this high bias or high variance?
2. How does L1 regularization differ from L2?
3. In 5-fold cross-validation, how many times is each data point used for validation?

---

## 📚 Resources
- [StatQuest — Bias and Variance (YouTube)](https://www.youtube.com/watch?v=EuBBz3bI-aA)
- [StatQuest — Cross-Validation (YouTube)](https://www.youtube.com/watch?v=fSytzGwwBVw)
- [Andrew Ng — Diagnosing Bias vs Variance](https://www.coursera.org/learn/machine-learning)

---

*Next → [Day 4: Evaluation Metrics — Beyond Accuracy](./04-evaluation-metrics.md)*
