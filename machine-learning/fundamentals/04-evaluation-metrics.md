# Day 4: Evaluation Metrics — Beyond Accuracy

## 🎯 Learning Objective
Understand why accuracy alone is misleading, and learn the key metrics used to evaluate classification and regression models.

---

## 📖 Why Accuracy Isn't Enough

**Scenario:** You build a fraud detection model. Out of 10,000 transactions, only 50 are fraudulent.

A model that **always predicts "not fraud"** achieves:
```
Accuracy = 9,950 / 10,000 = 99.5% ✅
Frauds caught = 0 / 50 = 0% ❌
```

99.5% accuracy — but completely useless. This is the **accuracy paradox** in imbalanced datasets.

---

## 🗂️ Classification Metrics

### The Confusion Matrix

```
                    Predicted
                 Positive  Negative
Actual Positive │  TP    │   FN    │
Actual Negative │  FP    │   TN    │
```

| Term | Meaning |
|---|---|
| **TP** (True Positive) | Correctly predicted positive |
| **FP** (False Positive) | Incorrectly predicted positive (Type I error) |
| **FN** (False Negative) | Missed a positive (Type II error) |
| **TN** (True Negative) | Correctly predicted negative |

### Core Metrics

| Metric | Formula | When to Use |
|---|---|---|
| **Precision** | TP / (TP + FP) | When false positives are costly (spam filter) |
| **Recall (Sensitivity)** | TP / (TP + FN) | When false negatives are costly (cancer screening) |
| **F1 Score** | 2 × (Precision × Recall) / (Precision + Recall) | When you need a single balanced metric |
| **Specificity** | TN / (TN + FP) | When correctly identifying negatives matters |

### Precision vs Recall Tradeoff

You can't maximize both simultaneously:
- **Raise the threshold** → Higher precision, lower recall (fewer predictions, but more confident)
- **Lower the threshold** → Higher recall, lower precision (catch more positives, but more false alarms)

### AUC-ROC Curve
The **ROC curve** plots True Positive Rate (Recall) vs False Positive Rate at every threshold.

- **AUC = 1.0** → Perfect model
- **AUC = 0.5** → Random guessing (the diagonal line)
- **AUC < 0.5** → Worse than random (model is inverted)

```python
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

y_proba = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_proba)

fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
```

---

## 🗂️ Regression Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| **MAE** (Mean Absolute Error) | mean(\|y - ŷ\|) | Average error in original units |
| **MSE** (Mean Squared Error) | mean((y - ŷ)²) | Penalizes large errors more heavily |
| **RMSE** (Root MSE) | √MSE | Same units as target, most interpretable |
| **R² Score** | 1 - (SS_res / SS_tot) | % of variance explained (1.0 = perfect) |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred, squared=False):.2f}")
print(f"R²:   {r2_score(y_test, y_pred):.3f}")
```

---

## 🔑 Key Takeaways

1. **Never rely on accuracy alone**, especially with imbalanced data.
2. **Precision** = "Of everything I predicted positive, how many were actually positive?"
3. **Recall** = "Of everything that was actually positive, how many did I catch?"
4. **AUC-ROC** is threshold-independent and great for comparing models.
5. For regression, **RMSE** is the most commonly used metric in practice.

---

## ✅ Quick Check

1. A cancer screening test should optimize for __________ (precision or recall)?
2. What does an F1 score of 0.0 mean?
3. If your R² score is 0.85, what does that tell you about the model?

---

## 📚 Resources
- [StatQuest — Confusion Matrix (YouTube)](https://www.youtube.com/watch?v=Kdsp6soqA7o)
- [StatQuest — ROC and AUC (YouTube)](https://www.youtube.com/watch?v=4jRBRDbJemM)
- [Google ML Crash Course — Classification Metrics](https://developers.google.com/machine-learning/crash-course/classification)

---

*Next → [Day 5: Linear Regression — Your First Algorithm](../algorithms/05-linear-regression.md)*
