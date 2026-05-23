# Day 2: The ML Workflow — From Data to Predictions

## 🎯 Learning Objective
Understand the end-to-end pipeline every ML project follows, from raw data to a deployed model.

---

## 📖 The ML Pipeline

Every machine learning project — whether it's a Kaggle competition or a production system — follows a similar workflow:

```
1. Define the Problem
       ↓
2. Collect & Explore Data (EDA)
       ↓
3. Prepare & Clean Data
       ↓
4. Choose & Train a Model
       ↓
5. Evaluate the Model
       ↓
6. Tune & Improve
       ↓
7. Deploy & Monitor
```

---

### Step 1: Define the Problem
Before writing a single line of code, ask:
- **What am I trying to predict?** (regression vs classification)
- **What data do I have?** (structured vs unstructured, how much)
- **What metric defines success?** (accuracy? F1? RMSE?)
- **What is the baseline?** (random guessing, simple heuristic)

### Step 2: Exploratory Data Analysis (EDA)
Get to know your data before modeling.

```python
import pandas as pd

df = pd.read_csv("data.csv")

# Shape and types
print(df.shape)
print(df.dtypes)

# Missing values
print(df.isnull().sum())

# Statistical summary
print(df.describe())

# Visualize distributions
import matplotlib.pyplot as plt
df.hist(figsize=(12, 8))
plt.tight_layout()
plt.show()
```

**What to look for:**
- Missing values and their patterns
- Class imbalance (for classification)
- Outliers and skewed distributions
- Correlations between features

### Step 3: Data Preparation
Raw data is almost never ready for modeling.

| Task | Technique |
|---|---|
| Handle missing values | Imputation (mean, median, KNN) or drop |
| Encode categories | One-hot encoding, label encoding, target encoding |
| Scale features | StandardScaler (z-score), MinMaxScaler (0–1) |
| Split the data | Train / Validation / Test (typically 70/15/15 or 80/10/10) |

```python
from sklearn.model_selection import train_test_split

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

> ⚠️ **Golden Rule:** Never let the model see the test set during training. The test set simulates "the real world."

### Step 4: Choose & Train a Model

Start simple. A linear model or decision tree is a great baseline.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)
```

### Step 5: Evaluate the Model

```python
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))
```

### Step 6: Tune & Improve
- Try more complex models (Random Forest, XGBoost)
- Engineer better features
- Tune hyperparameters with `GridSearchCV` or `Optuna`
- Use cross-validation for more robust estimates

### Step 7: Deploy & Monitor
- Serialize with `joblib` or export to ONNX
- Serve via FastAPI or Flask
- Monitor for **data drift** (input distribution changes over time)

---

## 🔑 Key Takeaways

1. **EDA first, model second.** You will catch 80% of problems before training anything.
2. **Always have a baseline.** You need something to compare your model against.
3. **The test set is sacred.** Touch it only once — at the very end.
4. **Simple models first.** Complexity should be justified by measurable improvement.

---

## ✅ Quick Check

1. Why should you never tune hyperparameters on the test set?
2. What is the purpose of a validation set?
3. Name two things you should look for during EDA.

---

## 📚 Resources
- [Google ML Crash Course — Workflow](https://developers.google.com/machine-learning/crash-course)
- [Kaggle — Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

*Next → [Day 3: Train, Validation, Test & The Bias-Variance Tradeoff](./03-bias-variance-tradeoff.md)*
