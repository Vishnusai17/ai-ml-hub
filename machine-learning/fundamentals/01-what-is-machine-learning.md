# Day 1: What is Machine Learning?

## 🎯 Learning Objective
Understand what machine learning is, how it differs from traditional programming, and the three main categories of ML.

---

## 📖 Concept

### Traditional Programming vs Machine Learning

```
Traditional Programming:
  Input Data + Rules → Program → Output

Machine Learning:
  Input Data + Output → Algorithm → Learned Rules (Model)
```

In traditional programming, you write explicit rules. In ML, you provide data and let the algorithm **discover the rules** on its own.

### Arthur Samuel's Definition (1959)
> "Machine Learning is the field of study that gives computers the ability to learn without being explicitly programmed."

### Tom Mitchell's Formal Definition (1997)
> "A computer program is said to learn from experience **E** with respect to some task **T** and performance measure **P**, if its performance on **T**, as measured by **P**, improves with experience **E**."

**Example — Spam Filter:**
- **T** (Task): Classify emails as spam or not spam
- **P** (Performance): % of emails correctly classified
- **E** (Experience): Labeled email dataset (spam / not spam)

---

## 🗂️ Three Types of Machine Learning

### 1. Supervised Learning
The model learns from **labeled data** — every input has a known correct answer.

| Sub-type | Output | Example |
|---|---|---|
| **Classification** | Discrete label | Is this email spam? (Yes/No) |
| **Regression** | Continuous value | What will this house sell for? ($350,000) |

### 2. Unsupervised Learning
The model finds **hidden patterns** in data with **no labels**.

| Sub-type | Purpose | Example |
|---|---|---|
| **Clustering** | Group similar items | Customer segmentation |
| **Dimensionality Reduction** | Compress features | PCA for visualization |
| **Anomaly Detection** | Find outliers | Fraud detection |

### 3. Reinforcement Learning
An **agent** learns by interacting with an environment, receiving **rewards** or **penalties** for its actions.

- **Example:** A robot learning to walk, AlphaGo learning to play Go.
- **Key idea:** Trial and error + delayed rewards.

---

## 🔑 Key Terminology

| Term | Definition |
|---|---|
| **Feature** | An input variable (e.g., house size, number of bedrooms) |
| **Label / Target** | The output we are trying to predict (e.g., house price) |
| **Training Set** | The data used to teach the model |
| **Test Set** | Unseen data used to evaluate the model |
| **Model** | The learned function that maps features → labels |
| **Overfitting** | Model memorizes training data, fails on new data |
| **Underfitting** | Model is too simple to capture patterns |

---

## ✅ Quick Check

1. What is the key difference between supervised and unsupervised learning?
2. A model that perfectly predicts training data but fails on new data is an example of __________.
3. In Mitchell's definition, identify T, P, and E for a model that recommends movies.

---

## 📚 Resources
- [Andrew Ng — What is Machine Learning? (YouTube)](https://www.youtube.com/watch?v=PPLop4L2eGk)
- [Google ML Crash Course — Introduction](https://developers.google.com/machine-learning/crash-course)
- [StatQuest — ML Fundamentals Playlist](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF)

---

*Next → [Day 2: The ML Workflow — From Data to Predictions](./02-ml-workflow.md)*
