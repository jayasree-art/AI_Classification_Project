# Technical Report
## Project 2: Data Classification Using AI
**DecodeLabs Industrial Training Kit | Batch 2026**

---

## 1. Introduction

Artificial Intelligence has two major paradigms: rule-based (deterministic)
systems, which we built in Project 1, and learning-based (statistical)
systems, which we explore here. This report documents the design,
implementation, and evaluation of a **Supervised Machine Learning
classification pipeline** built using Python and the scikit-learn library.

The project follows the IPO (Input → Process → Output) framework from
the briefing deck: raw Iris measurements go in, the Decision Tree algorithm
processes them, and a species classification with full diagnostic metrics
comes out.

---

## 2. Problem Statement

Given a set of four physical measurements of an Iris flower — sepal
length, sepal width, petal length, and petal width (all in centimetres) —
build a model that can correctly identify which of three species the flower
belongs to:

- *Iris setosa*
- *Iris versicolor*
- *Iris virginica*

This is a **multi-class classification** problem. The challenge is to train
a model on a labelled subset of historical measurements and generalise to
new, unseen flowers it has never encountered before.

---

## 3. Dataset Description

The Iris dataset, introduced by statistician Ronald A. Fisher in 1936, is
the most widely used benchmark dataset in machine learning education.

| Property | Value |
|---|---|
| Total samples | 150 |
| Classes | 3 (setosa, versicolor, virginica) |
| Features | 4 numerical |
| Class balance | Perfectly balanced — 50 per class |
| Missing values | None |

### Features

| Feature | Unit | Description |
|---|---|---|
| sepal length | cm | Length of the outer leaf-like part |
| sepal width | cm | Width of the outer leaf-like part |
| petal length | cm | Length of the inner coloured petal |
| petal width | cm | Width of the inner coloured petal |

---

## 4. Methodology

The project implements the full supervised learning pipeline in seven
sequential stages:

### Stage 1 — Data Loading
The dataset is read from `dataset/iris.csv` into a pandas DataFrame. Basic
EDA is performed: shape inspection, class distribution count, missing-value
check, and a statistical summary (min, max, mean, std).

### Stage 2 — Preprocessing
Text class labels (`setosa`, `versicolor`, `virginica`) are encoded as
integer codes (0, 1, 2) using `pandas.Categorical`. A reverse lookup
dictionary maps codes back to names for final output. Feature columns are
separated from the label column.

### Stage 3 — Train-Test Split
Data is divided 80%/20% using `sklearn.model_selection.train_test_split`
with `shuffle=True` and `stratify=y`. Stratification ensures each class
occupies exactly one-third of both the training and test sets, preventing
class imbalance from artificially inflating metrics.

```
Total: 150 samples
  └─ Training set : 120 samples (80%)
  └─ Test set     :  30 samples (20%)
```

### Stage 4 — Feature Scaling
The four features have different natural ranges (e.g., petal width 0.1–2.5
vs. sepal length 4.3–7.9). Without scaling, a distance-sensitive classifier
would unfairly weight larger-magnitude features. `StandardScaler` transforms
each feature to have **mean = 0** and **variance = 1**.

**Critical rule:** The scaler is fitted on the *training set only*, then
applied to both train and test sets. Fitting on the full dataset before
splitting would leak test-set statistics into training — a form of data
leakage that artificially inflates reported accuracy.

### Stage 5 — Model Training
A `DecisionTreeClassifier` is trained with the following hyperparameters:

| Hyperparameter | Value | Reason |
|---|---|---|
| `criterion` | `gini` | Gini impurity — standard split criterion |
| `max_depth` | `5` | Limits tree height; prevents overfitting |
| `random_state` | `42` | Ensures reproducible tree construction |

The Decision Tree algorithm recursively splits the feature space at each
internal node by finding the threshold that minimises the Gini impurity
of the resulting child nodes, until leaves are pure or `max_depth` is
reached.

### Stage 6 — Model Evaluation
The trained model is evaluated on the 20% test split using four metrics:

- **Accuracy** — fraction of correctly classified samples.
- **F1 Score (macro)** — harmonic mean of precision and recall, averaged
  equally across all three classes. Robust to class imbalance.
- **Confusion Matrix** — shows how many samples of each true class were
  predicted as each possible class. Diagonal = correct; off-diagonal = errors.
- **Classification Report** — per-class precision, recall, F1, and support.

### Stage 7 — Inference
The trained model and scaler are serialised to `model_output/` using
`pickle`. `predict.py` loads them and classifies five new, hand-crafted
flower measurements without retraining.

---

## 5. Algorithm: Decision Tree Classifier

A Decision Tree is a tree-shaped flowchart where:
- **Internal nodes** test a single feature against a threshold.
- **Branches** represent the outcome of the test (≤ threshold / > threshold).
- **Leaf nodes** hold the final predicted class.

Training builds the tree top-down by greedily choosing, at each node, the
feature–threshold pair that most reduces the **Gini impurity** of the
resulting partitions:

```
Gini(node) = 1 − Σ pᵢ²
```

where `pᵢ` is the fraction of samples at that node belonging to class `i`.
A perfectly pure node (all samples one class) has Gini = 0.

**Prediction** for a new sample simply walks the tree from root to a leaf
by following the branching conditions, which takes O(depth) time.

**Key advantages for this project:**
- Inherently interpretable — the tree can be visualised and explained.
- Handles multi-class problems natively (no One-vs-Rest needed).
- Not sensitive to feature scale (though we scaled anyway as best practice).
- Fast training and inference on small datasets.

---

## 6. Results

### 6.1 Quantitative Metrics

| Metric | Value |
|---|---|
| Test Accuracy | **93.33%** |
| Macro F1 Score | **0.9333** |
| Test samples | 30 |

### 6.2 Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 | 10 |
| versicolor | 0.90 | 0.90 | 0.90 | 10 |
| virginica | 0.90 | 0.90 | 0.90 | 10 |
| **macro avg** | **0.93** | **0.93** | **0.93** | **30** |

### 6.3 Confusion Matrix

```
                 Predicted
                 setosa  versicolor  virginica
True setosa          10           0          0
True versicolor       0           9          1
True virginica        0           1          9
```

**Analysis:** The model classifies *setosa* with 100% accuracy, which is
expected — setosa is linearly separable from the other two species based
on petal dimensions. The two misclassifications occur between *versicolor*
and *virginica*, which are adjacent in the feature space and harder to
separate, as shown in the briefing deck's decision-boundary diagram.

### 6.4 Prediction on New Samples

| # | Sepal L | Sepal W | Petal L | Petal W | Predicted |
|---|---|---|---|---|---|
| 1 | 5.1 | 3.5 | 1.4 | 0.2 | **setosa** |
| 2 | 6.7 | 3.0 | 5.2 | 2.3 | **virginica** |
| 3 | 5.9 | 3.0 | 4.2 | 1.5 | **versicolor** |
| 4 | 4.6 | 3.1 | 1.5 | 0.2 | **setosa** |
| 5 | 7.2 | 3.6 | 6.1 | 2.5 | **virginica** |

All five predictions match the expected species, demonstrating that the
model generalises well beyond its training data.

---

## 7. Conclusion

This project successfully demonstrates the fundamental supervised learning
pipeline: loading and understanding data, engineering a clean train/test
split, scaling features, fitting a Decision Tree model, and rigorously
evaluating it with multiple metrics.

The final model achieves **93.33% accuracy** and an **F1 score of 0.9333**,
which is strong performance for a single Decision Tree without any
hyperparameter search. All five new flower measurements were classified
correctly.

The key lessons from this project are:

1. **Data quality matters first.** The pipeline's EDA step confirmed the
   Iris dataset has no missing values and perfectly balanced classes —
   which is why a simple model performs well.

2. **Data leakage is the most dangerous mistake.** Fitting the scaler only
   on training data, not the full dataset, is non-negotiable for honest
   evaluation.

3. **Accuracy alone can mislead.** The briefing deck's "accuracy mirage"
   slide is correct — the F1 Score and Confusion Matrix give a more honest
   picture, especially for imbalanced datasets.

4. **The gap between Project 1 and Project 2** is the shift from writing
   rules manually to letting the algorithm discover them from historical
   data — the foundational leap into modern AI engineering.

---

*DecodeLabs Industrial Training Kit — Artificial Intelligence, Batch 2026*
*www.decodelabs.tech | decodelabs.tech@gmail.com*
