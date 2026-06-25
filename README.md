# Data Classification Using AI
### DecodeLabs Industrial Training Kit — Project 2 | Batch 2026

---

## 📌 Project Overview

This project implements a complete **supervised machine learning pipeline**
to classify Iris flowers into three species — *Setosa*, *Versicolor*, and
*Virginica* — using a Decision Tree Classifier trained on four physical
measurements.

Project 1 taught us to make a machine follow explicit `if-else` rules.
Project 2 takes the next step: we provide **labeled historical data** and
let the algorithm **discover the rules on its own**. This is the
fundamental shift from heuristic programming to supervised learning.

---

## 🎯 Objectives

- Load and understand a real-world, industry-standard dataset (the Iris benchmark).
- Preprocess data: encode text labels, split into train/test sets, and
  scale features to prevent distance-based bias.
- Train a **Decision Tree Classifier** using scikit-learn's three-step
  API: `instantiate → fit → predict`.
- Evaluate the model using Accuracy, F1 Score, Confusion Matrix, and a
  full per-class Classification Report.
- Save trained model artefacts to disk and reload them for inference.
- Predict the species of brand-new, unseen flower measurements.

---

## 🛠 Technologies Used

| Tool / Library | Version | Purpose |
|----------------|---------|---------|
| Python | 3.8+ | Programming language |
| scikit-learn | latest | ML algorithms, preprocessing, metrics |
| pandas | latest | CSV loading, DataFrame operations |
| NumPy | latest | Numerical array manipulation |
| pickle | stdlib | Model serialisation |

---

## 📂 Project Structure

```
AI_Classification_Project/
│
├── dataset/
│   └── iris.csv               # 150-sample Iris benchmark dataset
│
├── src/
│   ├── __init__.py            # Makes src/ a Python package
│   ├── data_loader.py         # Load CSV, EDA, label encoding
│   ├── train_model.py         # Split, scale, train, evaluate, save
│   └── predict.py             # Load saved model, predict new samples
│
├── model_output/              # Created automatically on first run
│   ├── model.pkl              # Serialised Decision Tree
│   └── scaler.pkl             # Fitted StandardScaler
│
├── main.py                    # Pipeline entry point — run this file
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation (this file)
└── report.md                  # Technical project report
```

---

## ⚙️ Installation Steps

**Requirements:** Python 3.8 or higher and `pip`.

**1. Extract the project folder and open a terminal inside it:**
```bash
cd AI_Classification_Project
```

**2. (Recommended) Create and activate a virtual environment:**
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**3. Install all dependencies:**
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

Run the complete pipeline with a single command:

```bash
python main.py
```

This executes all 7 stages automatically:
loading → EDA → preprocessing → split → scale → train → evaluate → save → predict.

---

## 📊 Sample Output

```
███████████████████████████████████████████████████████
  DecodeLabs AI Internship — Project 2
  Data Classification Using AI (Iris Dataset)
███████████████████████████████████████████████████████

  PHASE 1: LOADING DATASET
  ✔ Total samples      : 150
  ✔ Total features     : 4

  --- Class Distribution ---
  setosa       : 50 samples  ██████████████████████████
  versicolor   : 50 samples  ██████████████████████████
  virginica    : 50 samples  ██████████████████████████

  PHASE 2: TRAIN-TEST SPLIT
  ✔ Training samples   : 120  (80%)
  ✔ Testing  samples   : 30   (20%)

  PHASE 5: MODEL EVALUATION
  Accuracy   : 93.33%
  F1 Score   : 0.9333

  Confusion Matrix
  ─────────────────────────────────────────
                  setosa  versicolor  virginica
  True setosa         10           0          0
  True versicolor      0           9          1
  True virginica       0           1          9

  PREDICTION RESULTS
  ═══════════════════════════════════════════
  #    Sepal L  Sepal W  Petal L  Petal W   Predicted Class
  1        5.1      3.5      1.4      0.2   → setosa
  2        6.7      3.0      5.2      2.3   → virginica
  3        5.9      3.0      4.2      1.5   → versicolor
  4        4.6      3.1      1.5      0.2   → setosa
  5        7.2      3.6      6.1      2.5   → virginica

  PIPELINE COMPLETE
  Accuracy  : 93.33%
  F1 Score  : 0.9333
```

---

## 🚀 Ideas for Extension

- Compare Decision Tree with KNN, Random Forest, or SVM to see which
  performs best on this dataset.
- Plot the decision tree visually using `sklearn.tree.plot_tree`.
- Use cross-validation (`cross_val_score`) instead of a single split for
  more robust accuracy estimates.
- Build a small Flask web app (like Project 1) to serve predictions via a
  form where users enter flower measurements and get a species back.

---

## 🏷 Credits

Built as part of the **DecodeLabs Industrial Training Kit — Artificial
Intelligence, Batch 2026, Project 2: Data Classification Using AI.**

- 🌎 www.decodelabs.tech
- ✉ decodelabs.tech@gmail.com
