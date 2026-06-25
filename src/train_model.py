"""
train_model.py
--------------
Handles the full supervised-learning training pipeline:
  1. Train-Test Split (80 / 20)
  2. Feature Scaling via StandardScaler
  3. Model Training — Decision Tree Classifier
  4. Model Evaluation — Accuracy, F1 Score, Confusion Matrix,
     and full Classification Report
  5. Saving the trained model + scaler to disk (model_output/)

DecodeLabs | AI Internship — Project 2: Data Classification Using AI
"""

import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ---------------------------------------------------------------------------
# SECTION 1: TRAIN-TEST SPLIT
# ---------------------------------------------------------------------------
def split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
               random_state: int = 42):
    """
    Splits features and labels into training and testing subsets.

    Parameters:
        X            (np.ndarray): Feature matrix.
        y            (np.ndarray): Label vector.
        test_size    (float)     : Fraction reserved for testing (default 20%).
        random_state (int)       : Seed for reproducibility.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    print("\n" + "=" * 55)
    print("  PHASE 2: TRAIN-TEST SPLIT")
    print("=" * 55)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,           # Randomise before splitting to remove order bias.
        stratify=y              # Ensure each class is proportionally represented.
    )

    print(f"  ✔ Total samples      : {len(X)}")
    print(f"  ✔ Training samples   : {len(X_train)}  ({100*(1-test_size):.0f}%)")
    print(f"  ✔ Testing  samples   : {len(X_test)}   ({100*test_size:.0f}%)")
    print(f"  ✔ Shuffle            : True   (removes order bias)")
    print(f"  ✔ Stratify           : True   (balanced class split)")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# SECTION 2: FEATURE SCALING
# ---------------------------------------------------------------------------
def scale_features(X_train: np.ndarray, X_test: np.ndarray):
    """
    Standardises features so every dimension has mean=0 and variance=1.

    IMPORTANT: The scaler is *fit only on the training set* to prevent
    data leakage. The test set is transformed using the training statistics.

    Parameters:
        X_train (np.ndarray): Training feature matrix.
        X_test  (np.ndarray): Testing feature matrix.

    Returns:
        tuple: X_train_scaled, X_test_scaled, fitted_scaler
    """
    print("\n" + "=" * 55)
    print("  PHASE 3: FEATURE SCALING (StandardScaler)")
    print("=" * 55)

    scaler = StandardScaler()

    # Fit on training data ONLY — then transform both sets.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("  ✔ Scaler fitted on training data only (no data leakage).")
    print(f"  ✔ Training mean (post-scale) : {X_train_scaled.mean(axis=0).round(2)}")
    print(f"  ✔ Training std  (post-scale) : {X_train_scaled.std(axis=0).round(2)}")
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# SECTION 3: TRAIN THE MODEL
# ---------------------------------------------------------------------------
def train_model(X_train: np.ndarray, y_train: np.ndarray,
                max_depth: int = 5, random_state: int = 42):
    """
    Instantiates and trains a Decision Tree Classifier.

    A Decision Tree splits the feature space at each node by finding the
    threshold that best separates the classes (using Gini impurity by
    default). max_depth limits the tree height to prevent overfitting.

    Parameters:
        X_train      (np.ndarray): Scaled training features.
        y_train      (np.ndarray): Training labels.
        max_depth    (int)        : Maximum depth of the tree.
        random_state (int)        : Seed for reproducibility.

    Returns:
        DecisionTreeClassifier: The fitted model.
    """
    print("\n" + "=" * 55)
    print("  PHASE 4: TRAINING — Decision Tree Classifier")
    print("=" * 55)

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion="gini",       # Gini impurity — the standard split criterion.
        random_state=random_state
    )

    model.fit(X_train, y_train)

    print(f"  ✔ Algorithm          : Decision Tree (criterion=gini)")
    print(f"  ✔ Max tree depth     : {max_depth}")
    print(f"  ✔ Training complete  : model fitted on {len(X_train)} samples")
    return model


# ---------------------------------------------------------------------------
# SECTION 4: EVALUATE THE MODEL
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   label_map: dict) -> dict:
    """
    Runs the fitted model against the held-out test set and computes:
      - Accuracy
      - F1 Score (macro-averaged across all 3 classes)
      - Confusion Matrix
      - Full per-class Classification Report

    Parameters:
        model     : Fitted scikit-learn estimator.
        X_test    (np.ndarray): Scaled test features.
        y_test    (np.ndarray): True test labels.
        label_map (dict)      : Maps int codes → species names.

    Returns:
        dict: {'accuracy', 'f1_score', 'confusion_matrix', 'y_pred'}
    """
    print("\n" + "=" * 55)
    print("  PHASE 5: MODEL EVALUATION")
    print("=" * 55)

    y_pred = model.predict(X_test)

    # Core metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average="macro")
    cm       = confusion_matrix(y_test, y_pred)

    class_names = [label_map[i] for i in sorted(label_map)]
    report      = classification_report(y_test, y_pred, target_names=class_names)

    # --- Pretty-print the confusion matrix ---
    print(f"\n  Accuracy   : {accuracy * 100:.2f}%")
    print(f"  F1 Score   : {f1:.4f}  (macro average)")

    print("\n  Confusion Matrix")
    print("  " + "─" * 38)
    header = "  {:>14}".format("") + "".join(f"{n:>12}" for n in class_names)
    print(header)
    for i, row in enumerate(cm):
        label = f"  True {class_names[i]:<9}"
        vals  = "".join(f"{v:>12}" for v in row)
        print(label + vals)
    print("  " + "─" * 38)
    print("\n  Full Classification Report")
    print("  " + "─" * 38)
    for line in report.splitlines():
        print("  " + line)

    return {
        "accuracy": accuracy,
        "f1_score": f1,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# SECTION 5: SAVE MODEL & SCALER
# ---------------------------------------------------------------------------
def save_artifacts(model, scaler, output_dir: str = "model_output") -> None:
    """
    Serialises the trained model and fitted scaler to disk using pickle,
    so they can be loaded later for prediction without re-training.

    Parameters:
        model      : Fitted DecisionTreeClassifier.
        scaler     : Fitted StandardScaler.
        output_dir (str): Directory where artefacts are saved.
    """
    os.makedirs(output_dir, exist_ok=True)

    model_path  = os.path.join(output_dir, "model.pkl")
    scaler_path = os.path.join(output_dir, "scaler.pkl")

    with open(model_path,  "wb") as f:
        pickle.dump(model,  f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\n  ✔ Model  saved to   : {model_path}")
    print(f"  ✔ Scaler saved to   : {scaler_path}")
