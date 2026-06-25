"""
predict.py
----------
Loads the trained Decision Tree model and fitted scaler from disk,
then classifies a batch of new, unseen flower measurements.

This file demonstrates the inference step of the ML pipeline:
loading pre-saved artefacts and running predictions without
needing to retrain the model.

DecodeLabs | AI Internship — Project 2: Data Classification Using AI
"""

import os
import pickle
import numpy as np


# ---------------------------------------------------------------------------
# SECTION 1: LOAD SAVED ARTEFACTS
# ---------------------------------------------------------------------------
def load_artifacts(model_dir: str = "model_output"):
    """
    Loads the serialised model and scaler from the model_output/ directory.

    Parameters:
        model_dir (str): Path to the directory containing model.pkl
                         and scaler.pkl.

    Returns:
        tuple: (model, scaler)

    Raises:
        FileNotFoundError: If the artefact files don't exist yet
                           (i.e. main.py hasn't been run first).
    """
    model_path  = os.path.join(model_dir, "model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"\n  ERROR: Model files not found in '{model_dir}'.\n"
            "  Please run main.py first to train and save the model."
        )

    with open(model_path,  "rb") as f:
        model  = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    print("  ✔ Model loaded  from :", model_path)
    print("  ✔ Scaler loaded from :", scaler_path)
    return model, scaler


# ---------------------------------------------------------------------------
# SECTION 2: PREDICT NEW SAMPLES
# ---------------------------------------------------------------------------
def predict_new_samples(model, scaler, samples: np.ndarray,
                        label_map: dict) -> list:
    """
    Scales and classifies a batch of new flower measurements.

    Parameters:
        model     : Fitted DecisionTreeClassifier.
        scaler    : Fitted StandardScaler (trained-data statistics).
        samples   (np.ndarray): shape (n, 4) — new flower measurements.
                   Columns: sepal_length, sepal_width, petal_length, petal_width (cm).
        label_map (dict): Maps integer codes to species names.

    Returns:
        list of str: Predicted species name for each sample.
    """
    # Apply the same scaling that was used during training.
    scaled = scaler.transform(samples)

    # Run the decision tree on the scaled input.
    predictions = model.predict(scaled)

    # Convert integer predictions back to human-readable species names.
    return [label_map[p] for p in predictions]


# ---------------------------------------------------------------------------
# SECTION 3: FORMATTED PREDICTION REPORT
# ---------------------------------------------------------------------------
def print_prediction_report(samples: np.ndarray, predictions: list) -> None:
    """
    Prints a clean, table-formatted summary of each prediction.

    Parameters:
        samples     (np.ndarray): The raw (unscaled) input measurements.
        predictions (list)      : List of predicted species strings.
    """
    print("\n" + "=" * 70)
    print("  PREDICTION RESULTS")
    print("=" * 70)
    print(f"  {'#':<4} {'Sepal L':>8} {'Sepal W':>8} {'Petal L':>8} "
          f"{'Petal W':>8}   {'Predicted Class'}")
    print("  " + "─" * 65)

    for i, (sample, pred) in enumerate(zip(samples, predictions), start=1):
        sl, sw, pl, pw = sample
        print(f"  {i:<4} {sl:>8.1f} {sw:>8.1f} {pl:>8.1f} {pw:>8.1f}   → {pred}")

    print("=" * 70)
