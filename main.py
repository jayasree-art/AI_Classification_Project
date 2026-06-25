"""
main.py
-------
The project entry point. Orchestrates the full ML pipeline for
Project 2: Data Classification Using AI (Iris Dataset + Decision Tree).

Pipeline stages:
  1. Load & explore the Iris CSV dataset
  2. Preprocess: encode labels → integer codes
  3. Train-Test Split (80 / 20, stratified)
  4. Feature Scaling (StandardScaler, fit on train only)
  5. Train a Decision Tree Classifier
  6. Evaluate: Accuracy, F1 Score, Confusion Matrix, Report
  7. Save model & scaler artefacts to model_output/
  8. Predict on new, unseen flower samples

Usage:
    python main.py

DecodeLabs | AI Internship — Project 2: Data Classification Using AI
"""

import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Add the project root to sys.path so `from src.xxx import ...` works when
# running `python main.py` from any working directory.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data_loader import load_dataset, explore_dataset, preprocess
from src.train_model import (
    split_data,
    scale_features,
    train_model,
    evaluate_model,
    save_artifacts,
)
from src.predict import load_artifacts, predict_new_samples, print_prediction_report


# ---------------------------------------------------------------------------
# CONFIGURATION — tweak these without touching the pipeline code
# ---------------------------------------------------------------------------
DATASET_PATH = os.path.join(ROOT, "dataset", "iris.csv")
MODEL_DIR    = os.path.join(ROOT, "model_output")
TEST_SIZE    = 0.20   # 20 % of data held out for testing
MAX_DEPTH    = 5      # Decision Tree max depth (prevents overfitting)
RANDOM_SEED  = 42     # Reproducibility seed


def main():
    print("\n" + "█" * 55)
    print("  DecodeLabs AI Internship — Project 2")
    print("  Data Classification Using AI (Iris Dataset)")
    print("█" * 55)

    # ------------------------------------------------------------------
    # STAGE 1 & 2: Load, explore, and preprocess the dataset
    # ------------------------------------------------------------------
    df              = load_dataset(DATASET_PATH)
    explore_dataset(df)
    X, y, label_map = preprocess(df)

    # ------------------------------------------------------------------
    # STAGE 3: Split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED
    )

    # ------------------------------------------------------------------
    # STAGE 4: Scale
    # ------------------------------------------------------------------
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # ------------------------------------------------------------------
    # STAGE 5: Train
    # ------------------------------------------------------------------
    model = train_model(X_train_sc, y_train,
                        max_depth=MAX_DEPTH,
                        random_state=RANDOM_SEED)

    # ------------------------------------------------------------------
    # STAGE 6: Evaluate
    # ------------------------------------------------------------------
    metrics = evaluate_model(model, X_test_sc, y_test, label_map)

    # ------------------------------------------------------------------
    # STAGE 7: Save artefacts
    # ------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("  PHASE 6: SAVING MODEL ARTEFACTS")
    print("=" * 55)
    save_artifacts(model, scaler, output_dir=MODEL_DIR)

    # ------------------------------------------------------------------
    # STAGE 8: Predict on brand-new flower measurements
    # ------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("  PHASE 7: PREDICTING NEW SAMPLES")
    print("=" * 55)

    # These are hand-picked samples that represent each Iris species,
    # deliberately NOT taken from the training or test splits.
    # Format: [sepal_length, sepal_width, petal_length, petal_width] in cm
    new_flowers = np.array([
        [5.1, 3.5, 1.4, 0.2],   # Expected: setosa
        [6.7, 3.0, 5.2, 2.3],   # Expected: virginica
        [5.9, 3.0, 4.2, 1.5],   # Expected: versicolor
        [4.6, 3.1, 1.5, 0.2],   # Expected: setosa
        [7.2, 3.6, 6.1, 2.5],   # Expected: virginica
    ])

    loaded_model, loaded_scaler = load_artifacts(MODEL_DIR)
    predictions = predict_new_samples(loaded_model, loaded_scaler,
                                      new_flowers, label_map)
    print_prediction_report(new_flowers, predictions)

    # ------------------------------------------------------------------
    # Final summary banner
    # ------------------------------------------------------------------
    print("\n" + "█" * 55)
    print("  PIPELINE COMPLETE")
    print(f"  Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 Score  : {metrics['f1_score']:.4f}")
    print("█" * 55 + "\n")


if __name__ == "__main__":
    main()
