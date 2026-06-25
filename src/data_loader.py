"""
data_loader.py
--------------
Responsible for loading the Iris dataset from CSV, performing
basic Exploratory Data Analysis (EDA), and returning clean
feature/label arrays ready for the model pipeline.

DecodeLabs | AI Internship — Project 2: Data Classification Using AI
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# SECTION 1: LOAD DATASET
# ---------------------------------------------------------------------------
def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Reads the Iris CSV file from disk and returns it as a pandas DataFrame.

    Parameters:
        filepath (str): Relative or absolute path to iris.csv.

    Returns:
        pd.DataFrame: The raw dataset with 150 rows and 5 columns.
    """
    print("=" * 55)
    print("  PHASE 1: LOADING DATASET")
    print("=" * 55)

    df = pd.read_csv(filepath)

    print(f"  ✔ File loaded        : {filepath}")
    print(f"  ✔ Total samples      : {len(df)}")
    print(f"  ✔ Total features     : {len(df.columns) - 1}  (+ 1 label column)")
    print(f"  ✔ Columns            : {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------------
def explore_dataset(df: pd.DataFrame) -> None:
    """
    Prints a concise exploration report: shape, dtypes, missing values,
    class distribution, and basic statistical summary.

    Parameters:
        df (pd.DataFrame): The raw Iris DataFrame.
    """
    print("\n  --- Dataset Shape ---")
    print(f"  Rows: {df.shape[0]}   Columns: {df.shape[1]}")

    print("\n  --- Class Distribution ---")
    counts = df["species"].value_counts()
    for species, count in counts.items():
        bar = "█" * count
        print(f"  {species:<12} : {count} samples  {bar}")

    print("\n  --- Missing Values ---")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✔ No missing values found. Dataset is clean.")
    else:
        print(missing[missing > 0])

    print("\n  --- Statistical Summary (features only) ---")
    print(df.describe().round(2).to_string())


# ---------------------------------------------------------------------------
# SECTION 3: PREPROCESS — ENCODE LABELS & RETURN X / y ARRAYS
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """
    Separates features (X) from the target label (y) and encodes the
    species names as integers so scikit-learn can consume them.

    Encoding map:
        setosa     → 0
        versicolor → 1
        virginica  → 2

    Parameters:
        df (pd.DataFrame): The raw Iris DataFrame.

    Returns:
        tuple:
            X (np.ndarray): shape (150, 4) — the four flower measurements.
            y (np.ndarray): shape (150,)  — integer class labels.
            label_map (dict): maps integer codes back to species names.
    """
    print("\n  --- Preprocessing ---")

    # Extract the four numerical feature columns as a NumPy array.
    feature_cols = [c for c in df.columns if c != "species"]
    X = df[feature_cols].values

    # Encode the text labels as integers.
    # pandas' Categorical type gives us a deterministic mapping.
    cat = pd.Categorical(df["species"])
    y = np.array(cat.codes)

    # Build a reverse-lookup dictionary: int → species name.
    label_map = dict(enumerate(cat.categories))

    print(f"  ✔ Feature matrix X : shape {X.shape}")
    print(f"  ✔ Label vector   y : shape {y.shape}")
    print(f"  ✔ Label encoding   : {label_map}")
    return X, y, label_map
