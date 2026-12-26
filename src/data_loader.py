"""Load, validate, split and scale the tabular EchoGen dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .config import (
    DATASET_PATH,
    FEATURE_NAMES,
    LABEL_MAPPING,
    RANDOM_STATE,
    TARGET_COLUMN,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
)


def load_data(path=DATASET_PATH):
    """Read the CSV, validate its schema and remove exact duplicates."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    required = [*FEATURE_NAMES, TARGET_COLUMN]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    # Explicitly select the agreed feature order; never include the target.
    frame = frame.loc[:, required].copy()

    frame[TARGET_COLUMN] = (
        frame[TARGET_COLUMN].astype("string").str.strip().str.lower()
    )
    invalid = ~frame[TARGET_COLUMN].isin(LABEL_MAPPING)
    if invalid.any():
        raise ValueError("Dataset contains missing or unknown class labels.")

    for name in FEATURE_NAMES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if not np.isfinite(frame.loc[:, list(FEATURE_NAMES)].to_numpy()).all():
        raise ValueError("Dataset contains missing, invalid or infinite features.")

    frame = frame.drop_duplicates().reset_index(drop=True)
    if frame.empty:
        raise ValueError("Dataset contains no valid samples.")
    # After exact duplicates are removed, repeated feature vectors indicate
    # conflicting labels. Reject rather than risk leakage or guess a label.
    if frame.duplicated(subset=list(FEATURE_NAMES)).any():
        raise ValueError("Identical feature vectors have conflicting labels.")

    X = frame.loc[:, list(FEATURE_NAMES)]
    y = frame[TARGET_COLUMN].map(LABEL_MAPPING).astype(np.int32)
    if set(y.unique()) != set(LABEL_MAPPING.values()):
        raise ValueError("All configured classes must be represented.")
    return X, y


def split_data(X, y):
    """Create reproducible, stratified training/validation/test splits."""
    ratios = (TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO)
    if any(ratio <= 0 for ratio in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError("Split ratios must be positive and sum to one.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=VALIDATION_RATIO + TEST_RATIO,
        random_state=RANDOM_STATE, stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=TEST_RATIO / (VALIDATION_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE, stratify=y_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_dataset(path=DATASET_PATH):
    """Fit the scaler on training samples only; return all splits and scaler."""
    X, y = load_data(path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    return {
        "X_train": X_train_scaled.astype(np.float32),
        "X_val": scaler.transform(X_val).astype(np.float32),
        "X_test": scaler.transform(X_test).astype(np.float32),
        "y_train": y_train.to_numpy(dtype=np.int32),
        "y_val": y_val.to_numpy(dtype=np.int32),
        "y_test": y_test.to_numpy(dtype=np.int32),
        "scaler": scaler,
    }


def main():
    """Inspect prepared dataset shapes without training or saving a model."""
    dataset = prepare_dataset()
    for split in ("train", "val", "test"):
        print(f"{split}: {dataset['X_' + split].shape}")
    print("Scaler fitted on training data only.")


if __name__ == "__main__":
    main()
