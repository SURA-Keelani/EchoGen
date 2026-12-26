"""Predict dataset labels from the same tabular features used for training.

This is not a WAV classifier and cannot determine a person's gender identity.
Only use features computed with the original dataset's definitions and units.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import (
    CLASS_NAMES,
    FEATURE_NAMES,
    MODEL_PATH,
    NUM_FEATURES,
    PREDICTION_THRESHOLD,
    SCALER_PATH,
)


def load_artifacts():
    """Load the model and scaler created by the trusted training pipeline."""
    for path in (MODEL_PATH, SCALER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path}. Run src.train first.")

    from tensorflow import keras

    scaler = joblib.load(SCALER_PATH)
    if tuple(getattr(scaler, "feature_names_in_", ())) != FEATURE_NAMES:
        raise ValueError("Saved scaler feature order does not match configuration.")

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    if tuple(model.input_shape[1:]) != (NUM_FEATURES,):
        raise ValueError("Saved model input shape does not match configuration.")
    return model, scaler


def prepare_features(frame):
    """Validate and arrange input columns in the fixed training order."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Input contains no samples.")
    if frame.columns.has_duplicates:
        raise ValueError("Input contains duplicate column names.")
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    features = frame.loc[:, list(FEATURE_NAMES)].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Input features must be finite numeric values.")
    return features


def predict_features(model, scaler, frame):
    """Return model scores and dataset labels for each input row.

    Scores are sigmoid outputs, not calibrated confidence estimates.
    Out-of-training-range values are flagged, not silently clipped.
    """
    features = prepare_features(frame)
    if tuple(getattr(scaler, "feature_names_in_", ())) != FEATURE_NAMES:
        raise ValueError("Saved scaler feature order does not match configuration.")
    values = features.to_numpy()
    outside_range = (
        (values < scaler.data_min_) | (values > scaler.data_max_)
    ).any(axis=1)

    inputs = scaler.transform(features).astype(np.float32)
    raw = np.asarray(model.predict(inputs, verbose=0))
    if raw.shape != (len(features), 1):
        raise ValueError(f"Unexpected model output shape: {raw.shape}")
    scores = raw[:, 0]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Model output is not a valid probability.")

    indices = (scores >= PREDICTION_THRESHOLD).astype(np.int32)
    return pd.DataFrame(
        {
            "predicted_dataset_label": [CLASS_NAMES[i] for i in indices],
            "positive_label_score": scores,
            "outside_training_range": outside_range,
        },
        index=features.index,
    )


def predict_csv(path):
    """Read a feature CSV and return model outputs without modifying the input."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a feature CSV, not a raw audio file.")
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    frame = pd.read_csv(path)
    model, scaler = load_artifacts()
    return predict_features(model, scaler, frame)


def main():
    parser = argparse.ArgumentParser(
        description="Predict EchoGen dataset labels from precomputed features."
    )
    parser.add_argument("--csv", required=True, type=Path, help="Feature CSV.")
    args = parser.parse_args()
    if args.csv.suffix.lower() != ".csv":
        parser.error("--csv requires a feature CSV, not a WAV file.")
    try:
        results = predict_csv(args.csv)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(results.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
