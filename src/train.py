"""Train and save the EchoGen tabular voice-feature classifier."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from .config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    HISTORY_PATH,
    MODEL_PATH,
    SCALER_PATH,
)
from .data_loader import prepare_dataset
from .models import build_model


def train_model(epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Train on the training split and select the model by validation loss."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive integers.")

    from tensorflow import keras

    dataset = prepare_dataset()
    model = build_model()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Stage new artifacts first so that a failed fit does not replace the
    # previous model or scaler. The original H5 model is never touched.
    with TemporaryDirectory(dir=MODEL_PATH.parent) as model_tmp, \
         TemporaryDirectory(dir=HISTORY_PATH.parent) as results_tmp:
        checkpoint_path = Path(model_tmp) / "best.keras"
        scaler_tmp = Path(model_tmp) / "scaler.joblib"
        history_tmp = Path(results_tmp) / "training_history.csv"

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.TerminateOnNaN(),
        ]

        history = model.fit(
            dataset["X_train"],
            dataset["y_train"],
            validation_data=(dataset["X_val"], dataset["y_val"]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        if not checkpoint_path.is_file():
            raise RuntimeError("Training did not produce a valid checkpoint.")
        if not all(pd.Series(history.history[key]).notna().all()
                   for key in ("loss", "val_loss")):
            raise RuntimeError("Training produced missing loss values.")
        # Reject non-finite losses, including both NaN and infinity.
        import numpy as np
        if not all(np.isfinite(history.history[key]).all()
                   for key in ("loss", "val_loss")):
            raise RuntimeError("Training produced non-finite loss values.")

        joblib.dump(dataset["scaler"], scaler_tmp)
        history_df = pd.DataFrame(history.history)
        history_df.insert(0, "epoch", range(1, len(history_df) + 1))
        history_df.to_csv(history_tmp, index=False)

        checkpoint_path.replace(MODEL_PATH)
        scaler_tmp.replace(SCALER_PATH)
        history_tmp.replace(HISTORY_PATH)

    print(f"Best model saved: {MODEL_PATH}")
    print(f"Training scaler saved: {SCALER_PATH}")
    print(f"Training history saved: {HISTORY_PATH}")
    print("The test split was not used for model selection.")
    return history


def main():
    parser = argparse.ArgumentParser(
        description="Train the EchoGen DNN on tabular acoustic features."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    train_model(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
