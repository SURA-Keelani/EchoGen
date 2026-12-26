"""Build EchoGen's DNN for the tabular acoustic-feature dataset.

This model learns the two labels in voice.csv, not a person's gender
identity. It is not interchangeable with a raw-WAV feature pipeline.
"""

from .config import (
    DROPOUT_RATE,
    HIDDEN_UNITS,
    INPUT_SHAPE,
    LEARNING_RATE,
    RANDOM_STATE,
)


def build_model():
    """Create and compile a fresh binary classifier with Keras."""
    from tensorflow import keras

    keras.utils.set_random_seed(RANDOM_STATE)

    layers = [keras.Input(shape=INPUT_SHAPE, name="voice_features")]
    for units in HIDDEN_UNITS:
        layers.append(keras.layers.Dense(units, activation="relu"))
        layers.append(keras.layers.Dropout(DROPOUT_RATE))
    layers.append(keras.layers.Dense(1, activation="sigmoid", name="probability"))

    model = keras.Sequential(layers, name="echogen_dnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def main():
    """Display the architecture without training or saving weights."""
    build_model().summary()


if __name__ == "__main__":
    main()
