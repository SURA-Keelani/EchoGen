"""Central configuration for EchoGen's tabular voice-feature classifier.

The legacy WAV application is a separate pipeline. Its feature extraction,
scaling and class-label mapping must be validated before reuse.
"""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "voice.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"

# New tabular model artifacts; do not overwrite the original audio model.
MODEL_PATH = MODELS_DIR / "voice_classifier.keras"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
LEGACY_AUDIO_MODEL_PATH = MODELS_DIR / "audio_classification_model.h5"
METRICS_PATH = RESULTS_DIR / "metrics.json"
HISTORY_PATH = RESULTS_DIR / "training_history.csv"

# Feature order must match the training CSV and saved preprocessing.
FEATURE_NAMES = (
    "meanfreq", "sd", "median", "Q25", "Q75", "IQR",
    "skew", "kurt", "sp.ent", "sfm", "mode", "centroid",
    "meanfun", "minfun", "maxfun", "meandom", "mindom",
    "maxdom", "dfrange", "modindx",
)
TARGET_COLUMN = "label"
NUM_FEATURES = len(FEATURE_NAMES)
INPUT_SHAPE = (NUM_FEATURES,)

# Original dataset class encoding (not a person's gender identity).
CLASS_NAMES = ("female", "male")
LABEL_MAPPING = {name: index for index, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Reproducible training defaults
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10
DROPOUT_RATE = 0.2
HIDDEN_UNITS = (128, 64, 32)
PREDICTION_THRESHOLD = 0.5
