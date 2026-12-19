"""Global configuration constants for the ML Final Project."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

PART_A_OUT_DIR = OUTPUTS_DIR / "part_a"
PART_A_REPRODUCED_OUT_DIR = OUTPUTS_DIR / "part_a_reproduced"
PART_B_OUT_DIR = OUTPUTS_DIR / "part_b"
PART_C_OUT_DIR = OUTPUTS_DIR / "part_c"
HIDDEN_CHECK_OUT_DIR = OUTPUTS_DIR / "hidden_check"

# Dataset filenames
CIFAR_TRAIN_FILE = DATA_DIR / "cifar_train.npz"
HOUSING_TRAIN_FILE = DATA_DIR / "housing_train.npz"
CLIMATE_TRAIN_FILE = DATA_DIR / "climate_train.npz"

# Reproducibility seed (required by Experiment Rules #2)
SEED = 42

# CIFAR-10 class names (index 0..9)
CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# Standardized split ratios (can be adjusted by team if documented in report)
PART_A_VAL_RATIO = 0.15
PART_A_TEST_RATIO = 0.15

PART_B_VAL_RATIO = 0.15
PART_B_TEST_RATIO = 0.15

PART_C_VAL_RATIO = 0.15
PART_C_TEST_RATIO = 0.15

# Model artifact paths (contract between training scripts and predict.py)
CIFAR_CLASSICAL_MODEL_PATH = MODELS_DIR / "cifar_classical.joblib"
CIFAR_CNN_MODEL_PATH = MODELS_DIR / "cifar_cnn.pt"
HOUSING_MODEL_PATH = MODELS_DIR / "housing_model.joblib"
CLIMATE_BUNDLE_PATH = MODELS_DIR / "climate_bundle.joblib"
CLIMATE_RNN_MODEL_PATH = MODELS_DIR / "climate_rnn.pt"
