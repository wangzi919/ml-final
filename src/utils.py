"""Shared utilities: seeding, timing, metrics, JSON I/O, and plotting helpers."""

import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)

from src.config import (
    HIDDEN_CHECK_OUT_DIR,
    MODELS_DIR,
    PART_A_OUT_DIR,
    PART_B_OUT_DIR,
    PART_C_OUT_DIR,
    SEED,
)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    """Ensure all required output and model directories exist."""
    for d in [
        MODELS_DIR,
        PART_A_OUT_DIR,
        PART_B_OUT_DIR,
        PART_C_OUT_DIR,
        HIDDEN_CHECK_OUT_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


class Timer:
    """Simple context manager to measure wall-clock execution time in seconds."""

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self.start_time


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters of a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy and Macro-F1 for classification tasks."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE and MAE for regression tasks."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def save_json(data: Any, path: Path) -> None:
    """Save dictionary or list to JSON with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    """Load JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    """Save matplotlib figure cleanly and close it to free memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
