"""Dataset loading and leak-free splitting utilities for Parts A, B, and C."""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    CIFAR_TRAIN_FILE,
    CLIMATE_TRAIN_FILE,
    HOUSING_TRAIN_FILE,
    PART_A_TEST_RATIO,
    PART_A_VAL_RATIO,
    PART_B_TEST_RATIO,
    PART_B_VAL_RATIO,
    PART_C_TEST_RATIO,
    PART_C_VAL_RATIO,
    SEED,
)


def _check_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"找不到資料檔: {path}\n"
            "請將助教提供的 *.npz 資料檔放入 data/ 資料夾中。"
        )


def load_cifar(path: Path = CIFAR_TRAIN_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Load CIFAR-10 training archive (X: uint8 (N,32,32,3), y: int (N,))."""
    _check_file(path)
    data = np.load(path)
    return data["X"], data["y"]


def split_cifar(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = PART_A_VAL_RATIO,
    test_ratio: float = PART_A_TEST_RATIO,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train / validation / held-out test split for CIFAR-10."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=seed
    )
    relative_val = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val,
        stratify=y_train_val,
        random_state=seed,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_housing(
    path: Path = HOUSING_TRAIN_FILE,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load California Housing training archive (X, y, feature_names)."""
    _check_file(path)
    data = np.load(path, allow_pickle=True)
    feature_names = (
        [str(x) for x in data["feature_names"]]
        if "feature_names" in data
        else [f"f{i}" for i in range(data["X"].shape[1])]
    )
    return data["X"], data["y"], feature_names


def split_housing(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = PART_B_VAL_RATIO,
    test_ratio: float = PART_B_TEST_RATIO,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation / held-out test split for California Housing."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed
    )
    relative_val = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=relative_val, random_state=seed
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_climate(path: Path = CLIMATE_TRAIN_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Load Jena Climate training archive (X: (N,72,14), y: (N,))."""
    _check_file(path)
    data = np.load(path)
    return data["X"], data["y"]


def split_climate_time_order(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = PART_C_VAL_RATIO,
    test_ratio: float = PART_C_TEST_RATIO,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Chronological (non-random) train / val / held-out test split for time series."""
    n = len(X)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    split_info = {
        "total_samples": n,
        "train_range": [0, n_train],
        "val_range": [n_train, n_train + n_val],
        "test_range": [n_train + n_val, n],
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, split_info
