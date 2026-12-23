"""Data loading utilities for PneumoniaMNIST (MedMNIST v2, official split)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import medmnist
from medmnist import INFO
import numpy as np


DATASET_FLAG = "pneumoniamnist"


def load_pneumoniamnist(
    data_dir: str | Path = "data",
    size: int = 28,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    dict,
]:
    """Load the official train, validation, and test splits of PneumoniaMNIST.

    Args:
        data_dir: Directory where the dataset will be downloaded/cached.
        size: Image spatial resolution (default 28x28, official MedMNIST v2).

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), info_dict
        where X arrays have shape (N, H, W) uint8 and y arrays have shape (N,) int64.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    info = INFO[DATASET_FLAG]
    data_class = getattr(medmnist, info["python_class"])

    train_ds = data_class(split="train", download=True, root=str(data_path), size=size)
    val_ds = data_class(split="val", download=True, root=str(data_path), size=size)
    test_ds = data_class(split="test", download=True, root=str(data_path), size=size)

    X_train = np.asarray(train_ds.imgs, dtype=np.uint8)
    y_train = np.asarray(train_ds.labels, dtype=np.int64).ravel()

    X_val = np.asarray(val_ds.imgs, dtype=np.uint8)
    y_val = np.asarray(val_ds.labels, dtype=np.int64).ravel()

    X_test = np.asarray(test_ds.imgs, dtype=np.uint8)
    y_test = np.asarray(test_ds.labels, dtype=np.int64).ravel()

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), info
