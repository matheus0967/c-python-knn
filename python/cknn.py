"""Python API for the C k-nearest neighbours core (see src/cknn.c).

The heavy work (distance computation and voting) runs in C; Python only
validates input, marshals arrays through ctypes, and offers a friendly
scikit-learn-style interface:

    from cknn import KNNClassifier
    clf = KNNClassifier(k=3).fit([[0, 0], [10, 10]], [0, 1])
    clf.predict([[1, 1], [9, 8]])  # -> [0, 1]
"""
from __future__ import annotations

import ctypes
import math
import platform
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _library_path() -> Path:
    system = platform.system()
    name = {"Windows": "cknn.dll", "Darwin": "libcknn.dylib"}.get(system, "libcknn.so")
    return _ROOT / "build" / name


def _load_library() -> ctypes.CDLL:
    path = _library_path()
    if not path.exists():
        raise RuntimeError(
            f"C library not found at {path}. Build it first: python build.py"
        )
    lib = ctypes.CDLL(str(path))
    lib.cknn_predict.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.cknn_predict.restype = ctypes.c_int
    lib.cknn_distance.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.cknn_distance.restype = ctypes.c_double
    return lib


def _check_row(row, n_features: int, name: str) -> list[float]:
    values = [float(v) for v in row]
    if len(values) != n_features:
        raise ValueError(f"{name} has {len(values)} features, expected {n_features}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} contains NaN or infinite values")
    return values


class KNNClassifier:
    """k-nearest neighbours classifier backed by the C core."""

    def __init__(self, k: int = 3) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k
        self._lib = _load_library()
        self._train: list[list[float]] = []
        self._labels: list[int] = []
        self._n_features = 0

    def fit(self, X, y) -> "KNNClassifier":
        rows = [list(row) for row in X]
        labels = [int(label) for label in y]
        if not rows:
            raise ValueError("X must contain at least one sample")
        if len(rows) != len(labels):
            raise ValueError("X and y must have the same length")
        if self.k > len(rows):
            raise ValueError(f"k={self.k} is larger than the {len(rows)} training samples")
        n_features = len(rows[0])
        if n_features == 0:
            raise ValueError("samples must have at least one feature")
        self._train = [_check_row(row, n_features, "training sample") for row in rows]
        self._labels = labels
        self._n_features = n_features
        # Marshal the training data into C arrays once, here in fit().
        # Rebuilding them on every prediction made the C core slower
        # than pure Python in the benchmark; caching them is the fix.
        flat = [v for row in self._train for v in row]
        self._train_c = (ctypes.c_double * len(flat))(*flat)
        self._labels_c = (ctypes.c_int * len(labels))(*labels)
        return self

    def predict_one(self, query) -> int:
        if not self._train:
            raise RuntimeError("call fit() before predict()")
        values = _check_row(query, self._n_features, "query")
        query_c = (ctypes.c_double * len(values))(*values)
        label = self._lib.cknn_predict(
            self._train_c, self._labels_c, len(self._train),
            self._n_features, query_c, self.k,
        )
        if label == -1:
            raise ValueError("C core rejected the input")
        return label

    def predict(self, X) -> list[int]:
        return [self.predict_one(row) for row in X]

    def score(self, X, y) -> float:
        labels = [int(label) for label in y]
        predictions = self.predict(X)
        if not labels:
            raise ValueError("y must not be empty")
        correct = sum(1 for p, t in zip(predictions, labels) if p == t)
        return correct / len(labels)
