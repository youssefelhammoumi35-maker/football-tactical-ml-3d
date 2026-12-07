"""
src/preprocessing.py
Transformateurs scikit-learn réutilisables (entraînement + inférence temps réel FastAPI).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Écrête chaque variable aux quantiles (low_q, high_q) appris sur le jeu d'entraînement."""

    def __init__(self, low_q: float = 0.005, high_q: float = 0.995) -> None:
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X: np.ndarray, y=None) -> "QuantileWinsorizer":
        X_arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.quantile(X_arr, self.low_q, axis=0)
        self.upper_bounds_ = np.quantile(X_arr, self.high_q, axis=0)
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def count_clipped(self, X: np.ndarray) -> int:
        X_arr = np.asarray(X, dtype=float)
        mask = (X_arr < self.lower_bounds_) | (X_arr > self.upper_bounds_)
        return int(mask.sum())
