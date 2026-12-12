"""
src/calibration.py
Wrapper sérialisable scikit-learn pour Temperature Scaling multiclasse.
Réduit le Log-Loss et le Brier Score des modèles boostés (HistGradientBoosting)
tout en préservant exactement 100 % de l'Accuracy (fonction strictement monotone sur les logits).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss


class TemperatureScaledClassifier:
    """Calibration multiclasse par Temperature Scaling (Guo et al., ICML 2017)."""

    def __init__(self, base_estimator, temperature: float = 1.0) -> None:
        self.base_estimator = base_estimator
        self.temperature = float(temperature)
        self.classes_ = getattr(base_estimator, "classes_", None)

    @staticmethod
    def _scale_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
        eps = 1e-12
        log_p = np.log(np.clip(probs, eps, 1.0)) / float(temperature)
        log_p -= np.max(log_p, axis=1, keepdims=True)
        exp_p = np.exp(log_p)
        return exp_p / np.sum(exp_p, axis=1, keepdims=True)

    def fit_temperature(self, probs_val: np.ndarray, y_val: np.ndarray, classes: np.ndarray) -> float:
        self.classes_ = np.asarray(classes)

        def objective(t: float) -> float:
            scaled = self._scale_probs(probs_val, t)
            return float(log_loss(y_val, scaled, labels=self.classes_))

        res = minimize_scalar(objective, bounds=(0.25, 4.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, X) -> np.ndarray:
        raw_probs = self.base_estimator.predict_proba(X)
        return self._scale_probs(raw_probs, self.temperature)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
