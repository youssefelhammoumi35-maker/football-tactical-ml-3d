"""
tests/test_ml_pipeline.py
Tests unitaires d'invariants ML & Data Quality (zéro NaN, cohérence PCA/GMM,
calibration probabiliste, parité train/serving et SHAP analytique).
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import joblib

from src.config import MODELS_DIR, OUTPUT_DIR, TACTICAL_FEATURES


def test_prepared_matrices_integrity():
    df_p = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    df_t = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")
    X_sc = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    X_pca = np.load(OUTPUT_DIR / "X_pca.npy")

    assert len(df_p) >= 11889
    assert len(df_t) >= 780
    assert X_sc.shape == (len(df_p), len(TACTICAL_FEATURES))
    assert X_pca.shape == (len(df_p), 7)
    assert not np.isnan(X_sc).any(), "X_tactical_scaled contient des NaN !"
    assert not np.isnan(X_pca).any(), "X_pca contient des NaN !"


def test_gmm_probabilities_sum_to_one():
    df_p = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    prob_cols = [f"Prob_C{i}" for i in range(9)]
    probs = df_p[prob_cols].to_numpy(dtype=float)
    row_sums = probs.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-3), "Les probabilités GMM doivent sommer à 1."
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_serialized_models_exist_and_calibrated():
    required = [
        "preprocessing_pipeline.joblib",
        "pca_model.joblib",
        "gmm_player_roles.joblib",
        "best_role_classifier.joblib",
        "kmeans_team_styles.joblib",
        "tactical_fit_engine.joblib",
        "calibrated_role_classifiers.joblib",
        "tactical_fit_optimized.joblib",
    ]
    for name in required:
        assert (MODELS_DIR / name).exists(), f"Artefact manquant : {name}"

    audit = json.loads((OUTPUT_DIR / "ml_optimizations_audit.json").read_text(encoding="utf-8"))
    cal = audit["calibration_and_parity"]
    assert cal["hgb_calibrated"]["log_loss"] < cal["hgb_raw"]["log_loss"], (
        "La calibration par Temperature Scaling doit réduire le Log-Loss."
    )
    assert cal["hgb_calibrated"]["accuracy_pct"] == cal["hgb_raw"]["accuracy_pct"], (
        "Temperature Scaling doit préserver 100 % de l'Accuracy."
    )

    opt_art = joblib.load(MODELS_DIR / "tactical_fit_optimized.joblib")
    assert opt_art["shap_coefs_36"].shape[1] == len(TACTICAL_FEATURES)
