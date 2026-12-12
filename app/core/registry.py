"""
app/core/registry.py
Registre centralisé (Singleton) chargeant une seule fois les artefacts .joblib,
les matrices NumPy/Pandas préparées et les moteurs d'inférence ML.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler as SkScaler

from src.config import (
    FEATURE_LABELS_FR,
    MODELS_DIR,
    OUTPUT_DIR,
    TACTICAL_FEATURES,
)
from src.player_clustering import RADAR_FEATURES
from src.tactical_fit import TacticalFitEngine

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

SIMULATOR_SLIDER_FEATURES: list[dict] = [
    {"key": "Expected_npxG_p90", "label": "npxG / 90", "group": "Offensif", "step": 0.02},
    {"key": "Standard_Sh/90", "label": "Tirs / 90", "group": "Offensif", "step": 0.1},
    {"key": "SCA_SCA_p90", "label": "Création (SCA / 90)", "group": "Offensif", "step": 0.1},
    {"key": "Expected_xAG_p90", "label": "xAG / 90", "group": "Offensif", "step": 0.02},
    {"key": "Progression_PrgC_p90", "label": "Conduites prog. / 90", "group": "Progression", "step": 0.1},
    {"key": "Progression_PrgP_p90", "label": "Passes prog. / 90", "group": "Progression", "step": 0.2},
    {"key": "Take-Ons_Att_p90", "label": "Dribbles tentés / 90", "group": "Progression", "step": 0.1},
    {"key": "Total_Cmp_p90", "label": "Passes réussies / 90", "group": "Distribution", "step": 1.0},
    {"key": "Pass Types_Crs_p90", "label": "Centres / 90", "group": "Distribution", "step": 0.1},
    {"key": "Touches_Def 3rd_p90", "label": "Touches tiers déf. / 90", "group": "Défense", "step": 0.5},
    {"key": "Tkl_Mid 3rd_p90", "label": "Tacles tiers médian / 90", "group": "Défense", "step": 0.05},
    {"key": "Clr__p90", "label": "Dégagements / 90", "group": "Défense", "step": 0.1},
]

PITCH_ROLE_POSITIONS: dict[int, dict[str, float]] = {
    1: {"x": -0.68, "z": -0.18},  # DC Stoppeur
    8: {"x": -0.60, "z": 0.22},   # DC Relanceur
    0: {"x": -0.35, "z": -0.66},  # Latéral Défensif
    4: {"x": -0.18, "z": -0.05},  # Sentinelle
    5: {"x": 0.04, "z": 0.25},    # Métronome
    7: {"x": 0.25, "z": -0.58},   # Meneur / Créateur & Piston
    6: {"x": 0.42, "z": 0.35},    # Ailier / MO Liaison
    3: {"x": 0.65, "z": -0.42},   # Ailier Percutant
    2: {"x": 0.78, "z": 0.05},    # Buteur / Pivot
}


class ModelRegistry:
    """Conteneur unique pour tous les modèles ML et tables de données en mémoire."""

    def __init__(self) -> None:
        self.started_at = time.time()

        # 1. Artefacts .joblib
        prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
        pca_art = joblib.load(MODELS_DIR / "pca_model.joblib")
        gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
        best_clf_art = joblib.load(MODELS_DIR / "best_role_classifier.joblib")
        team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
        fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")
        style_aff_art = joblib.load(MODELS_DIR / "style_affinity_model.joblib")

        self.preprocess_pipeline = prep_art["pipeline"]
        self.feature_medians: dict[str, float] = prep_art["feature_medians"]
        self.feature_p05: dict[str, float] = prep_art["feature_p05"]
        self.feature_p95: dict[str, float] = prep_art["feature_p95"]

        self.pca_model = pca_art["pca"]
        self.gmm_model = gmm_art["gmm"]
        self.best_supervised_clf = best_clf_art["model"]
        self.best_supervised_name: str = best_clf_art["model_name"]
        self.style_affinity_clf = style_aff_art["style_affinity_model"]
        self.role_meta: dict[int, dict] = gmm_art["role_metadata"]
        self.hyb_max_p1: float = gmm_art["hybrid_thresholds"]["max_p1"]
        self.hyb_min_p2: float = gmm_art["hybrid_thresholds"]["min_p2"]
        self.style_meta: dict[int, dict] = team_art["style_metadata"]
        self.raw_centroids = gmm_art["raw_centroids"]

        # 2. Datasets et matrices pré-calculées
        self.df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
        self.x_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
        self.x_pca = np.load(OUTPUT_DIR / "X_pca.npy")
        self.df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")

        # 3. Rapports d'audit & benchmarks JSON
        self.pca_summary = self._load_json(OUTPUT_DIR / "pca_summary.json")
        self.clustering_benchmark = self._load_json(OUTPUT_DIR / "clustering_benchmark.json")
        self.validation_summary = self._load_json(OUTPUT_DIR / "validation_summary.json")
        self.team_styles_summary = self._load_json(OUTPUT_DIR / "team_styles_summary.json")
        self.tactical_fit_benchmark = self._load_json(OUTPUT_DIR / "tactical_fit_benchmark.json", required=False)
        self.tm_audit = self._load_json(OUTPUT_DIR / "transfermarkt_enrichment_audit.json", required=False)
        self.feature_labels_fr = FEATURE_LABELS_FR

        # 4. Moteur Tactical Fit & modèles complémentaires live
        self.fit_engine = TacticalFitEngine(
            df_players=self.df_players,
            X_scaled=self.x_scaled,
            df_teams=self.df_teams,
            role_metadata=self.role_meta,
            style_metadata=self.style_meta,
            feature_weights=fit_art["feature_weights"],
        )

        x_raw_all = self.df_players[TACTICAL_FEATURES].to_numpy(dtype=float)
        y_role_all = self.df_players["Cluster_ID"].to_numpy(dtype=int)
        self.lr_role_clf = SkPipeline(
            [("sc", SkScaler()), ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=42))]
        )
        self.lr_role_clf.fit(x_raw_all, y_role_all)

        prob_cols_9 = [f"Prob_C{i}" for i in range(len(self.role_meta))]
        x_sup_all = np.hstack([self.x_scaled, self.df_players[prob_cols_9].to_numpy(dtype=float)])
        self.player_style_probs = self.style_affinity_clf.predict_proba(x_sup_all)
        self.style_affinity_classes = list(self.style_affinity_clf.classes_)

        # 5. Index rapides & presets simulateur
        self.ordered_role_ids = sorted(self.role_meta.keys(), key=lambda c: self.role_meta[c]["order"])
        self.ordered_style_ids = sorted(self.style_meta.keys(), key=lambda s: self.style_meta[s]["order"])
        self.feat_index = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
        self.radar_feat_keys = [f for f, _ in RADAR_FEATURES]
        self.radar_feat_labels = [lbl.replace("\n", " ") for _, lbl in RADAR_FEATURES]

        self.simulator_presets: dict[str, dict[str, float]] = {
            "Buteur / Pivot (C2)": self._centroid_preset(2),
            "Ailier Percutant (C3)": self._centroid_preset(3),
            "Meneur / Piston (C7)": self._centroid_preset(7),
            "Métronome / Regista (C5)": self._centroid_preset(5),
            "Sentinelle (C4)": self._centroid_preset(4),
            "DC Relanceur (C8)": self._centroid_preset(8),
            "DC Stoppeur (C1)": self._centroid_preset(1),
            "Hybride Box-to-Box (50/50)": {
                s["key"]: round(0.5 * (float(self.raw_centroids[4][s["key"]]) + float(self.raw_centroids[5][s["key"]])), 2)
                for s in SIMULATOR_SLIDER_FEATURES
            },
        }

    @staticmethod
    def _load_json(path: Path, required: bool = True) -> Optional[dict]:
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Fichier requis introuvable : {path}")
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _centroid_preset(self, cluster_id: int) -> dict[str, float]:
        return {s["key"]: round(float(self.raw_centroids[cluster_id][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES}

    def player_radar_payload(self, idx: int) -> dict:
        row = self.df_players.iloc[idx]
        z_vec = self.x_scaled[idx]
        return {
            "labels": self.radar_feat_labels,
            "keys": self.radar_feat_keys,
            "z_values": [round(float(z_vec[self.feat_index[f]]), 3) for f in self.radar_feat_keys],
            "raw_values": [round(float(row[f]), 3) for f in self.radar_feat_keys],
        }

    def player_probabilities(self, idx: int) -> list[dict]:
        row = self.df_players.iloc[idx]
        out = [
            {
                "cluster_id": int(cid),
                "role_name": self.role_meta[cid]["name"],
                "role_short": self.role_meta[cid]["short"],
                "color": self.role_meta[cid]["color"],
                "prob_pct": round(float(row[f"Prob_C{cid}"] * 100.0), 1),
            }
            for cid in self.ordered_role_ids
        ]
        out.sort(key=lambda x: x["prob_pct"], reverse=True)
        return out

    def nearest_players_pca(self, pca_vec: np.ndarray, top_k: int = 5, exclude_idx: Optional[int] = None) -> list[dict]:
        dists = np.linalg.norm(self.x_pca - pca_vec, axis=1)
        if exclude_idx is not None:
            dists[exclude_idx] = np.inf
        idxs = np.argsort(dists)[:top_k]
        out = []
        for i in idxs:
            r = self.df_players.iloc[int(i)]
            sim = float(np.exp(-0.5 * (dists[int(i)] / 3.2) ** 2) * 100.0)
            out.append(
                {
                    "player_idx": int(i),
                    "player": r["Player"],
                    "squad": r["Squad"],
                    "season_label": r["Season_Label"],
                    "pos_fbref": r["Pos"],
                    "role_short": r["Role_Short"],
                    "similarity_pct": round(sim, 1),
                }
            )
        return out


# Instance unique initialisée au démarrage de l'application
registry = ModelRegistry()
