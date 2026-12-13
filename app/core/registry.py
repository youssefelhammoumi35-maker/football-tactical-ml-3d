"""
app/core/registry.py
Registre centralisé (Singleton) v2.1 :
  - Charge tous les modèles sérialisés (.joblib) au démarrage (ZÉRO re-fit à chaud).
  - Pré-construit les index vectorisés joueurs/équipes en mémoire (ZÉRO df.iterrows() sur les requêtes).
  - Fournit l'explicabilité analytique SHAP linéaire (< 0.1 ms / joueur) pour Tactical Fit.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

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
    """Conteneur unique pour tous les modèles ML et caches vectorisés en mémoire."""

    def __init__(self) -> None:
        self.started_at = time.time()

        # 1. Artefacts .joblib de base
        prep_art = joblib.load(MODELS_DIR / "preprocessing_pipeline.joblib")
        pca_art = joblib.load(MODELS_DIR / "pca_model.joblib")
        gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
        best_clf_art = joblib.load(MODELS_DIR / "best_role_classifier.joblib")
        team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
        fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")
        style_aff_art = joblib.load(MODELS_DIR / "style_affinity_model.joblib")

        # 2. Artefacts v2.1 (Calibration isotonique + parité LogReg + SHAP/LTR optimisé)
        cal_path = MODELS_DIR / "calibrated_role_classifiers.joblib"
        opt_fit_path = MODELS_DIR / "tactical_fit_optimized.joblib"
        cal_art = joblib.load(cal_path) if cal_path.exists() else None
        opt_fit_art = joblib.load(opt_fit_path) if opt_fit_path.exists() else None

        self.preprocess_pipeline = prep_art["pipeline"]
        self.feature_medians: dict[str, float] = prep_art["feature_medians"]
        self.feature_p05: dict[str, float] = prep_art["feature_p05"]
        self.feature_p95: dict[str, float] = prep_art["feature_p95"]

        self.pca_model = pca_art["pca"]
        self.gmm_model = gmm_art["gmm"]
        self.best_supervised_clf = cal_art["hgb_calibrated"] if cal_art else best_clf_art["model"]
        self.best_supervised_name: str = (
            "HistGradientBoosting (Temperature Scaling)" if cal_art else best_clf_art["model_name"]
        )
        self.is_calibrated = cal_art is not None
        self.lr_role_clf = cal_art["logreg_role_parity"] if cal_art else best_clf_art["model"]

        self.style_affinity_clf = (
            opt_fit_art["style_affinity_model"] if opt_fit_art else style_aff_art["style_affinity_model"]
        )
        self.shap_coefs_36: Optional[np.ndarray] = opt_fit_art["shap_coefs_36"] if opt_fit_art else None
        self.shap_means_36: Optional[np.ndarray] = opt_fit_art["feature_means_36"] if opt_fit_art else None
        self.optimal_fit_weights: dict = (
            opt_fit_art["optimal_weights"]
            if opt_fit_art
            else {"w_logreg_style": 0.45, "w_kernel_style": 0.30, "w_role_gmm": 0.25}
        )

        self.role_meta: dict[int, dict] = gmm_art["role_metadata"]
        self.hyb_max_p1: float = gmm_art["hybrid_thresholds"]["max_p1"]
        self.hyb_min_p2: float = gmm_art["hybrid_thresholds"]["min_p2"]
        self.style_meta: dict[int, dict] = team_art["style_metadata"]
        self.raw_centroids = gmm_art["raw_centroids"]

        # 3. Datasets et matrices
        self.df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
        self.x_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
        self.x_pca = np.load(OUTPUT_DIR / "X_pca.npy")
        self.df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")

        # 4. Rapports JSON
        self.pca_summary = self._load_json(OUTPUT_DIR / "pca_summary.json")
        self.clustering_benchmark = self._load_json(OUTPUT_DIR / "clustering_benchmark.json")
        self.validation_summary = self._load_json(OUTPUT_DIR / "validation_summary.json")
        self.team_styles_summary = self._load_json(OUTPUT_DIR / "team_styles_summary.json")
        self.tactical_fit_benchmark = self._load_json(OUTPUT_DIR / "tactical_fit_benchmark.json", required=False)
        self.tm_audit = self._load_json(OUTPUT_DIR / "transfermarkt_enrichment_audit.json", required=False)
        self.optimizations_audit = self._load_json(OUTPUT_DIR / "ml_optimizations_audit.json", required=False)
        self.feature_labels_fr = FEATURE_LABELS_FR

        # 5. Moteur Tactical Fit & probabilités style précalculées
        self.fit_engine = TacticalFitEngine(
            df_players=self.df_players,
            X_scaled=self.x_scaled,
            df_teams=self.df_teams,
            role_metadata=self.role_meta,
            style_metadata=self.style_meta,
            feature_weights=fit_art["feature_weights"],
        )

        prob_cols_9 = [f"Prob_C{i}" for i in range(len(self.role_meta))]
        x_sup_all = np.hstack([self.x_scaled, self.df_players[prob_cols_9].to_numpy(dtype=float)])
        self.player_style_probs = self.style_affinity_clf.predict_proba(x_sup_all)
        self.style_affinity_classes = list(self.style_affinity_clf.classes_)

        # 6. Index rapides & presets simulateur
        self.ordered_role_ids = sorted(self.role_meta.keys(), key=lambda c: self.role_meta[c]["order"])
        self.ordered_style_ids = sorted(self.style_meta.keys(), key=lambda s: self.style_meta[s]["order"])
        self.feat_index = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
        self.radar_feat_keys = [f for f, _ in RADAR_FEATURES]
        self.radar_feat_labels = [lbl.replace("\n", " ") for _, lbl in RADAR_FEATURES]

        self.simulator_presets: dict[str, dict[str, float]] = {
            "Avant-Centre (N°9)": self._centroid_preset(2),
            "Ailier Offensif": self._centroid_preset(3),
            "Meneur / Piston": self._centroid_preset(7),
            "Milieu Offensif (N°10)": self._centroid_preset(6),
            "Milieu Relayeur (N°8)": self._centroid_preset(5),
            "Milieu Défensif (N°6)": self._centroid_preset(4),
            "Arrière Latéral": self._centroid_preset(0),
            "DC Relanceur": self._centroid_preset(8),
            "DC Stoppeur": self._centroid_preset(1),
            "Hybride Box-to-Box (6/8)": {
                s["key"]: round(0.5 * (float(self.raw_centroids[4][s["key"]]) + float(self.raw_centroids[5][s["key"]])), 2)
                for s in SIMULATOR_SLIDER_FEATURES
            },
        }

        # 7. Caches pré-sérialisés + colonnes NumPy pour API < 5ms (ZÉRO iterrows())
        self._build_vectorized_caches()

    def _build_vectorized_caches(self) -> None:
        df = self.df_players
        self.p_comp_arr = df["Comp"].astype(str).to_numpy()
        self.p_season_arr = df["Season"].to_numpy(dtype=int)
        self.p_role_arr = df["Cluster_ID"].to_numpy(dtype=int)
        self.p_hybrid_arr = df["Is_Hybrid"].to_numpy(dtype=bool)
        self.p_min_arr = df["Min"].to_numpy(dtype=int)
        self.p_search_series = (df["Player"].fillna("") + " " + df["Squad"].fillna("")).str.lower()

        has_mv = "Market_Value_M" in df.columns
        has_foot = "Foot" in df.columns
        has_ht = "Height_cm" in df.columns
        has_sub = "TM_Sub_Position" in df.columns

        # Construction vectorisée unique via zip() sur tableaux colonnes
        cids = self.p_role_arr
        sec_cids = df["Cluster_Secondaire_ID"].to_numpy(dtype=int)
        ages = df["Age"].to_numpy()
        mvs = df["Market_Value_M"].to_numpy() if has_mv else np.full(len(df), np.nan)
        foots = df["Foot"].to_numpy() if has_foot else np.full(len(df), "unknown")
        hts = df["Height_cm"].to_numpy() if has_ht else np.full(len(df), np.nan)
        subs = df["TM_Sub_Position"].to_numpy() if has_sub else np.full(len(df), "Unknown")

        self.player_records: list[dict] = []
        for (
            idx, player, squad, comp, season, slbl, age, pos, mins,
            cid, rshort, rname, p1, sec_cid, p2, ent, is_hyb,
            pc1, pc2, pc3, npxg, xag, sca, prgp, mv, foot, ht, tmsub
        ) in zip(
            range(len(df)),
            df["Player"].to_numpy(),
            df["Squad"].to_numpy(),
            self.p_comp_arr,
            self.p_season_arr,
            df["Season_Label"].to_numpy(),
            ages,
            df["Pos"].to_numpy(),
            self.p_min_arr,
            cids,
            df["Role_Short"].to_numpy(),
            df["Role_Principal"].to_numpy(),
            np.round(df["Prob_Principal"].to_numpy(dtype=float) * 100.0, 1),
            sec_cids,
            np.round(df["Prob_Secondaire"].to_numpy(dtype=float) * 100.0, 1),
            np.round(df["Entropy_Norm"].to_numpy(dtype=float), 3),
            self.p_hybrid_arr,
            np.round(df["PC1"].to_numpy(dtype=float), 3),
            np.round(df["PC2"].to_numpy(dtype=float), 3),
            np.round(df["PC3"].to_numpy(dtype=float), 3),
            np.round(df["Expected_npxG_p90"].to_numpy(dtype=float), 2),
            np.round(df["Expected_xAG_p90"].to_numpy(dtype=float), 2),
            np.round(df["SCA_SCA_p90"].to_numpy(dtype=float), 2),
            np.round(df["Progression_PrgP_p90"].to_numpy(dtype=float), 2),
            mvs,
            foots,
            hts,
            subs,
        ):
            self.player_records.append(
                {
                    "idx": idx,
                    "player": str(player),
                    "squad": str(squad),
                    "comp": str(comp),
                    "season": int(season),
                    "season_label": str(slbl),
                    "age": int(age) if pd.notna(age) else None,
                    "pos": str(pos),
                    "min": int(mins),
                    "cluster_id": int(cid),
                    "role_short": str(rshort),
                    "role_name": str(rname),
                    "role_color": self.role_meta[int(cid)]["color"],
                    "prob_principal": float(p1),
                    "role_secondaire": self.role_meta[int(sec_cid)]["short"],
                    "prob_secondaire": float(p2),
                    "entropy": float(ent),
                    "is_hybrid": bool(is_hyb),
                    "pc1": float(pc1),
                    "pc2": float(pc2),
                    "pc3": float(pc3),
                    "npxg": float(npxg),
                    "xag": float(xag),
                    "sca": float(sca),
                    "prgp": float(prgp),
                    "market_value_m": round(float(mv), 2) if pd.notna(mv) else None,
                    "foot": str(foot) if pd.notna(foot) else "unknown",
                    "height_cm": int(round(float(ht))) if pd.notna(ht) else None,
                    "tm_sub_pos": str(tmsub) if pd.notna(tmsub) else "Unknown",
                }
            )

        # Caches équipes vectorisés
        dft = self.df_teams
        self.t_comp_arr = dft["Comp"].astype(str).to_numpy()
        self.t_season_arr = dft["Season"].to_numpy(dtype=int)
        self.t_style_arr = dft["Style_ID"].to_numpy(dtype=int)
        self.team_records: list[dict] = [
            {
                "squad": str(sq),
                "comp": str(cp),
                "season": int(sn),
                "season_label": str(sl),
                "style_id": int(sid),
                "style_name": str(snm),
                "style_short": str(ssh),
                "style_color": str(scol),
                "possession": float(pos),
                "verticalite": float(ver),
                "pressing_haut": float(prs),
                "possession_100": float(pos100),
                "verticalite_100": float(ver100),
                "pressing_haut_100": float(prs100),
                "npxg_p90": float(npxg),
                "n_players": int(npl),
            }
            for (
                sq, cp, sn, sl, sid, snm, ssh, scol,
                pos, ver, prs, pos100, ver100, prs100, npxg, npl
            ) in zip(
                dft["Squad"].to_numpy(),
                self.t_comp_arr,
                self.t_season_arr,
                dft["Season_Label"].to_numpy(),
                self.t_style_arr,
                dft["Style_Name"].to_numpy(),
                dft["Style_Short"].to_numpy(),
                dft["Style_Color"].to_numpy(),
                np.round(dft["Indice_Possession"].to_numpy(dtype=float), 3),
                np.round(dft["Indice_Verticalite"].to_numpy(dtype=float), 3),
                np.round(dft["Indice_Pressing_Haut"].to_numpy(dtype=float), 3),
                np.round(dft["Indice_Possession_100"].to_numpy(dtype=float), 1),
                np.round(dft["Indice_Verticalite_100"].to_numpy(dtype=float), 1),
                np.round(dft["Indice_Pressing_Haut_100"].to_numpy(dtype=float), 1),
                np.round(dft["Expected_npxG_p90"].to_numpy(dtype=float), 3),
                dft["N_Players"].to_numpy(dtype=int),
            )
        ]

    @staticmethod
    def _load_json(path: Path, required: bool = True) -> Optional[dict]:
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Fichier requis introuvable : {path}")
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _centroid_preset(self, cluster_id: int) -> dict[str, float]:
        return {s["key"]: round(float(self.raw_centroids[cluster_id][s["key"]]), 2) for s in SIMULATOR_SLIDER_FEATURES}

    def explain_player_style_shap(self, player_idx: int, style_id: int, top_pos: int = 4, top_neg: int = 2) -> dict:
        """
        Contributions SHAP analytiques exactes pour le modèle linéaire Style-Affinity :
          phi_j(x, s) = coef_{s, j} * (x_j - mean_j)
        Retourne les principaux moteurs positifs et points de vigilance en log-odds normalisés.
        """
        if self.shap_coefs_36 is None or self.shap_means_36 is None:
            return {"top_positive": [], "top_negative": []}
        s_idx = self.style_affinity_classes.index(int(style_id))
        x_vec = self.x_scaled[player_idx]
        phi = self.shap_coefs_36[s_idx] * (x_vec - self.shap_means_36)
        total_abs = float(np.sum(np.abs(phi))) + 1e-9

        order_desc = np.argsort(-phi)
        order_asc = np.argsort(phi)

        pos_items = [
            {
                "feature": TACTICAL_FEATURES[j],
                "label": self.feature_labels_fr.get(TACTICAL_FEATURES[j], TACTICAL_FEATURES[j]),
                "shap_value": round(float(phi[j]), 3),
                "impact_pct": round(float(phi[j] / total_abs * 100.0), 1),
            }
            for j in order_desc[:top_pos]
            if phi[j] > 0.01
        ]
        neg_items = [
            {
                "feature": TACTICAL_FEATURES[j],
                "label": self.feature_labels_fr.get(TACTICAL_FEATURES[j], TACTICAL_FEATURES[j]),
                "shap_value": round(float(phi[j]), 3),
                "impact_pct": round(float(phi[j] / total_abs * 100.0), 1),
            }
            for j in order_asc[:top_neg]
            if phi[j] < -0.01
        ]
        return {"top_positive": pos_items, "top_negative": neg_items}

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
            r = self.player_records[int(i)]
            sim = float(np.exp(-0.5 * (dists[int(i)] / 3.2) ** 2) * 100.0)
            out.append(
                {
                    "player_idx": int(i),
                    "player": r["player"],
                    "squad": r["squad"],
                    "season_label": r["season_label"],
                    "pos_fbref": r["pos"],
                    "role_short": r["role_short"],
                    "similarity_pct": round(sim, 1),
                }
            )
        return out


# Instance unique initialisée au démarrage de l'application
registry = ModelRegistry()
