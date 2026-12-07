"""
src/tactical_fit.py
Phase 5B : Moteur de Recrutement & Adéquation Tactique Joueur <-> Équipe (Tactical Fit Engine)
Relie directement l'Axe 1 (9 rôles GMM + profils hybrides) et l'Axe 2 (5 styles d'équipes K-Means) :
  - Pour toute équipe-saison cible (ex. Arsenal 2024-25, Atlético Madrid 2024-25, Leverkusen 2023-24)
    et un rôle cible (optionnel) + filtres scouting (saison, âge max, championnat, minutes min) :
  - Construit un prototype tactique 36D pondéré par noyau gaussien sur la proximité stylistique
    dans le cube 3D (Possession, Verticalité, Pressing Haut) -> capture l'ADN exact du club !
  - Calcule un Score de Compatibilité Tactique explicable (0–100 %) combinant :
      1. Style Prototype Fit (50 %) : similarité cosinus + proximité RBF pondérée par l'importance RF
      2. Role Probability Fit (30 %) : probabilité a posteriori GMM P(rôle | x) (valorise aussi les hybrides)
      3. Team DNA Alignment (20 %)   : adéquation de l'empreinte individuelle (passes, jeu long, pressing)
                                       avec les exigences du style collectif cible
  - Génère automatiquement les 3 points forts d'adéquation et 2 points de vigilance par recrue.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_LABELS_FR,
    MODELS_DIR,
    OUTPUT_DIR,
    TACTICAL_FEATURES,
)
from src.team_styles import STYLE_FEATURES


# Variables de pont entre ADN individuel du joueur et ADN collectif de l'équipe
DNA_POSSESSION_FEATS = ["Total_Cmp_p90", "Total_Cmp%", "Progression_PrgP_p90"]
DNA_VERTICAL_FEATS = ["Long_Att_p90", "Pass Types_Crs_p90", "Aerial Duels_Won_p90"]
DNA_PRESSING_FEATS = ["Tkl_Att 3rd_p90", "Tkl_Mid 3rd_p90", "Performance_Recov_p90"]


class TacticalFitEngine:
    """Moteur d'adéquation tactique Joueur <-> Équipe prêt pour la production (CLI + FastAPI)."""

    def __init__(
        self,
        df_players: pd.DataFrame,
        X_scaled: np.ndarray,
        df_teams: pd.DataFrame,
        role_metadata: dict[int, dict],
        style_metadata: dict[int, dict],
        feature_weights: np.ndarray,
    ) -> None:
        self.df_players = df_players.reset_index(drop=True)
        self.X_scaled = np.asarray(X_scaled, dtype=float)
        self.df_teams = df_teams.reset_index(drop=True)
        self.role_metadata = role_metadata
        self.style_metadata = style_metadata
        self.feature_weights = np.asarray(feature_weights, dtype=float)
        self.feature_weights = self.feature_weights / np.mean(self.feature_weights)
        self.sqrt_w = np.sqrt(self.feature_weights)

        self.n_roles = len(role_metadata)
        self.prob_cols = [f"Prob_C{i}" for i in range(self.n_roles)]
        self.probs_matrix = self.df_players[self.prob_cols].to_numpy(dtype=float)

        # Jointure coordonnées 3D du style d'équipe pour chaque joueur-saison
        team_lookup = self.df_teams[
            ["Squad", "Comp", "Season", "Style_ID", "Style_Short"] + STYLE_FEATURES
        ].copy()
        joined = self.df_players[["Squad", "Comp", "Season"]].merge(
            team_lookup, on=["Squad", "Comp", "Season"], how="left"
        )
        self.player_team_coords = joined[STYLE_FEATURES].fillna(0.0).to_numpy(dtype=float)
        self.player_team_style_id = joined["Style_ID"].fillna(-1).to_numpy(dtype=int)
        self.player_minutes = self.df_players["Min"].to_numpy(dtype=float)

        # Empreinte individuelle (Possession, Verticalité, Pressing) en Z-score pour chaque joueur
        feat_idx = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
        p_pos = self.X_scaled[:, [feat_idx[f] for f in DNA_POSSESSION_FEATS]].mean(axis=1)
        p_ver = self.X_scaled[:, [feat_idx[f] for f in DNA_VERTICAL_FEATS]].mean(axis=1)
        p_prs = self.X_scaled[:, [feat_idx[f] for f in DNA_PRESSING_FEATS]].mean(axis=1)
        raw_dna = np.column_stack([p_pos, p_ver, p_prs])
        self.player_dna_z = (raw_dna - raw_dna.mean(axis=0)) / (raw_dna.std(axis=0) + 1e-9)

        # Centroïde global de chaque rôle (fallback / lissage)
        self.global_role_prototypes = {}
        for cid in range(self.n_roles):
            w = self.probs_matrix[:, cid] * self.player_minutes
            self.global_role_prototypes[cid] = np.average(self.X_scaled, axis=0, weights=w + 1e-6)

        # Précalcul des prototypes conditionnels par (Style_ID, Role_ID) pour référence rapide
        self.style_role_prototypes: dict[tuple[int, int], np.ndarray] = {}
        for sid in style_metadata:
            s_mask = self.player_team_style_id == sid
            for cid in range(self.n_roles):
                w = self.probs_matrix[s_mask, cid] * self.player_minutes[s_mask]
                if w.sum() > 5000:
                    self.style_role_prototypes[(sid, cid)] = np.average(
                        self.X_scaled[s_mask], axis=0, weights=w
                    )
                else:
                    self.style_role_prototypes[(sid, cid)] = self.global_role_prototypes[cid]

    def get_team_row(self, squad: str, season: int) -> pd.Series:
        sub = self.df_teams[(self.df_teams["Squad"] == squad) & (self.df_teams["Season"] == season)]
        if len(sub) == 0:
            raise ValueError(f"Équipe introuvable : {squad} (saison {season})")
        return sub.iloc[0]

    def build_club_role_prototype(
        self, team_coords: np.ndarray, role_id: int, sigma: float = 0.85
    ) -> np.ndarray:
        """
        Construit le prototype tactique 36D idéal pour le rôle `role_id` dans un club
        ayant les coordonnées 3D `team_coords`, par pondération gaussienne sur les équipes similaires.
        """
        sq_dist = np.sum((self.player_team_coords - team_coords) ** 2, axis=1)
        kernel_w = np.exp(-sq_dist / (2.0 * sigma * sigma))
        role_w = self.probs_matrix[:, role_id]
        # Ne retient que les joueurs représentatifs du rôle (p >= 0.35) pour un prototype net
        weights = kernel_w * np.where(role_w >= 0.35, role_w, 0.0) * self.player_minutes
        if weights.sum() < 1e-6:
            return self.global_role_prototypes[role_id]
        return np.average(self.X_scaled, axis=0, weights=weights)

    def _explain_match(self, player_z: np.ndarray, proto_z: np.ndarray) -> tuple[list[dict], list[dict]]:
        """Identifie les 3 points forts d'adéquation et 2 points de vigilance face au prototype club."""
        # Points forts : variables fortement demandées par le prototype (|proto| > 0.35) où le joueur répond présent
        # Ou variables positives où le joueur colle / surpasse la cible
        alignment = []
        watchouts = []
        for idx, feat in enumerate(TACTICAL_FEATURES):
            p_val = float(player_z[idx])
            t_val = float(proto_z[idx])
            diff = p_val - t_val
            # Si le club exige une forte valeur positive (t_val >= 0.35)
            if t_val >= 0.35:
                # Bon match si p_val proche ou au-dessus de t_val
                match_score = min(p_val, t_val + 0.6) - 0.5 * abs(diff)
                alignment.append((match_score, feat, p_val, t_val, diff))
                if diff < -0.35:
                    watchouts.append((abs(diff) * self.feature_weights[idx], feat, p_val, t_val, diff))
            elif t_val <= -0.35:
                # Discipline tactique (ex. faible taux de perte / faible dégagement pour un DC relanceur)
                match_score = -abs(diff) + 0.3 * abs(t_val)
                alignment.append((match_score, feat, p_val, t_val, diff))

        alignment.sort(key=lambda x: x[0], reverse=True)
        watchouts.sort(key=lambda x: x[0], reverse=True)

        strengths_out = [
            {
                "feature": f,
                "label_fr": FEATURE_LABELS_FR.get(f, f),
                "player_z": round(pv, 2),
                "club_target_z": round(tv, 2),
            }
            for _, f, pv, tv, _ in alignment[:3]
        ]
        watchouts_out = [
            {
                "feature": f,
                "label_fr": FEATURE_LABELS_FR.get(f, f),
                "player_z": round(pv, 2),
                "club_target_z": round(tv, 2),
                "gap_z": round(df_v, 2),
            }
            for _, f, pv, tv, df_v in watchouts[:2]
        ]
        return strengths_out, watchouts_out

    def recommend_players(
        self,
        squad: str,
        season: int,
        target_role_id: int | None = None,
        candidate_season: int | None = None,
        max_age: float | None = None,
        comp_filter: str | None = None,
        min_minutes: int = 1200,
        exclude_current_squad: bool = True,
        top_n: int = 10,
    ) -> dict:
        """
        Recommande les `top_n` joueurs les plus compatibles tactiquement avec `(squad, season)`.
        Si `target_role_id` est None, évalue chaque joueur selon son propre rôle principal
        face au prototype de ce rôle adapté à l'équipe cible.
        """
        team_row = self.get_team_row(squad, season)
        team_coords = team_row[STYLE_FEATURES].to_numpy(dtype=float)

        # Filtrage du vivier de candidats
        mask = self.df_players["Min"] >= min_minutes
        if candidate_season is not None:
            mask &= self.df_players["Season"] == candidate_season
        else:
            # Par défaut : même saison que l'équipe cible (scouting réaliste)
            mask &= self.df_players["Season"] == season
        if max_age is not None:
            mask &= self.df_players["Age"] <= max_age
        if comp_filter is not None and comp_filter != "ALL":
            mask &= self.df_players["Comp"] == comp_filter
        if exclude_current_squad:
            mask &= self.df_players["Squad"] != squad

        cand_indices = np.where(mask.to_numpy())[0]
        if len(cand_indices) == 0:
            return {
                "team": self._team_summary_dict(team_row),
                "target_role": self.role_metadata[target_role_id]["name"] if target_role_id is not None else "Tous les rôles",
                "candidates_evaluated": 0,
                "recommendations": [],
            }

        # Précalcul des prototypes club pour le ou les rôles nécessaires
        roles_needed = [target_role_id] if target_role_id is not None else list(range(self.n_roles))
        club_protos = {
            rid: self.build_club_role_prototype(team_coords, rid) for rid in roles_needed
        }

        # Normalisation du vecteur ADN cible du club
        t_norm = np.linalg.norm(team_coords) + 1e-9

        results = []
        for idx in cand_indices:
            row = self.df_players.iloc[idx]
            rid = target_role_id if target_role_id is not None else int(row["Cluster_ID"])
            proto = club_protos[rid]
            p_vec = self.X_scaled[idx]

            # 1) Style Prototype Fit (50 %) : combinaison cosinus pondéré + proximité gaussienne RBF
            pw = p_vec * self.sqrt_w
            tw = proto * self.sqrt_w
            cos_sim = float(np.dot(pw, tw) / ((np.linalg.norm(pw) + 1e-9) * (np.linalg.norm(tw) + 1e-9)))
            cos_score = 50.0 * (cos_sim + 1.0)  # [-1, 1] -> [0, 100]

            w_dist = float(np.sqrt(np.mean((pw - tw) ** 2)))
            rbf_score = 100.0 * float(np.exp(-0.5 * (w_dist / 1.35) ** 2))
            style_fit = 0.55 * cos_score + 0.45 * rbf_score

            # 2) Role Probability Fit (30 %) : probabilité a posteriori GMM P(rid | x)
            p_role = float(self.probs_matrix[idx, rid])
            # Mise en forme douce : p=0.95 -> ~97, p=0.45 (hybride pertinent) -> ~67, p=0.05 -> ~22
            role_fit = 100.0 * (p_role ** 0.55)

            # 3) Team DNA Alignment (20 %) : alignement style individuel + style d'origine avec le club cible
            # Combine l'ADN individuel du joueur (60%) et son habituation au style de son équipe actuelle (40%)
            cand_team_coords = self.player_team_coords[idx]
            team_cos = float(
                np.dot(cand_team_coords, team_coords) / ((np.linalg.norm(cand_team_coords) + 1e-9) * t_norm)
            )
            indiv_dna = self.player_dna_z[idx]
            indiv_cos = float(
                np.dot(indiv_dna, team_coords) / ((np.linalg.norm(indiv_dna) + 1e-9) * t_norm)
            )
            dna_fit = 0.55 * (50.0 * (indiv_cos + 1.0)) + 0.45 * (50.0 * (team_cos + 1.0))

            # Score composite final (0–100 %)
            total_fit = 0.50 * style_fit + 0.30 * role_fit + 0.20 * dna_fit

            # Filtre de pertinence si rôle cible explicite : éviter de recommander un joueur à <10% de proba rôle
            if target_role_id is not None and p_role < 0.12:
                continue

            results.append((total_fit, style_fit, role_fit, dna_fit, p_role, idx, rid, proto))

        results.sort(key=lambda x: x[0], reverse=True)
        top_items = results[:top_n]

        recs = []
        for rank, (tot, sf, rf, df_s, p_role, idx, rid, proto) in enumerate(top_items, start=1):
            row = self.df_players.iloc[idx]
            strengths, watchouts = self._explain_match(self.X_scaled[idx], proto)
            recs.append(
                {
                    "rank": rank,
                    "player_idx": int(idx),
                    "player": row["Player"],
                    "squad": row["Squad"],
                    "comp": row["Comp"],
                    "season": int(row["Season"]),
                    "season_label": row["Season_Label"],
                    "age": int(row["Age"]) if pd.notna(row["Age"]) else None,
                    "pos_fbref": row["Pos"],
                    "minutes": int(row["Min"]),
                    "role_principal": row["Role_Principal"],
                    "role_short": row["Role_Short"],
                    "role_secondaire": row["Role_Secondaire"],
                    "prob_target_role_pct": round(p_role * 100.0, 1),
                    "is_hybrid": bool(row["Is_Hybrid"]),
                    "tactical_fit_score": round(float(tot), 1),
                    "style_fit_score": round(float(sf), 1),
                    "role_fit_score": round(float(rf), 1),
                    "dna_fit_score": round(float(df_s), 1),
                    "top_strengths": strengths,
                    "watchouts": watchouts,
                    "pc1": round(float(row["PC1"]), 3),
                    "pc2": round(float(row["PC2"]), 3),
                    "pc3": round(float(row["PC3"]), 3),
                }
            )

        return {
            "team": self._team_summary_dict(team_row),
            "target_role_id": target_role_id,
            "target_role": self.role_metadata[target_role_id]["name"] if target_role_id is not None else "Tous les rôles",
            "prototype_radar_z": self._prototype_radar(club_protos[target_role_id]) if target_role_id is not None else None,
            "candidates_evaluated": len(results),
            "recommendations": recs,
        }

    def _prototype_radar(self, proto_z: np.ndarray) -> dict[str, float]:
        from src.player_clustering import RADAR_FEATURES
        feat_idx = {f: i for i, f in enumerate(TACTICAL_FEATURES)}
        return {f: round(float(proto_z[feat_idx[f]]), 3) for f, _ in RADAR_FEATURES}

    def _team_summary_dict(self, r: pd.Series) -> dict:
        return {
            "squad": r["Squad"],
            "comp": r["Comp"],
            "season": int(r["Season"]),
            "season_label": r["Season_Label"],
            "style_id": int(r["Style_ID"]),
            "style_name": r["Style_Name"],
            "style_short": r["Style_Short"],
            "possession": round(float(r["Indice_Possession"]), 3),
            "verticalite": round(float(r["Indice_Verticalite"]), 3),
            "pressing_haut": round(float(r["Indice_Pressing_Haut"]), 3),
            "possession_100": round(float(r["Indice_Possession_100"]), 1),
            "verticalite_100": round(float(r["Indice_Verticalite_100"]), 1),
            "pressing_haut_100": round(float(r["Indice_Pressing_Haut_100"]), 1),
        }


def build_and_save_engine() -> TacticalFitEngine:
    """Construit, sérialise et valide le moteur Tactical Fit sur des scénarios réels de recrutement."""
    df_players = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
    with open(OUTPUT_DIR / "validation_summary.json", encoding="utf-8") as f:
        val_sum = json.load(f)

    # Poids tactiques issus de la Feature Importance (Phase 4, Random Forest MDI)
    imp_map = {item["feature"]: item["rf_importance"] for item in val_sum["feature_importance"]}
    feat_weights = np.array([imp_map.get(f, 1.0 / len(TACTICAL_FEATURES)) for f in TACTICAL_FEATURES], dtype=float)

    engine = TacticalFitEngine(
        df_players=df_players,
        X_scaled=X_scaled,
        df_teams=df_teams,
        role_metadata=gmm_art["role_metadata"],
        style_metadata=team_art["style_metadata"],
        feature_weights=feat_weights,
    )

    joblib.dump(
        {
            "feature_weights": feat_weights,
            "global_role_prototypes": engine.global_role_prototypes,
            "style_role_prototypes": engine.style_role_prototypes,
            "tactical_features": TACTICAL_FEATURES,
            "style_features": STYLE_FEATURES,
        },
        MODELS_DIR / "tactical_fit_engine.joblib",
    )

    # Scénarios de démonstration concrets sur des clubs aux philosophies contrastées (saison 2024-25)
    scenarios = [
        ("Arsenal", 2425, 5, 26, "Métronome / Regista U26 pour Arsenal (Possession & Pressing Haut)"),
        ("Manchester City", 2425, 3, 25, "Ailier Percutant Élite U25 pour Manchester City"),
        ("Atlético Madrid", 2425, 4, 26, "Sentinelle / Récupérateur U26 pour Atlético Madrid (Contrôle Patient)"),
        ("Paris S-G", 2425, 8, 25, "Défenseur Central Relanceur U25 pour le PSG de Luis Enrique"),
        ("Leverkusen", 2324, 7, 25, "Meneur / Créateur & Piston U25 pour le Bayer Leverkusen 2023-24"),
    ]

    showcase_out = []
    print("=== PHASE 5B (MOTEUR DE RECRUTEMENT / TACTICAL FIT) VÉRIFIÉ ===")
    for squad, sn, rid, max_age, title in scenarios:
        res = engine.recommend_players(
            squad=squad,
            season=sn,
            target_role_id=rid,
            candidate_season=sn,
            max_age=max_age,
            min_minutes=1400,
            exclude_current_squad=True,
            top_n=5,
        )
        showcase_out.append({"title": title, **res})
        print(f"\n>>> {title}")
        t_info = res["team"]
        print(
            f"    Club : {t_info['squad']} ({t_info['season_label']}) | Style : {t_info['style_short']} "
            f"(Pos={t_info['possession']:+.2f}, Press={t_info['pressing_haut']:+.2f}, Vert={t_info['verticalite']:+.2f})"
        )
        for rec in res["recommendations"]:
            hyb_tag = " [HYBRIDE]" if rec["is_hybrid"] else ""
            s_lbls = ", ".join(s["label_fr"].replace(" / 90", "") for s in rec["top_strengths"][:2])
            print(
                f"    #{rec['rank']} {rec['player']:24s} ({rec['squad']:16s}, {rec['age']} ans) | "
                f"Fit={rec['tactical_fit_score']:5.1f}% (Style={rec['style_fit_score']:4.1f}, Rôle={rec['role_fit_score']:4.1f}, ADN={rec['dna_fit_score']:4.1f}){hyb_tag}"
            )
            print(f"       Points forts : {s_lbls}")

    with open(OUTPUT_DIR / "tactical_fit_examples.json", "w", encoding="utf-8") as f:
        json.dump(showcase_out, f, indent=2, ensure_ascii=False)

    return engine


if __name__ == "__main__":
    build_and_save_engine()
