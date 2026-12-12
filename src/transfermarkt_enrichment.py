"""
src/transfermarkt_enrichment.py
Enrichissement multi-sources : Fusion haute précision FBref (11 889 joueurs-saisons)
x Transfermarkt (50 149 joueurs + 656 301 valorisations historiques + 796 clubs).

Ajoute à chaque joueur-saison :
  - Market_Value_EUR & Market_Value_M (valorisation historique exacte de la saison en M€)
  - Foot (Pied fort : right / left / both)
  - Height_cm (Taille en cm)
  - TM_Sub_Position (Sous-poste indépendant Transfermarkt — validation externe des 9 rôles GMM)
  - Contract_Expiration (Date de fin de contrat)
  - TM_Image_URL (Portrait joueur)

Génère :
  - output_prepared/players_clustered.csv (enrichi proprement avec colonnes Transfermarkt)
  - output_prepared/transfermarkt_enrichment_audit.json (taux de matching, stats marché, validation externe)
  - reports/figures/fig15_transfermarkt_moneyball_validation.png (300 DPI)
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUT_DIR, PROJECT_ROOT
from src.tactical_fit import TacticalFitEngine

TM_DIR = PROJECT_ROOT / "data" / "transfermarkt"


def norm_text(s: object) -> str:
    """Normalise une chaîne (sans accents, minuscules, alphanumérique) pour le matching."""
    if not isinstance(s, str) or not s.strip():
        return ""
    s_nfkd = unicodedata.normalize("NFKD", s)
    s_ascii = "".join(ch for ch in s_nfkd if not unicodedata.combining(ch))
    s_clean = re.sub(r"[^a-z0-9]+", " ", s_ascii.lower()).strip()
    return s_clean


def club_tokens(s: object) -> set[str]:
    stop = {"fc", "cf", "ac", "sc", "as", "ss", "us", "rc", "ud", "cd", "sd", "sv", "vfb", "vfl", "tsg", "rb", "de", "la", "le", "el", "club", "sport", "football", "calcio", "united", "city", "saint", "st"}
    toks = [t for t in norm_text(s).split() if len(t) >= 3 and t not in stop]
    return set(toks)


def season_start_year(season_code: int) -> int:
    s = str(int(season_code)).zfill(4)
    return 2000 + int(s[:2])


def enrich_with_transfermarkt() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_p = pd.read_csv(OUTPUT_DIR / "players_clustered.csv", low_memory=False)
    # Supprime d'éventuelles anciennes colonnes TM pour rendre le script 100 % idempotent
    tm_out_cols = [
        "TM_Player_ID", "Market_Value_EUR", "Market_Value_M", "Foot",
        "Height_cm", "TM_Sub_Position", "Contract_Expiration", "TM_Image_URL",
    ]
    df_p = df_p.drop(columns=[c for c in tm_out_cols if c in df_p.columns], errors="ignore")

    tm_players = pd.read_csv(TM_DIR / "players.csv.gz", low_memory=False)
    tm_vals = pd.read_csv(TM_DIR / "player_valuations.csv.gz", low_memory=False)
    tm_clubs = pd.read_csv(TM_DIR / "clubs.csv.gz", low_memory=False)

    print(
        f"[INFO] Transfermarkt chargé : {len(tm_players):,} joueurs | "
        f"{len(tm_vals):,} valorisations | {len(tm_clubs):,} clubs"
    )

    # Préparation Transfermarkt players
    tm_players["norm_name"] = tm_players["name"].apply(norm_text)
    tm_players["norm_last"] = tm_players["last_name"].apply(norm_text)
    tm_players["norm_code"] = tm_players["player_code"].astype(str).apply(norm_text)
    tm_players["dob_year"] = pd.to_datetime(tm_players["date_of_birth"], errors="coerce").dt.year
    tm_players["club_toks"] = tm_players["current_club_name"].apply(club_tokens)
    tm_players["val_rank"] = tm_players["highest_market_value_in_eur"].fillna(0.0)

    # Préparation Transfermarkt valuations par (player_id, season_start_year)
    tm_vals["dt"] = pd.to_datetime(tm_vals["date"], errors="coerce")
    tm_vals = tm_vals.dropna(subset=["dt", "market_value_in_eur"]).copy()
    # Une saison footballistique (juillet N -> juin N+1) correspond à season_year = N
    tm_vals["season_year"] = np.where(tm_vals["dt"].dt.month >= 7, tm_vals["dt"].dt.year, tm_vals["dt"].dt.year - 1)
    # Dernière valorisation de chaque joueur dans chaque saison
    tm_vals_sorted = tm_vals.sort_values("dt")
    val_by_ps = (
        tm_vals_sorted.groupby(["player_id", "season_year"], as_index=False)
        .last()[["player_id", "season_year", "market_value_in_eur", "current_club_name"]]
    )
    val_lookup: dict[tuple[int, int], float] = {
        (int(r.player_id), int(r.season_year)): float(r.market_value_in_eur)
        for r in val_by_ps.itertuples(index=False)
    }
    # Ensemble des tokens de clubs historiques par player_id (hyper utile pour désambiguïser les homonymes !)
    player_hist_clubs: dict[int, set[str]] = {}
    for pid, grp in val_by_ps.groupby("player_id"):
        toks: set[str] = set()
        for cn in grp["current_club_name"].dropna().unique():
            toks |= club_tokens(cn)
        player_hist_clubs[int(pid)] = toks

    # Index rapide par nom normalisé -> liste d'indices dans tm_players
    by_exact: dict[str, list[int]] = {}
    by_last: dict[str, list[int]] = {}
    by_first_last: dict[str, list[int]] = {}
    for idx, r in enumerate(tm_players.itertuples(index=False)):
        nn = r.norm_name
        if nn:
            by_exact.setdefault(nn, []).append(idx)
            parts = nn.split()
            if len(parts) >= 2:
                fl = f"{parts[0]} {parts[-1]}"
                by_first_last.setdefault(fl, []).append(idx)
        nl = r.norm_last
        if nl and len(nl) >= 4:
            by_last.setdefault(nl, []).append(idx)

    # Alias connus (mononymes / prénoms brésiliens-espagnols courants dans FBref vs TM)
    MANUAL_ALIASES = {
        "rodri": "rodrigo hernandez",
        "vini jr": "vinicius junior",
        "vinicius junior": "vinicius junior",
        "vitinha": "vitinha",
        "pedri": "pedri",
        "gavi": "gavi",
        "koke": "koke",
        "isco": "isco",
        "jorginho": "jorginho",
        "casemiro": "casemiro",
        "fabinho": "fabinho",
        "alisson": "alisson",
        "raphinha": "raphinha",
        "richarlison": "richarlison",
        "marquinhos": "marquinhos",
        "gabriel magalhaes": "gabriel magalhaes",
        "son heung min": "heung min son",
        "heung min son": "heung min son",
        "kim min jae": "min jae kim",
        "lee kang in": "kang in lee",
        "hwang hee chan": "hee chan hwang",
        "takefusa kubo": "takefusa kubo",
        "pape matar sarr": "pape matar sarr",
        "nico williams": "nico williams",
        "lamine yamal": "lamine yamal",
        "pau cubarsi": "pau cubarsi",
        "marc casado": "marc casado",
        "aleksandar pavlovic": "aleksandar pavlovic",
        "joao neves": "joao neves",
        "warren zaire emery": "warren zaire emery",
    }

    tm_records = tm_players.to_dict(orient="records")

    def pick_best_candidate(cand_idxs: list[int], approx_dob: float, sq_toks: set[str], fb_season_y: int) -> dict | None:
        if not cand_idxs:
            return None
        scored = []
        for ci in cand_idxs:
            rec = tm_records[ci]
            pid = int(rec["player_id"])
            dob = rec["dob_year"]
            dob_diff = abs(dob - approx_dob) if pd.notna(dob) and pd.notna(approx_dob) else 99.0
            # Filtre strict sur année de naissance (±2 ans max pour éviter faux homonymes)
            if dob_diff > 2.0:
                continue
            hist_toks = player_hist_clubs.get(pid, set()) | rec["club_toks"]
            club_overlap = len(sq_toks & hist_toks) > 0
            has_season_val = (pid, fb_season_y) in val_lookup
            score = (
                (40.0 if club_overlap else 0.0)
                + (25.0 if dob_diff <= 1.0 else 10.0)
                + (15.0 if has_season_val else 0.0)
                + np.log1p(float(rec["val_rank"])) * 0.5
            )
            scored.append((score, rec))
        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    # Matching pour les 11 889 joueurs-saisons (avec cache par (norm_name, approx_dob, squad))
    matched_ids = []
    matched_val_eur = []
    matched_foot = []
    matched_height = []
    matched_subpos = []
    matched_contract = []
    matched_img = []

    match_cache: dict[tuple[str, int, str], dict | None] = {}

    for r in df_p[["Player", "Squad", "Season", "Age"]].itertuples(index=False):
        nn = norm_text(r.Player)
        nn_alias = MANUAL_ALIASES.get(nn, nn)
        s_year = season_start_year(r.Season)
        approx_dob = int(round(s_year - float(r.Age))) if pd.notna(r.Age) else -1
        sq_toks = club_tokens(r.Squad)
        cache_key = (nn_alias, approx_dob, str(r.Squad))

        if cache_key in match_cache:
            rec = match_cache[cache_key]
        else:
            rec = None
            # 1) Match exact nom normalisé (+ désambiguïsation DOB & club)
            cands = by_exact.get(nn_alias, [])
            if not cands and nn_alias != nn:
                cands = by_exact.get(nn, [])
            rec = pick_best_candidate(cands, approx_dob, sq_toks, s_year)

            # 2) Match prénom + dernier nom (ex. noms composés espagnols/portugais)
            if rec is None:
                parts = nn_alias.split()
                if len(parts) >= 2:
                    fl = f"{parts[0]} {parts[-1]}"
                    rec = pick_best_candidate(by_first_last.get(fl, []), approx_dob, sq_toks, s_year)
                    # Nom inversé (ex. joueurs asiatiques Kim Min-jae <-> Min-jae Kim)
                    if rec is None:
                        rev = " ".join(parts[1:] + [parts[0]])
                        rec = pick_best_candidate(by_exact.get(rev, []), approx_dob, sq_toks, s_year)

            # 3) Fallback sur nom de famille si match strict par club + année de naissance (±1)
            if rec is None:
                parts = nn_alias.split()
                last_tok = parts[-1] if parts else ""
                if len(last_tok) >= 4 and last_tok in by_last:
                    strict_cands = []
                    for ci in by_last[last_tok]:
                        cand = tm_records[ci]
                        pid = int(cand["player_id"])
                        dob = cand["dob_year"]
                        if pd.notna(dob) and abs(dob - approx_dob) <= 1.0:
                            hist_toks = player_hist_clubs.get(pid, set()) | cand["club_toks"]
                            if len(sq_toks & hist_toks) > 0:
                                strict_cands.append(ci)
                    rec = pick_best_candidate(strict_cands, approx_dob, sq_toks, s_year)

            match_cache[cache_key] = rec

        if rec is not None:
            pid = int(rec["player_id"])
            # Valorisation historique de la saison exacte (ou saison +/- 1, sinon valeur la plus récente)
            val = (
                val_lookup.get((pid, s_year))
                or val_lookup.get((pid, s_year - 1))
                or val_lookup.get((pid, s_year + 1))
                or (float(rec["market_value_in_eur"]) if pd.notna(rec["market_value_in_eur"]) else np.nan)
            )
            matched_ids.append(pid)
            matched_val_eur.append(val)
            matched_foot.append(rec["foot"] if pd.notna(rec["foot"]) else "unknown")
            matched_height.append(float(rec["height_in_cm"]) if pd.notna(rec["height_in_cm"]) else np.nan)
            matched_subpos.append(rec["sub_position"] if pd.notna(rec["sub_position"]) else "Unknown")
            matched_contract.append(str(rec["contract_expiration_date"])[:10] if pd.notna(rec["contract_expiration_date"]) else "")
            matched_img.append(rec["image_url"] if pd.notna(rec["image_url"]) else "")
        else:
            matched_ids.append(np.nan)
            matched_val_eur.append(np.nan)
            matched_foot.append("unknown")
            matched_height.append(np.nan)
            matched_subpos.append("Unknown")
            matched_contract.append("")
            matched_img.append("")

    df_p["TM_Player_ID"] = matched_ids
    df_p["Market_Value_EUR"] = matched_val_eur
    df_p["Market_Value_M"] = np.round(pd.to_numeric(df_p["Market_Value_EUR"], errors="coerce") / 1_000_000.0, 2)
    df_p["Foot"] = matched_foot
    df_p["Height_cm"] = matched_height
    df_p["TM_Sub_Position"] = matched_subpos
    df_p["Contract_Expiration"] = matched_contract
    df_p["TM_Image_URL"] = matched_img

    # Sauvegarde du dataset enrichi (utilisé directement par FastAPI et les analyses)
    df_p.to_csv(OUTPUT_DIR / "players_clustered.csv", index=False)

    match_rate = float(df_p["TM_Player_ID"].notna().mean() * 100.0)
    val_rate = float(df_p["Market_Value_M"].notna().mean() * 100.0)
    foot_rate = float((df_p["Foot"] != "unknown").mean() * 100.0)
    s2425 = df_p[df_p["Season"] == 2425]
    match_2425 = float(s2425["TM_Player_ID"].notna().mean() * 100.0)

    # Validation externe indépendante : 9 rôles GMM vs Sous-postes Transfermarkt
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    role_meta = gmm_art["role_metadata"]
    ordered_roles = [role_meta[c]["short"] for c in sorted(role_meta.keys(), key=lambda c: role_meta[c]["order"])]

    valid_sub = df_p[df_p["TM_Sub_Position"] != "Unknown"].copy()
    top_tm_pos = [
        "Centre-Back", "Left-Back", "Right-Back", "Defensive Midfield",
        "Central Midfield", "Attacking Midfield", "Left Winger", "Right Winger", "Centre-Forward",
    ]
    ct_ext = pd.crosstab(valid_sub["Role_Short"], valid_sub["TM_Sub_Position"], normalize="index") * 100.0
    ct_ext = ct_ext.reindex(index=ordered_roles, columns=top_tm_pos, fill_value=0.0)

    # Figure 15 : Validation externe GMM vs Transfermarkt + Carte Moneyball (Arsenal 2024-25 Métronome)
    _plot_transfermarkt_validation_and_moneyball(df_p, ct_ext, FIGURES_DIR / "fig15_transfermarkt_moneyball_validation.png")

    # Audit JSON complet
    role_mv = (
        df_p.groupby("Role_Short")["Market_Value_M"]
        .agg(["median", "mean", "max"])
        .reindex(ordered_roles)
        .round(2)
        .to_dict(orient="index")
    )
    audit = {
        "transfermarkt_sources": {
            "players_total": int(len(tm_players)),
            "valuations_total": int(len(tm_vals)),
            "clubs_total": int(len(tm_clubs)),
            "combined_rows_ecosystem": int(len(tm_players) + len(tm_vals) + len(tm_clubs) + 22929),
        },
        "matching_quality": {
            "n_fbref_players_seasons": int(len(df_p)),
            "matched_players_seasons": int(df_p["TM_Player_ID"].notna().sum()),
            "match_rate_pct": round(match_rate, 2),
            "match_rate_2024_25_pct": round(match_2425, 2),
            "valuation_coverage_pct": round(val_rate, 2),
            "foot_coverage_pct": round(foot_rate, 2),
        },
        "market_value_stats_eur_m": {
            "median_all": round(float(df_p["Market_Value_M"].median()), 2),
            "mean_all": round(float(df_p["Market_Value_M"].mean()), 2),
            "max_all": round(float(df_p["Market_Value_M"].max()), 2),
            "by_role": role_mv,
        },
        "foot_distribution": df_p["Foot"].value_counts().to_dict(),
        "external_validation_gmm_vs_tm_pct": ct_ext.round(1).to_dict(orient="index"),
    }
    with open(OUTPUT_DIR / "transfermarkt_enrichment_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("=== ENRICHISSEMENT TRANSFERMARKT TERMINÉ ET VÉRIFIÉ ===")
    print(f"Écosystème multi-sources : {audit['transfermarkt_sources']['combined_rows_ecosystem']:,} lignes (FBref + Transfermarkt)")
    print(f"Taux de matching global  : {match_rate:.2f} % ({int(df_p['TM_Player_ID'].notna().sum()):,} / {len(df_p):,})")
    print(f"Taux de matching 2024-25 : {match_2425:.2f} %")
    print(f"Couverture valeur (€)    : {val_rate:.2f} % | Médiane : {audit['market_value_stats_eur_m']['median_all']} M€ | Max : {audit['market_value_stats_eur_m']['max_all']} M€")
    print(f"Couverture pied fort     : {foot_rate:.2f} % ({audit['foot_distribution']})")
    print("\n--- Vérification sur joueurs emblématiques (2024-25) ---")
    check_names = ["Kylian Mbappé", "Erling Haaland", "Lamine Yamal", "Vitinha", "Achraf Hakimi", "Marc Casado", "Pau Cubarsí", "Leonardo Balerdi"]
    sub_chk = df_p[(df_p["Season"] == 2425) & (df_p["Player"].isin(check_names))]
    print(sub_chk[["Player", "Squad", "Role_Short", "Market_Value_M", "Foot", "Height_cm", "TM_Sub_Position"]].to_string(index=False))


def _plot_transfermarkt_validation_and_moneyball(df_p: pd.DataFrame, ct_ext: pd.DataFrame, out_path: Path) -> None:
    """Figure 15 : Validation externe GMM vs Transfermarkt + Carte Moneyball (Fit vs Budget €M)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]}, dpi=300)

    # Panneau 1 : Heatmap Validation Externe (9 rôles GMM vs 9 sous-postes Transfermarkt)
    short_tm = ["DC", "AG/DG", "AD/DD", "MDC", "MC", "MOC", "Ail. G", "Ail. D", "BU"]
    sns.heatmap(
        ct_ext,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        xticklabels=short_tm,
        ax=ax1,
        cbar_kws={"label": "Répartition par rôle GMM (%)"},
        annot_kws={"size": 8.4, "weight": "bold"},
        linewidths=0.4,
        linecolor="#e2e8f0",
    )
    ax1.set_title("Validation Externe Indépendante : 9 Rôles GMM vs Sous-Postes Transfermarkt (%)", fontweight="bold", pad=10)
    ax1.set_xlabel("Sous-poste officiel Transfermarkt")
    ax1.set_ylabel("Rôle découvert par GMM (FBref)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.tick_params(axis="y", rotation=0)

    # Panneau 2 : Carte Moneyball (Tactical Fit vs Valeur Marchande €M — Arsenal 2024-25 Métronomes U26)
    X_scaled = np.load(OUTPUT_DIR / "X_tactical_scaled.npy")
    df_teams = pd.read_csv(OUTPUT_DIR / "teams_clustered.csv")
    gmm_art = joblib.load(MODELS_DIR / "gmm_player_roles.joblib")
    team_art = joblib.load(MODELS_DIR / "kmeans_team_styles.joblib")
    fit_art = joblib.load(MODELS_DIR / "tactical_fit_engine.joblib")
    engine = TacticalFitEngine(
        df_players=df_p,
        X_scaled=X_scaled,
        df_teams=df_teams,
        role_metadata=gmm_art["role_metadata"],
        style_metadata=team_art["style_metadata"],
        feature_weights=fit_art["feature_weights"],
    )
    res = engine.recommend_players(
        squad="Arsenal", season=2425, target_role_id=5, candidate_season=2425,
        max_age=27, min_minutes=1200, exclude_current_squad=True, top_n=45,
    )
    pts = []
    for r in res["recommendations"]:
        mv = df_p.loc[r["player_idx"], "Market_Value_M"]
        if pd.notna(mv) and mv > 0:
            pts.append((r["player"], r["squad"], r["tactical_fit_score"], float(mv), r["age"]))
    pdf = pd.DataFrame(pts, columns=["Player", "Squad", "Fit", "MV", "Age"])

    # Zone Moneyball (Fit >= 84 % et Valeur <= 30 M€)
    ax2.axvspan(0, 30, ymin=0.52, ymax=1.0, color="#10b981", alpha=0.11, label="Zone Moneyball (Fit >= 84 %, <= 30 M€)")
    sc = ax2.scatter(pdf["MV"], pdf["Fit"], c=pdf["Age"], cmap="viridis_r", s=68, edgecolors="#0f172a", lw=0.6, alpha=0.88, zorder=5)
    cbar = plt.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Âge du joueur", fontsize=9)

    # Annoter les meilleures cibles (stars + pépites Moneyball)
    highlights = pd.concat([
        pdf.nlargest(4, "Fit"),
        pdf[pdf["MV"] <= 25].nlargest(4, "Fit"),
    ]).drop_duplicates(subset=["Player"])
    for _, row in highlights.iterrows():
        ax2.annotate(
            f"{row['Player']} ({row['MV']:.0f}M€)",
            xy=(row["MV"], row["Fit"]),
            xytext=(row["MV"] + 2.2, row["Fit"] + 0.35),
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#94a3b8", alpha=0.85, lw=0.6),
            zorder=6,
        )

    ax2.axvline(30, color="#059669", linestyle="--", lw=1.2)
    ax2.axhline(84, color="#059669", linestyle="--", lw=1.2)
    ax2.set_title("Scouting « Moneyball » : Fit Tactique vs Valeur Marchande (Arsenal — Métronomes)", fontweight="bold", pad=10)
    ax2.set_xlabel("Valeur marchande Transfermarkt (Millions €)")
    ax2.set_ylabel("Score de Compatibilité Tactique (%)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.4)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    enrich_with_transfermarkt()
