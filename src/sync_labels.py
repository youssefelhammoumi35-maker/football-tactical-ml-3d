"""
src/sync_labels.py
Synchronise proprement les libellés métier (ROLE_METADATA & TEAM_STYLE_METADATA)
dans tous les modèles .joblib, datasets .csv et résumés .json sans modifier les modèles.
"""
from __future__ import annotations

import json
import joblib
import pandas as pd

from src.config import MODELS_DIR, OUTPUT_DIR
from src.player_clustering import ROLE_METADATA
from src.team_styles import TEAM_STYLE_METADATA


def main() -> None:
    # 1. Artefacts .joblib
    gmm_path = MODELS_DIR / "gmm_player_roles.joblib"
    gmm_art = joblib.load(gmm_path)
    old_role_short = {cid: m["short"] for cid, m in gmm_art["role_metadata"].items()}
    old_role_name = {cid: m["name"] for cid, m in gmm_art["role_metadata"].items()}
    gmm_art["role_metadata"] = ROLE_METADATA
    joblib.dump(gmm_art, gmm_path)

    team_path = MODELS_DIR / "kmeans_team_styles.joblib"
    team_art = joblib.load(team_path)
    old_style_short = {sid: m["short"] for sid, m in team_art["style_metadata"].items()}
    team_art["style_metadata"] = TEAM_STYLE_METADATA
    joblib.dump(team_art, team_path)

    fit_path = MODELS_DIR / "tactical_fit_engine.joblib"
    if fit_path.exists():
        fit_art = joblib.load(fit_path)
        fit_art["role_metadata"] = ROLE_METADATA
        fit_art["style_metadata"] = TEAM_STYLE_METADATA
        joblib.dump(fit_art, fit_path)

    # Tables de correspondance ancien -> nouveau libellé
    short_role_map = {old_role_short[cid]: str(ROLE_METADATA[cid]["short"]) for cid in ROLE_METADATA}
    name_role_map = {old_role_name[cid]: str(ROLE_METADATA[cid]["name"]) for cid in ROLE_METADATA}
    short_style_map = {old_style_short[sid]: str(TEAM_STYLE_METADATA[sid]["short"]) for sid in TEAM_STYLE_METADATA}

    # 2. players_clustered.csv
    p_csv = OUTPUT_DIR / "players_clustered.csv"
    df_p = pd.read_csv(p_csv, low_memory=False)
    df_p["Role_Principal"] = df_p["Cluster_ID"].map(lambda c: ROLE_METADATA[int(c)]["name"])
    df_p["Role_Short"] = df_p["Cluster_ID"].map(lambda c: ROLE_METADATA[int(c)]["short"])
    df_p["Role_Secondaire"] = df_p["Cluster_Secondaire_ID"].map(lambda c: ROLE_METADATA[int(c)]["name"])
    df_p.to_csv(p_csv, index=False)

    # 3. teams_clustered.csv
    t_csv = OUTPUT_DIR / "teams_clustered.csv"
    df_t = pd.read_csv(t_csv)
    df_t["Style_Name"] = df_t["Style_ID"].map(lambda s: TEAM_STYLE_METADATA[int(s)]["name"])
    df_t["Style_Short"] = df_t["Style_ID"].map(lambda s: TEAM_STYLE_METADATA[int(s)]["short"])
    df_t.to_csv(t_csv, index=False)

    # 4. clustering_benchmark.json
    cb_path = OUTPUT_DIR / "clustering_benchmark.json"
    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    for r in cb.get("roles", []):
        cid = int(r["cluster_id"])
        r["name"] = ROLE_METADATA[cid]["name"]
        r["short"] = ROLE_METADATA[cid]["short"]
        r["description"] = ROLE_METADATA[cid]["description"]
    if "top_hybrid_pairs" in cb:
        new_pairs = {}
        for k, v in cb["top_hybrid_pairs"].items():
            parts = [short_role_map.get(p.strip(), p.strip()) for p in k.split("+")]
            new_pairs[" + ".join(parts)] = v
        cb["top_hybrid_pairs"] = new_pairs
    for cs in cb.get("case_studies", []):
        cs["role_principal"] = short_role_map.get(cs["role_principal"], name_role_map.get(cs["role_principal"], cs["role_principal"]))
        cs["role_secondaire"] = short_role_map.get(cs["role_secondaire"], name_role_map.get(cs["role_secondaire"], cs["role_secondaire"]))
    cb_path.write_text(json.dumps(cb, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. validation_summary.json
    vs_path = OUTPUT_DIR / "validation_summary.json"
    vs = json.loads(vs_path.read_text(encoding="utf-8"))
    for r in vs.get("per_role_metrics", []):
        cid = int(r["cluster_id"])
        r["role_short"] = ROLE_METADATA[cid]["short"]
        r["role_name"] = ROLE_METADATA[cid]["name"]
    if "confusion_matrix_ordered_labels" in vs:
        vs["confusion_matrix_ordered_labels"] = [
            short_role_map.get(lbl, lbl) for lbl in vs["confusion_matrix_ordered_labels"]
        ]
    for c in vs.get("top_off_diagonal_confusions", []):
        c["true_role"] = short_role_map.get(c["true_role"], c["true_role"])
        c["pred_role"] = short_role_map.get(c["pred_role"], c["pred_role"])
    vs_path.write_text(json.dumps(vs, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. team_styles_summary.json
    ts_path = OUTPUT_DIR / "team_styles_summary.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    for s in ts.get("styles", []):
        sid = int(s["style_id"])
        s["name"] = TEAM_STYLE_METADATA[sid]["name"]
        s["short"] = TEAM_STYLE_METADATA[sid]["short"]
        s["description"] = TEAM_STYLE_METADATA[sid]["description"]
        if "top_overrepresented_roles" in s:
            s["top_overrepresented_roles"] = {
                short_role_map.get(rk, rk): val for rk, val in s["top_overrepresented_roles"].items()
            }
    for key in ["role_share_by_style_pct", "role_lift_by_style"]:
        if key in ts:
            ts[key] = {
                short_style_map.get(sk, sk): {short_role_map.get(rk, rk): val for rk, val in rmap.items()}
                for sk, rmap in ts[key].items()
            }
    for club, seasons in ts.get("trajectories", {}).items():
        for pt in seasons:
            pt["style_short"] = TEAM_STYLE_METADATA[int(pt["style_id"])]["short"]
    ts_path.write_text(json.dumps(ts, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Synchronisation réussie : 9 postes + 5 styles mis à jour dans .joblib, .csv et .json !")


if __name__ == "__main__":
    main()
