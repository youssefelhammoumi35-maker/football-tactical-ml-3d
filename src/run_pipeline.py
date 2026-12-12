"""
src/run_pipeline.py
Orchestrateur unique de bout en bout (Reproductibilité complète : Phases 1 -> Optimisations v2.1).
Usage :
    python -m src.run_pipeline                  # Exécute tout le pipeline
    python -m src.run_pipeline --skip-network   # Saute les téléchargements externes (Kaggle/Transfermarkt)
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time

STAGES: list[tuple[str, str, bool]] = [
    ("Phase 1 — Data Preparation (36 features Per-90)", "src.data_preparation", False),
    ("Phase 2 — PCA & Analyse Parallèle de Horn", "src.pca_analysis", False),
    ("Phase 3 — Clustering Probabiliste GMM (K=9)", "src.player_clustering", False),
    ("Phase 4 — Validation Supervisée 5-fold CV", "src.validation", False),
    ("Phase 5 — Styles d'Équipes K-Means (5 algos)", "src.team_styles", False),
    ("Phase 5B — Moteur Tactical Fit", "src.tactical_fit", False),
    ("Phase 5C — Benchmark 7 Algorithmes Tactical Fit", "src.tactical_fit_benchmark", False),
    ("Phase 6A — Extension Saison 2025-26 (Opta v25)", "src.add_season_2526", True),
    ("Phase 6B — Enrichissement Transfermarkt Moneyball", "src.transfermarkt_enrichment", True),
    ("Phase 7 — Optimisations ML v2.1 (Calibration, PAdj, EB, SHAP, Backtest)", "src.ml_optimizations", False),
    ("Phase 8 — Génération du Rapport de TP (.docx)", "src.generate_tp_report_docx", False),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur complet du pipeline TactiScope IQ.")
    parser.add_argument(
        "--skip-network",
        action="store_true",
        help="Ignore les étapes nécessitant des sources externes (si déjà présentes dans data/).",
    )
    args = parser.parse_args()

    t_global = time.time()
    print("=" * 76)
    print("TactiScope IQ v2.1 — Exécution Reproductible du Pipeline ML Complet")
    print("=" * 76)

    for label, mod_name, is_network in STAGES:
        if args.skip_network and is_network:
            print(f"\n[SKIP] {label} (--skip-network actif)")
            continue
        print(f"\n>>> {label} ({mod_name})")
        t0 = time.time()
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "main"):
            mod.main()
        print(f"<<< OK en {time.time() - t0:.1f}s")

    print("\n" + "=" * 76)
    print(f"PIPELINE COMPLET TERMINÉ AVEC SUCCÈS en {time.time() - t_global:.1f}s")
    print("=" * 76)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERREUR PIPELINE] {exc}", file=sys.stderr)
        sys.exit(1)
