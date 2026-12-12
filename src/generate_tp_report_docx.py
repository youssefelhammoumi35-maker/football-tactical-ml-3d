"""
Générateur du Rapport de TP simple (format Word .docx)
Module : Apprentissage Automatique (Machine Learning) — Master SDSI (S1), FST Fès
Étudiant : Youssef EL HAMMOUMI | Encadrant : Pr. Jamal EL KHAROUBI
"""

from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "reports" / "figures"
OUT_DOCX = BASE_DIR / "reports" / "RAPPORT_TP_ML_FOOTBALL.docx"

NAVY = RGBColor(0x14, 0x2B, 0x52)
BLUE = RGBColor(0x1E, 0x5A, 0xA8)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x67, 0x7A)
GREEN = RGBColor(0x0E, 0x6B, 0x4E)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="142B52"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_heading_1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1E5AA8"/></w:pBdr>'
    )
    pPr.append(pBdr)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = NAVY
    return p


def add_heading_2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11.5)
    run.font.bold = True
    run.font.color.rgb = BLUE
    return p


def add_body(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 5.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    rb = p.add_run(bold_prefix)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10.2)
    rb.font.bold = True
    rb.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = DARK
    return p


def add_callout(doc: Document, title: str, lines: list[str], bg="EEF4FC", border="1E5AA8"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, bg)
    set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    rt = p0.add_run(title)
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = NAVY

    for idx, line in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(line)
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_row: int | None = None):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        set_cell_shading(hdr_cells[j], "142B52")
        set_cell_margins(hdr_cells[j], top=85, bottom=85, left=90, right=90)
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(9.2)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body rows
    for i, row in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        is_hl = highlight_row is not None and i == highlight_row
        bg = "E6F4EE" if is_hl else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row):
            set_cell_shading(cells[j], bg)
            set_cell_margins(cells[j], top=65, bottom=65, left=90, right=90)
            cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.0)
            r.font.bold = is_hl or j == 0
            r.font.color.rgb = GREEN if (is_hl and j == 0) else DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.1):
    path = FIG_DIR / filename
    if not path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.0)
    rc.font.italic = True
    rc.font.color.rgb = MUTED


def add_footer_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("Rapport de TP — Master SDSI (S1) | FST Fès — Youssef EL HAMMOUMI   |   Page ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = MUTED

    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    p._p.append(fld)


def build_report():
    doc = Document()

    # Marges équilibrées (1.8 cm) pour un rapport de TP propre et compact
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
        add_footer_page_number(section)

    # ── En-tête académique compact (style Rapport de TP, pas PFE) ──────────
    header_tbl = doc.add_table(rows=1, cols=1)
    header_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = header_tbl.cell(0, 0)
    set_cell_shading(c, "142B52")
    set_cell_margins(c, top=180, bottom=180, left=220, right=220)

    p_uni = c.paragraphs[0]
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_after = Pt(4)
    ru = p_uni.add_run("UNIVERSITÉ SIDI MOHAMED BEN ABDELLAH — FST FÈS\nMaster Sciences des Données et Systèmes Intelligents (SDSI — S1)")
    ru.font.name = "Calibri"
    ru.font.size = Pt(10)
    ru.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    p_title = c.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run("RAPPORT DE TP — MACHINE LEARNING\nAnalyse Tactique en Football (Top 5 Européen, 2017–2026)")
    rt.font.name = "Calibri"
    rt.font.size = Pt(16.5)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p_meta = c.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_after = Pt(0)
    rm = p_meta.add_run("Réalisé par : Youssef EL HAMMOUMI   •   Encadré par : Pr. Jamal EL KHAROUBI   •   Année : 2025–2026")
    rm.font.name = "Calibri"
    rm.font.size = Pt(10)
    rm.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

    # ── 1. Objectif du TP ──────────────────────────────────────────────────
    add_heading_1(doc, "1. Objectif du TP")
    add_body(
        doc,
        "Ce travail pratique applique des méthodes d'apprentissage non supervisé et supervisé sur des données réelles de football "
        "issues des 5 grands championnats européens (Premier League, La Liga, Serie A, Bundesliga, Ligue 1). "
        "Le projet répond à 3 objectifs précis, en comparant systématiquement plusieurs algorithmes de Machine Learning sur chaque axe :",
    )
    add_bullet(doc, "Axe 1 — Profilage des joueurs : ", "déduire le rôle tactique réel d'un joueur (et repérer les profils hybrides) à partir de ses statistiques Per 90.")
    add_bullet(doc, "Axe 2 — Styles de jeu d'équipes : ", "classifier automatiquement la philosophie collective de chaque équipe à partir de 3 indices tactiques.")
    add_bullet(doc, "Axe 3 — Recommandation Tactical Fit : ", "identifier les joueurs les plus compatibles avec le style d'une équipe cible (avec option Moneyball via Transfermarkt).")

    # ── 2. Présentation simple du Dataset ──────────────────────────────────
    add_heading_1(doc, "2. Présentation du Dataset")
    add_body(
        doc,
        "Les données proviennent de FBref / StatsBomb (statistiques individuelles par saison dans le Top 5 européen), "
        "complétées par la saison 2025-2026 (Kaggle FBref/Opta v25) et enrichies par les valeurs marchandes Transfermarkt.",
    )
    add_styled_table(
        doc,
        ["Source de données", "Usage dans le TP", "Volume brut", "Couverture"],
        [
            ["FBref / StatsBomb (historique)", "Entraînement & validation croisée", "22 929 lignes × 178 cols", "8 saisons complètes (2017–2025)"],
            ["FBref / Opta Kaggle (v25)", "Test hors-échantillon (out-of-time)", "2 433 lignes × 267 cols", "Saison 2025-26 (21 J., 96 clubs)"],
            ["Transfermarkt Open Data", "Valeur marchande (€M), pied, taille", "50 149 joueurs / 656k val.", "Matching 97,54 % (9 saisons)"],
        ],
    )
    add_body(
        doc,
        "Après nettoyage et filtrage, la base d'entraînement contient 11 889 joueurs-saisons et 780 équipes-saisons (2017–2025). "
        "Avec l'ajout de la saison 2025-2026 en inférence hors-échantillon (+1 225 joueurs, +96 équipes), la base finale exploite "
        "13 114 joueurs-saisons et 876 équipes-saisons sur 9 saisons (2017–2026).",
        bold_prefix="Volume exploité : ",
    )

    # ── 3. Préparation des données ─────────────────────────────────────────
    add_heading_1(doc, "3. Préparation des données (Data Preparation)")
    add_body(
        doc,
        "Le fichier CSV brut (encodage utf-8-sig, séparateur ';', virgules décimales) présentait plusieurs biais que nous avons corrigés "
        "avant toute modélisation (reproductibilité garantie avec random_state=42) :",
    )
    add_bullet(doc, "Filtrage qualité : ", "0 doublon brut ; exclusion de 959 gardiens (GK) aux statistiques incomparables ; filtre >= 900 minutes (10 matchs complets, ou >= 600 min en 2025-26) pour éviter les ratios Per 90 instables.")
    add_bullet(doc, "Correction des tacles par tiers : ", "les variables Tkl_Def/Mid/Att 3rd étaient restées en totaux bruts, pénalisant la Ligue 1 2019-20 (saison écourtée COVID). La conversion en Per 90 a supprimé ce biais (pressing Ligue 1 19-20 : -0,702 -> -0,092).")
    add_bullet(doc, "Suppression des redondances & fuites : ", "élimination des colonnes administratives, des variables de succès collectif (+/-), des doubles divisions sur les taux (%) et des variables colinéaires (|r| >= 0,95).")
    add_bullet(doc, "Sélection de 36 variables tactiques Per-90 : ", "réparties sur 5 piliers équilibrés — Création & Finition (7), Progression & Percussion (7), Passes & Distribution (8), Occupation Spatiale (4) et Activité Défensive & Duels (10).")
    add_bullet(doc, "Prétraitement sans fuite : ", "imputation médiane (< 0,9 % de valeurs manquantes), winsorisation aux quantiles 0,5 %–99,5 % (3 281 cellules bornées contre les outliers) et standardisation Z-score (moyenne 0, écart-type 1).")

    # ── 4. Axe 1 — Profilage des joueurs ───────────────────────────────────
    add_heading_1(doc, "4. Axe 1 — Profilage des joueurs (Stats → Rôle tactique)")

    add_heading_2(doc, "4.1 Réduction de dimension (PCA)")
    add_body(
        doc,
        "Une Analyse en Composantes Principales (PCA) est appliquée aux 36 variables standardisées. Le critère de Kaiser (valeurs propres > 1) "
        "et l'analyse parallèle de Horn (95e percentile, 100 simulations) convergent exactement vers d* = 7 composantes principales, "
        "capturant 77,42 % de la variance totale (dont 61,73 % sur les 3 premiers axes : Offensif/Défensif, Volume de Construction, Jeu Direct vs Combiné).",
    )
    add_callout(
        doc,
        "Justification du choix (PCA à 7 dimensions)",
        [
            "• Évite le fléau de la dimensionnalité avant le clustering (les distances se diluent en 36 dimensions).",
            "• Supprime le bruit résiduel et la colinéarité entre statistiques proches, avec un accord exact Kaiser = Horn = 7.",
        ],
    )

    add_heading_2(doc, "4.2 Comparaison des algorithmes de clustering (à K = 9)")
    add_body(
        doc,
        "Une grille de 27 modèles GMM (covariances full, diag, tied × K = 4..12) a été comparée à K-Means et à la CAH (Ward) dans l'espace PCA 7D :",
    )
    add_styled_table(
        doc,
        ["Algorithme (K = 9)", "BIC (↓)", "Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-H. (↑)", "Profils hybrides"],
        [
            ["GMM (full) — Retenu", "284 945,7", "0,1757", "1,7164", "2 750,5", "Oui (22,75 %)"],
            ["GMM (diag)", "294 780,2", "0,1816", "1,5751", "2 908,8", "Oui (23,13 %)"],
            ["GMM (tied)", "296 109,6", "0,1771", "1,6328", "2 731,0", "Oui (18,18 %)"],
            ["K-Means", "N/A", "0,2006", "1,4934", "3 221,8", "Non (rigide)"],
            ["CAH (Ward)", "N/A", "0,1546", "1,6891", "2 719,6", "Non (rigide)"],
        ],
        highlight_row=0,
    )
    add_callout(
        doc,
        "Justification du choix : GMM (covariance='full', K = 9)",
        [
            "1. Meilleur BIC (284 945,7, soit -9 834 pts vs diag) : les rôles de football forment des nuages elliptiques corrélés, pas des sphères.",
            "2. Détection des profils hybrides : K-Means a une Silhouette légèrement plus haute car elle favorise les boules sphériques, mais impose une seule étiquette. Seul le GMM donne des probabilités d'appartenance permettant d'identifier les joueurs hybrides (p_max < 0,80 : 22,75 % sur train, 23,26 % sur 9 saisons, ex. Hakimi ou Valverde).",
            "3. K = 9 offre une lecture métier complète : DC Stoppeur, DC Relanceur, Latéral Défensif, Meneur/Piston, Sentinelle, Métronome, Ailier Liaison, Ailier Percutant, Buteur/Pivot (ARI GMM vs K-Means = 0,6256).",
        ],
    )
    add_figure(
        doc,
        "fig04_gmm_bic_benchmark.png",
        "Figure 1 — Sélection du modèle GMM (critère BIC) et comparaison avec K-Means et CAH Ward (K = 4 à 12).",
        width_in=6.0,
    )

    add_heading_2(doc, "4.3 Validation supervisée des 9 rôles (5-fold Stratified CV)")
    add_body(
        doc,
        "Pour prouver que les 9 rôles découverts sont bien séparables à partir des 36 statistiques Per-90, 4 classifieurs ont été comparés en validation croisée stratifiée 5-fold (prétraitement ajusté à l'intérieur de chaque fold, zéro fuite) :",
    )
    add_styled_table(
        doc,
        ["Classifieur supervisé", "Accuracy 5-fold", "F1-Macro", "Kappa", "Log-Loss (↓)", "Acc. Purs", "Acc. Hybrides", "Temps"],
        [
            ["HistGradientBoosting — Retenu", "91,48 % ± 0,37", "90,32 %", "0,9023", "0,3309", "97,71 %", "70,31 %", "22,4 s"],
            ["Logistic Regression", "90,02 % ± 0,56", "88,42 %", "0,8856", "0,2619", "96,81 %", "66,95 %", "2,8 s"],
            ["Extra Trees", "89,35 % ± 0,50", "87,50 %", "0,8777", "0,4022", "96,06 %", "66,58 %", "11,5 s"],
            ["Random Forest", "88,59 % ± 0,50", "86,96 %", "0,8692", "0,3769", "95,59 %", "64,84 %", "40,7 s"],
        ],
        highlight_row=0,
    )
    add_callout(
        doc,
        "Justification du choix : HistGradientBoosting",
        [
            "• Meilleure Accuracy globale (91,48 %) et meilleur F1-Macro (90,32 %), près de 2× plus rapide que Random Forest.",
            "• Cohérence remarquable : 97,71 % de réussite sur les joueurs purs contre 70,31 % sur les hybrides, confirmant que les seules confusions se produisent aux frontières tactiques naturelles.",
        ],
    )
    add_figure(
        doc,
        "fig07_cv_benchmark_confusion.png",
        "Figure 2 — Comparaison des 4 classifieurs (5-fold CV) et matrice de confusion du meilleur modèle (HistGradientBoosting).",
        width_in=6.0,
    )

    # ── 5. Axe 2 — Classification des styles d'équipes ─────────────────────
    add_heading_1(doc, "5. Axe 2 — Classification des styles d'équipes")
    add_body(
        doc,
        "Les statistiques individuelles sont agrégées par (Équipe, Saison) par moyenne pondérée selon les minutes jouées afin de calculer "
        "3 indices standardisés : Indice de Possession, Indice de Verticalité (jeu direct) et Indice de Pressing Haut. "
        "Nous avons ensuite comparé 5 algorithmes de clustering dans cet espace 3D (à K = 5) :",
    )
    add_styled_table(
        doc,
        ["Algorithme (K = 5)", "Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-H. (↑)", "Stabilité ARI (↑)", "Score (/100)"],
        [
            ["K-Means — Retenu", "0,2599", "1,1013", "384,0", "0,9115", "99,3"],
            ["Spectral Clustering", "0,2613", "1,1101", "375,6", "0,8507", "95,3"],
            ["GMM (full)", "0,2280", "1,2088", "319,1", "0,6406", "49,5"],
            ["CAH (Ward)", "0,2107", "1,3167", "309,6", "0,4429", "19,1"],
            ["BIRCH", "0,2020", "1,2571", "262,9", "0,2618", "6,9"],
        ],
        highlight_row=0,
    )
    add_callout(
        doc,
        "Justification du choix : K-Means (K = 5)",
        [
            "• Dans un espace 3D compact et centré-réduit (780 équipes en train, 876 avec 2025-26), K-Means domine largement (99,3/100) avec les meilleurs indices Davies-Bouldin (1,1013) et Calinski-Harabasz (384,0).",
            "• Sa stabilité par ré-échantillonnage bootstrap est excellente (ARI = 0,9115 contre 0,64 pour GMM et 0,44 pour CAH).",
            "• Les 5 styles obtenus sont très clairs : Domination Totale (Possession & Pressing Haut), Contrôle Patient & Bloc Médian, Gegenpressing & Transitions Directes, Bloc Bas Compact, et Jeu Direct & Transitions Longues.",
        ],
    )
    add_figure(
        doc,
        "fig09_team_kmeans_selection.png",
        "Figure 3 — Choix du nombre optimal de styles d'équipes (K = 5) et qualité du partitionnement K-Means.",
        width_in=6.0,
    )

    # ── 6. Axe 3 — Tactical Fit (Recrutement Joueur ↔ Équipe) ──────────────
    add_heading_1(doc, "6. Axe 3 — Adéquation Joueur ↔ Équipe (Tactical Fit)")
    add_body(
        doc,
        "L'objectif est de recommander les joueurs dont les 36 statistiques Per-90 correspondent au style tactique d'une équipe cible. "
        "Pour éviter toute fuite d'information, 7 algorithmes (distances géométriques vs modèles supervisés) ont été comparés en validation croisée "
        "5-fold GroupKFold groupée par club (les joueurs d'un club évalué sont totalement absents de l'entraînement) :",
    )
    add_styled_table(
        doc,
        ["Algorithme", "Famille", "ROC-AUC (↑)", "Precision@10", "NDCG@10", "Gap σ (↑)", "Temps"],
        [
            ["Logistic Regression — Retenu", "Supervisé Linéaire", "0,8200", "70,00 %", "0,7079", "+1,266 σ", "4,02 s"],
            ["HistGradientBoosting", "Supervisé Boosting", "0,7977", "63,33 %", "0,6371", "+1,128 σ", "30,99 s"],
            ["Hybride (Kernel + HGB)", "Ensemble Hybride", "0,7932", "61,78 %", "0,6300", "+1,123 σ", "31,02 s"],
            ["Random Forest", "Supervisé Forêts", "0,7849", "57,78 %", "0,5921", "+1,088 σ", "61,76 s"],
            ["Kernel 36D (pondéré FI)", "Non-paramétrique", "0,6528", "40,67 %", "0,4341", "+0,491 σ", "0,03 s"],
            ["k-NN Cosinus (36D)", "Géométrique", "0,6308", "40,89 %", "0,4052", "+0,422 σ", "0,02 s"],
            ["Mahalanobis (36D)", "Ellipsoïdale", "0,5678", "34,44 %", "0,3552", "+0,231 σ", "0,35 s"],
        ],
        highlight_row=0,
    )
    add_callout(
        doc,
        "Justification du choix : Logistic Regression (Style-Affinity) + Rôle GMM + Transfermarkt",
        [
            "1. Pourquoi les modèles supervisés dominent les distances (+19 pts d'AUC vs k-NN) ? Les métriques géométriques (k-NN, Mahalanobis) traitent toutes les variables de façon trop uniforme, alors que la régression logistique apprend exactement quelles statistiques signent un style d'équipe.",
            "2. Pourquoi Logistic Regression bat HistGradientBoosting (0,8200 vs 0,7977) ? Sur 36 variables continues standardisées, le modèle linéaire régularisé L2 généralise mieux à de nouveaux clubs (GroupKFold) sans sur-apprentissage, tout en étant 7,7× plus rapide.",
            "3. Application pratique : combinée au rôle GMM et aux valeurs marchandes Transfermarkt (€M), cette méthode permet un recrutement ciblé ou en mode Moneyball (meilleur ratio Fit / Prix).",
        ],
    )
    add_figure(
        doc,
        "fig14_tactical_fit_ml_benchmark.png",
        "Figure 4 — Benchmark comparatif des 7 algorithmes de recommandation Tactical Fit (5-fold GroupKFold par club).",
        width_in=6.0,
    )

    # ── 7. Conclusion & Tableau récapitulatif ──────────────────────────────
    add_heading_1(doc, "7. Conclusion et récapitulatif des choix")
    add_styled_table(
        doc,
        ["Étape / Axe", "Algorithmes testés", "Choix final", "Résultat clé", "Pourquoi ce choix ?"],
        [
            ["Réduction", "36 vars vs PCA", "PCA (7 axes)", "77,42 % variance", "Accord exact Kaiser = Horn = 7"],
            ["Axe 1a (Rôles)", "GMM (3 cov.), K-Means, CAH", "GMM full (K=9)", "BIC 284 946 / 22,75 % hyb.", "Clusters elliptiques + probabilités hybrides"],
            ["Axe 1b (Valid.)", "HistGB, LogReg, ET, RF", "HistGradientBoosting", "91,48 % (97,71 % purs)", "Meilleure précision 5-fold CV"],
            ["Axe 2 (Équipes)", "K-Means, Spectral, GMM, CAH, BIRCH", "K-Means (K=5)", "Score 99,3 / ARI 0,9115", "Meilleure stabilité bootstrap en 3D"],
            ["Axe 3 (Fit)", "LogReg, HGB, Hyb., RF, Kernel, kNN, Mahal.", "Logistic Regression", "AUC 0,820 / P@10 70 %", "Meilleure généralisation inter-clubs"],
        ],
    )
    add_body(
        doc,
        "L'ensemble de ces modèles entraînés (.joblib) est intégré dans une application Web interactive 3D (FastAPI + Three.js / Plotly) "
        "qui permet de tester en temps réel la prédiction de rôle, la cartographie des styles d'équipes et la recommandation Moneyball "
        "sur les 13 114 joueurs et 876 équipes (2017–2026).",
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Rapport TP généré avec succès : {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_report()
