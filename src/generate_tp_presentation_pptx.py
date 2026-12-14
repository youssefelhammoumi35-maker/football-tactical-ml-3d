"""
src/generate_tp_presentation_pptx.py
Génère une présentation PowerPoint (.pptx, 16:9) 100 % orientée Machine Learning
pour la soutenance du TP ML — Master SDSI (S1), FST Fès.
Intègre les vraies figures 300 DPI (PCA, BIC GMM, Courbes ROC + Matrices de Confusion
des 3 axes) et des notes présentateur sur chaque diapositive.
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "reports" / "figures"
OUT_PPTX = BASE_DIR / "reports" / "PRESENTATION_TP_ML_FOOTBALL.pptx"

# Palette académique moderne (16:9)
NAVY = RGBColor(0x0F, 0x24, 0x47)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
BLUE_LIGHT = RGBColor(0xDB, 0xEA, 0xFE)
EMERALD = RGBColor(0x04, 0x78, 0x57)
EMERALD_SOFT = RGBColor(0xD1, 0xFA, 0xE5)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_SOFT = RGBColor(0xFE, 0xF3, 0xC7)
SLATE_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, eyebrow: str, title: str, page_num: int, total_pages: int = 11) -> None:
    set_bg(slide, SLATE_BG)

    # Bande supérieure fine navy
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.09))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Eyebrow
    tb_e = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(10.5), Inches(0.28))
    p_e = tb_e.text_frame.paragraphs[0]
    r_e = p_e.add_run()
    r_e.text = eyebrow.upper()
    r_e.font.name = "Calibri"
    r_e.font.size = Pt(10.5)
    r_e.font.bold = True
    r_e.font.color.rgb = BLUE

    # Titre principal
    tb_t = slide.shapes.add_textbox(Inches(0.55), Inches(0.46), Inches(11.8), Inches(0.55))
    p_t = tb_t.text_frame.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = "Calibri"
    r_t.font.size = Pt(23)
    r_t.font.bold = True
    r_t.font.color.rgb = NAVY

    # Filet séparateur
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer discret
    tb_f = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(9.0), Inches(0.28))
    pf = tb_f.text_frame.paragraphs[0]
    rf = pf.add_run()
    rf.text = "TP Machine Learning — Master SDSI (S1) | FST Fès • Youssef EL HAMMOUMI"
    rf.font.name = "Calibri"
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = MUTED

    tb_p = slide.shapes.add_textbox(Inches(11.5), Inches(7.12), Inches(1.3), Inches(0.28))
    pp = tb_p.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run()
    rp.text = f"{page_num} / {total_pages}"
    rp.font.name = "Calibri"
    rp.font.size = Pt(9.5)
    rp.font.bold = True
    rp.font.color.rgb = NAVY


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    accent: RGBColor | None = None,
    bg: RGBColor = CARD_BG,
):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)
    if accent is not None:
        strip = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.06)
        )
        strip.fill.solid()
        strip.fill.fore_color.rgb = accent
        strip.line.fill.background()
    return card


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 12.5,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (bold_part, normal_part) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        p.line_spacing = 1.15
        if bold_part:
            rb = p.add_run()
            rb.text = bold_part
            rb.font.name = "Calibri"
            rb.font.size = Pt(font_size)
            rb.font.bold = True
            rb.font.color.rgb = INK
        if normal_part:
            rn = p.add_run()
            rn.text = normal_part
            rn.font.name = "Calibri"
            rn.font.size = Pt(font_size)
            rn.font.color.rgb = MUTED


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    highlight_row: int | None = 0,
    font_size: float = 10.5,
):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, row in enumerate(rows):
        is_hl = highlight_row is not None and i == highlight_row
        bg = EMERALD_SOFT if is_hl else (SLATE_BG if i % 2 == 1 else WHITE)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or j == 0
            r.font.color.rgb = EMERALD if (is_hl and j == 0) else INK
    return tbl


def add_picture_fit(slide, img_name: str, left: float, top: float, max_w: float, max_h: float) -> None:
    path = FIG_DIR / img_name
    if not path.exists():
        return
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_presentation() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 — COVER ACADÉMIQUE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)

    # Accent vertical gauche
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), SLIDE_H)
    acc.fill.solid()
    acc.fill.fore_color.rgb = RGBColor(0x3B, 0x82, 0xF6)
    acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(0.85), Inches(11.5), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "UNIVERSITÉ SIDI MOHAMED BEN ABDELLAH • FST FÈS • MASTER SDSI (S1)"
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    tb2 = s1.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.6), Inches(1.9))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = "Analyse Tactique en Football\npar Apprentissage Automatique"
    r2.font.name = "Calibri"
    r2.font.size = Pt(40)
    r2.font.bold = True
    r2.font.color.rgb = WHITE

    tb3 = s1.shapes.add_textbox(Inches(0.9), Inches(3.55), Inches(11.2), Inches(0.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    r3 = p3.add_run()
    r3.text = "TP Machine Learning — Benchmark multi-algorithmes sur le Top 5 Européen (2017–2026) :\nProfilage de postes (PCA + GMM), Styles d'équipes (K-Means) & Recrutement Tactical Fit (LogReg + SHAP)"
    r3.font.name = "Calibri"
    r3.font.size = Pt(16)
    r3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 3 KPI Pills sur la cover
    pills = [
        ("13 114 Joueurs • 876 Équipes", "9 saisons (2017–2026) + Transfermarkt", RGBColor(0x1E, 0x40, 0xAF)),
        ("16 Algorithmes Comparés", "Clustering, Classification 5-fold CV & GroupKFold", RGBColor(0x06, 0x5F, 0x46)),
        ("Validation Sans Leakage", "ROC-AUC jusqu'à 0,994 • Backtest 227 transferts", RGBColor(0x92, 0x40, 0x0E)),
    ]
    for idx, (pt1, pt2, pcol) in enumerate(pills):
        x = 0.9 + idx * 3.9
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.75), Inches(3.65), Inches(1.05))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = pcol
        box.line.fill.background()
        tbp = s1.shapes.add_textbox(Inches(x + 0.18), Inches(4.88), Inches(3.3), Inches(0.82))
        tfp = tbp.text_frame
        tfp.word_wrap = True
        pp1 = tfp.paragraphs[0]
        rp1 = pp1.add_run()
        rp1.text = pt1
        rp1.font.name = "Calibri"
        rp1.font.size = Pt(14)
        rp1.font.bold = True
        rp1.font.color.rgb = WHITE
        pp2 = tfp.add_paragraph()
        rp2 = pp2.add_run()
        rp2.text = pt2
        rp2.font.name = "Calibri"
        rp2.font.size = Pt(10.5)
        rp2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    tb_m = s1.shapes.add_textbox(Inches(0.9), Inches(6.35), Inches(11.5), Inches(0.6))
    pm = tb_m.text_frame.paragraphs[0]
    rm = pm.add_run()
    rm.text = "Réalisé par : Youssef EL HAMMOUMI   |   Encadré par : Pr. Jamal EL KHAROUBI   |   Année universitaire 2025–2026"
    rm.font.name = "Calibri"
    rm.font.size = Pt(13)
    rm.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    set_notes(s1, "Présentation du TP Machine Learning : étude complète sur 9 saisons du Top 5 européen structurée en 3 axes ML, avec benchmark systématique des algorithmes et protocole de validation strict sans fuite de données.")

    # =========================================================================
    # SLIDE 2 — PROBLÉMATIQUE ML & ARCHITECTURE DU PIPELINE
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "01 • Problématique & Méthodologie", "3 Tâches de Machine Learning dans un Pipeline Sans Fuite de Données", 2)

    # Frise pipeline en haut (5 étapes)
    steps = [
        ("1. DONNÉES", "22 929 lignes brutes\n+ Opta 25-26 + TM", NAVY),
        ("2. PRÉTRAITEMENT", "36 variables Per-90\nWinsor. + Z-score", BLUE),
        ("3. PCA (7D)", "77,42 % variance\nKaiser = Horn = 7", BLUE),
        ("4. MODÉLISATION", "Axe 1 • Axe 2 • Axe 3\n16 algos comparés", EMERALD),
        ("5. VALIDATION", "5-fold CV, GroupKFold,\nROC-AUC & Backtest", AMBER),
    ]
    for i, (st_t, st_d, col) in enumerate(steps):
        x = 0.55 + i * 2.48
        add_card(s2, x, 1.32, 2.32, 1.32, accent=col)
        tb = s2.shapes.add_textbox(Inches(x + 0.12), Inches(1.48), Inches(2.08), Inches(1.05))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = st_t
        r0.font.name = "Calibri"
        r0.font.size = Pt(12)
        r0.font.bold = True
        r0.font.color.rgb = col
        p1 = tf.add_paragraph()
        p1.space_before = Pt(4)
        r1 = p1.add_run()
        r1.text = st_d
        r1.font.name = "Calibri"
        r1.font.size = Pt(11)
        r1.font.color.rgb = INK

    # 3 cartes Objectifs ML
    axes = [
        (
            "AXE 1 — Apprentissage Non Supervisé & Supervisé",
            "Profilage de Postes & Profils Hybrides",
            BLUE,
            [
                ("Entrée : ", "36 statistiques individuelles Per 90 → PCA 7D."),
                ("Clustering : ", "Grille 27 GMM vs K-Means vs CAH Ward (K=9)."),
                ("Validation : ", "4 classifieurs en 5-fold Stratified CV (HistGB, LogReg, ET, RF)."),
                ("Valeur ajoutée : ", "Probabilités a posteriori + détection des hybrides (23,3 %)."),
            ],
        ),
        (
            "AXE 2 — Clustering Macro & Validation",
            "Classification des Styles de Jeu d'Équipes",
            EMERALD,
            [
                ("Entrée : ", "Agrégation pondérée par minutes → 3 indices Z-score."),
                ("Benchmark : ", "5 algorithmes (K-Means, Spectral, GMM, CAH, BIRCH)."),
                ("Stabilité : ", "Bootstrap ARI (15 ré-échantillons) + validation supervisée 5-fold."),
                ("Sortie : ", "5 philosophies collectives + trajectoires 2017–2026."),
            ],
        ),
        (
            "AXE 3 — Ranking, Explicabilité & Backtest",
            "Recommandation Tactical Fit (Joueur ↔ Club)",
            AMBER,
            [
                ("Protocole strict : ", "5-fold GroupKFold groupé par club (zéro fuite club)."),
                ("Benchmark : ", "7 méthodes : 4 supervisées vs 3 distances géométriques."),
                ("Explicabilité : ", "Valeurs SHAP analytiques exactes par recrue (< 0,1 ms)."),
                ("Preuve terrain : ", "Backtest temporel sur 227 vrais transferts Top 5 (2024-25)."),
            ],
        ),
    ]
    for i, (ey, ti, col, blts) in enumerate(axes):
        x = 0.55 + i * 4.15
        add_card(s2, x, 2.92, 3.93, 3.92, accent=col)
        tbt = s2.shapes.add_textbox(Inches(x + 0.18), Inches(3.1), Inches(3.58), Inches(0.8))
        tft = tbt.text_frame
        tft.word_wrap = True
        pe = tft.paragraphs[0]
        re = pe.add_run()
        re.text = ey
        re.font.name = "Calibri"
        re.font.size = Pt(10)
        re.font.bold = True
        re.font.color.rgb = col
        pt = tft.add_paragraph()
        rt = pt.add_run()
        rt.text = ti
        rt.font.name = "Calibri"
        rt.font.size = Pt(15)
        rt.font.bold = True
        rt.font.color.rgb = NAVY
        add_bullets(s2, x + 0.18, 3.92, 3.58, 2.75, blts, font_size=11.8)

    set_notes(s2, "Insister sur la rigueur ML : chaque axe pose un problème d'apprentissage différent, compare plusieurs familles d'algorithmes, et utilise un protocole de validation adapté (StratifiedKFold, Bootstrap ARI, GroupKFold par club).")

    # =========================================================================
    # SLIDE 3 — DONNÉES & PRÉPARATION
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "02 • Data Engineering & Audit", "Préparation des Données : Filtrage, Corrections & Pipeline scikit-learn", 3)

    # Colonne gauche : sources + anomalies
    add_card(s3, 0.55, 1.28, 6.1, 2.45, accent=NAVY)
    add_table(
        s3, 0.72, 1.48, 5.76, 2.05,
        ["Source de données", "Volume brut", "Usage ML"],
        [
            ["FBref / StatsBomb (2017–2025)", "22 929 × 178", "Train (11 889 j. / 780 éq.)"],
            ["FBref / Opta Kaggle v25 (25-26)", "2 433 × 267", "Test out-of-time (+1 225 j.)"],
            ["Transfermarkt Open Data", "50k j. / 656k val.", "Matching 97,54 % (Moneyball)"],
        ],
        highlight_row=None,
        font_size=10.5,
    )

    add_card(s3, 0.55, 3.92, 6.1, 2.95, accent=AMBER)
    tb3a = s3.shapes.add_textbox(Inches(0.75), Inches(4.06), Inches(5.7), Inches(0.35))
    r3a = tb3a.text_frame.paragraphs[0].add_run()
    r3a.text = "4 Anomalies Critiques Détectées & Corrigées Avant ML"
    r3a.font.name = "Calibri"
    r3a.font.size = Pt(13.5)
    r3a.font.bold = True
    r3a.font.color.rgb = NAVY
    add_bullets(
        s3, 0.75, 4.46, 5.7, 2.3,
        [
            ("1. Biais COVID (Ligue 1 19-20) : ", "tacles par tiers restés en totaux bruts → conversion Per 90 corrige l'indice de pressing (-0,702 → -0,092)."),
            ("2. Doubles divisions : ", "séparation stricte taux (%) vs comptages via flag is_rate."),
            ("3. Colinéarité & fuites : ", "retrait de 23 paires |r| ≥ 0,99 et des stats de résultat (+/-)."),
            ("4. Filtres qualité : ", "0 doublon, 959 gardiens (GK) exclus, seuil ≥ 900 min (≥ 600 en 25-26)."),
        ],
        font_size=11.3,
    )

    # Colonne droite : Pipeline sklearn + 5 piliers
    add_card(s3, 6.85, 1.28, 5.93, 2.65, accent=BLUE)
    tb3b = s3.shapes.add_textbox(Inches(7.05), Inches(1.42), Inches(5.5), Inches(0.35))
    r3b = tb3b.text_frame.paragraphs[0].add_run()
    r3b.text = "Pipeline scikit-learn Sérialisé (Zéro Data Leakage)"
    r3b.font.name = "Calibri"
    r3b.font.size = Pt(13.5)
    r3b.font.bold = True
    r3b.font.color.rgb = NAVY
    add_bullets(
        s3, 7.05, 1.82, 5.5, 2.0,
        [
            ("Étape 1 — SimpleImputer(median) : ", "< 0,9 % de valeurs manquantes (ex. % dribbles d'un DC sans dribble)."),
            ("Étape 2 — QuantileWinsorizer [0,5 % ; 99,5 %] : ", "3 281 cellules écrêtées (protège la covariance GMM des outliers)."),
            ("Étape 3 — StandardScaler (Z-score) : ", "moyenne 0, écart-type 1 (indispensable pour PCA, GMM et modèles linéaires)."),
            ("Inférence 2025-26 : ", "transform() uniquement sur le pipeline figé 2017–2025."),
        ],
        font_size=11.3,
    )

    add_card(s3, 6.85, 4.12, 5.93, 2.75, accent=EMERALD)
    tb3c = s3.shapes.add_textbox(Inches(7.05), Inches(4.26), Inches(5.5), Inches(0.35))
    r3c = tb3c.text_frame.paragraphs[0].add_run()
    r3c.text = "Sélection de 36 Variables Tactiques Per-90 (Max |r| = 0,909)"
    r3c.font.name = "Calibri"
    r3c.font.size = Pt(13.5)
    r3c.font.bold = True
    r3c.font.color.rgb = NAVY
    add_bullets(
        s3, 7.05, 4.66, 5.5, 2.1,
        [
            ("Création & Finition (7) : ", "npxG, xAG, Sh/90, SoT%, SCA, PPA, CrsPA."),
            ("Progression & Percussion (7) : ", "PrgC, PrgP, PrgR, Carries 1/3 & CPA, Take-Ons."),
            ("Passes & Distribution (8) : ", "Cmp, Cmp%, Long Att & %, 1/3, Crs, Sw, TB."),
            ("Occupation Spatiale (4) : ", "Touches Def 3rd, Mid 3rd, Att 3rd, Att Pen."),
            ("Défense & Duels (10) : ", "Tacles par tiers, Tkl%, Int, Blocks, Clr, Recov, Aériens."),
        ],
        font_size=11.2,
    )
    set_notes(s3, "Mettre en avant l'audit critique des données : la découverte du biais COVID sur les tacles non divisés par 90 minutes et la sélection de 36 variables équilibrées évitant le fléau de la dimensionnalité.")

    # =========================================================================
    # SLIDE 4 — RÉDUCTION DE DIMENSION (PCA)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "03 • Réduction de Dimension", "Analyse en Composantes Principales : Convergence Exacte Kaiser = Horn = 7", 4)

    add_card(s4, 0.55, 1.28, 7.15, 5.6, accent=BLUE)
    add_picture_fit(s4, "fig01_pca_scree_variance.png", 0.65, 1.42, 6.95, 5.3)

    add_card(s4, 7.9, 1.28, 4.88, 2.55, accent=EMERALD)
    tb4a = s4.shapes.add_textbox(Inches(8.1), Inches(1.42), Inches(4.5), Inches(0.35))
    r4a = tb4a.text_frame.paragraphs[0].add_run()
    r4a.text = "Pourquoi d* = 7 Composantes ?"
    r4a.font.name = "Calibri"
    r4a.font.size = Pt(14)
    r4a.font.bold = True
    r4a.font.color.rgb = NAVY
    add_bullets(
        s4, 8.1, 1.82, 4.5, 1.9,
        [
            ("Critère de Kaiser (λ > 1) : ", "7 axes retenus."),
            ("Analyse Parallèle de Horn (95e pct, 100 MC) : ", "7 axes retenus (accord parfait !)."),
            ("Variance expliquée : ", "77,42 % sur 7 axes (61,73 % en 3D)."),
            ("Impact GMM : ", "covariance réduite de 666 à 28 paramètres/cluster."),
        ],
        font_size=11.5,
    )

    add_card(s4, 7.9, 4.02, 4.88, 2.86, accent=NAVY)
    tb4b = s4.shapes.add_textbox(Inches(8.1), Inches(4.16), Inches(4.5), Inches(0.35))
    r4b = tb4b.text_frame.paragraphs[0].add_run()
    r4b.text = "Interprétation Métier des Loadings"
    r4b.font.name = "Calibri"
    r4b.font.size = Pt(14)
    r4b.font.bold = True
    r4b.font.color.rgb = NAVY
    add_bullets(
        s4, 8.1, 4.56, 4.5, 2.2,
        [
            ("PC1 (36,1 %) — Hauteur terrain : ", "PrgR (+0,92), Att 3rd (+0,86) vs Def 3rd (-0,86), Clr (-0,77)."),
            ("PC2 (17,6 %) — Construction : ", "PrgP (+0,88), 1/3 (+0,78) vs Aériens (-0,51), npxG (-0,37)."),
            ("PC3 (8,0 %) — Couloir vs Axe : ", "Long Cmp% (+0,73) vs Centres surface (-0,65), Centres (-0,54)."),
        ],
        font_size=11.4,
    )
    set_notes(s4, "Expliquer l'intérêt mathématique double de la PCA : supprimer la colinéarité et stabiliser l'estimation des matrices de covariance complètes du GMM (28 paramètres au lieu de 666 par cluster).")

    # =========================================================================
    # SLIDE 5 — AXE 1a : CLUSTERING PROBABILISTE GMM
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "04 • Axe 1 (Non Supervisé) — Profilage des Joueurs", "Comparaison GMM (27 modèles) vs K-Means vs CAH Ward → Choix GMM Full (K=9)", 5)

    add_card(s5, 0.55, 1.28, 6.75, 5.6, accent=BLUE)
    add_picture_fit(s5, "fig04_gmm_bic_benchmark.png", 0.65, 1.42, 6.55, 5.3)

    add_card(s5, 7.5, 1.28, 5.28, 2.55, accent=EMERALD)
    add_table(
        s5, 7.65, 1.46, 4.98, 2.2,
        ["Algorithme (K=9)", "BIC (↓)", "Silh. (↑)", "DB (↓)", "Hybrides"],
        [
            ["GMM (full) ★", "284 946", "0,176", "1,716", "Oui (23,3%)"],
            ["GMM (diag)", "294 780", "0,182", "1,575", "Oui"],
            ["GMM (tied)", "296 110", "0,177", "1,633", "Oui"],
            ["K-Means", "N/A", "0,201", "1,493", "Non"],
            ["CAH (Ward)", "N/A", "0,155", "1,689", "Non"],
        ],
        highlight_row=0,
        font_size=10.0,
    )

    add_card(s5, 7.5, 4.02, 5.28, 2.86, accent=NAVY)
    tb5 = s5.shapes.add_textbox(Inches(7.7), Inches(4.15), Inches(4.9), Inches(0.35))
    r5 = tb5.text_frame.paragraphs[0].add_run()
    r5.text = "Justification du Choix : GMM (full, K=9)"
    r5.font.name = "Calibri"
    r5.font.size = Pt(13.5)
    r5.font.bold = True
    r5.font.color.rgb = NAVY
    add_bullets(
        s5, 7.7, 4.53, 4.9, 2.25,
        [
            ("BIC dominant (-9 834 pts vs diag) : ", "les postes forment des nuages elliptiques corrélés, pas des boules sphériques."),
            ("Pourquoi pas K-Means malgré Silh. 0,201 ? ", "La Silhouette favorise les sphères, mais K-Means impose une affectation rigide (0/1)."),
            ("Détection des hybrides (p1 < 0,75 & p2 ≥ 0,20) : ", "3 050 joueurs polyvalents (ex. Hakimi : 66 % Meneur/Piston + 34 % Relayeur)."),
        ],
        font_size=11.2,
    )
    set_notes(s5, "Répondre d'avance à la question classique sur la Silhouette : K-Means a une meilleure Silhouette euclidienne par construction, mais seul le GMM full modélise les covariances elliptiques et produit les probabilités d'appartenance pour détecter les profils hybrides.")

    # =========================================================================
    # SLIDE 6 — AXE 1b : VALIDATION SUPERVISÉE (ROC + MATRICE DE CONFUSION)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "05 • Axe 1 (Supervisé) — Validation 5-fold Stratified CV", "Courbes ROC (AUC = 0,9941), Accuracy & Matrice de Confusion 9×9", 6)

    add_card(s6, 0.55, 1.24, 12.23, 3.85, accent=BLUE)
    add_picture_fit(s6, "eval_axe1_roc_confusion.png", 0.65, 1.32, 12.03, 3.68)

    add_card(s6, 0.55, 5.22, 7.25, 1.72, accent=EMERALD)
    add_table(
        s6, 0.68, 5.34, 7.0, 1.48,
        ["Classifieur (5-fold CV)", "Accuracy", "Macro-F1", "ROC-AUC", "Log-Loss (↓)"],
        [
            ["HistGradientBoosting ★", "91,24 %", "90,01 %", "0,9941", "0,2296 (calibré)"],
            ["Logistic Regression", "90,02 %", "88,41 %", "0,9926", "0,2619"],
            ["Extra Trees", "89,29 %", "87,45 %", "0,9925", "0,4031"],
            ["Random Forest", "88,77 %", "87,14 %", "0,9919", "0,3743"],
        ],
        highlight_row=0,
        font_size=9.8,
    )

    add_card(s6, 7.98, 5.22, 4.8, 1.72, accent=NAVY)
    add_bullets(
        s6, 8.14, 5.35, 4.5, 1.5,
        [
            ("Séparabilité prouvée : ", "97,71 % d'Accuracy sur les joueurs purs vs 70,31 % sur les hybrides."),
            ("Confusions naturelles : ", "uniquement aux frontières tactiques (DC Relanceur ↔ Stoppeur 8,6 %, Ailier ↔ MO 8,4 %)."),
        ],
        font_size=11.0,
    )
    set_notes(s6, "Souligner l'écart entre joueurs purs (97,71 %) et hybrides (70,31 %) : c'est la meilleure validation croisée possible de la cohérence du clustering GMM.")

    # =========================================================================
    # SLIDE 7 — AXE 2 : STYLES D'ÉQUIPES (5 ALGOS + ROC & CM 5x5)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "06 • Axe 2 (Macro-Analyse) — Styles de Jeu d'Équipes", "K-Means (K=5) Domine 5 Algorithmes (ARI = 0,912) • Validation ROC = 0,9937", 7)

    add_card(s7, 0.55, 1.24, 12.23, 3.72, accent=EMERALD)
    add_picture_fit(s7, "eval_axe2_roc_confusion.png", 0.65, 1.32, 12.03, 3.55)

    # Tableau clustering 5 algos à gauche + synthèse supervisée à droite
    add_card(s7, 0.55, 5.10, 7.1, 1.84, accent=NAVY)
    add_table(
        s7, 0.68, 5.22, 6.84, 1.62,
        ["Clustering 3D (K=5)", "Silhouette", "Davies-B. (↓)", "ARI Boot. (↑)", "Score /100"],
        [
            ["K-Means ★", "0,2599", "1,1013", "0,9115", "99,3"],
            ["Spectral Clustering", "0,2613", "1,1101", "0,8507", "95,3"],
            ["GMM (full)", "0,2280", "1,2088", "0,6406", "49,5"],
            ["CAH (Ward) / BIRCH", "0,211 / 0,202", "1,317 / 1,257", "0,443 / 0,262", "19,1 / 6,9"],
        ],
        highlight_row=0,
        font_size=9.8,
    )

    add_card(s7, 7.82, 5.10, 4.96, 1.84, accent=EMERALD)
    add_bullets(
        s7, 7.98, 5.22, 4.65, 1.65,
        [
            ("Validation supervisée (5-fold CV) : ", "LogisticRegression atteint 92,44 % d'Accuracy (AUC 0,9937) vs HistGB 83,6 %."),
            ("Séparation tactique nette : ", "0,0 % de confusion entre Possession & Pressing et Bloc Bas / Jeu Direct."),
            ("5 styles : ", "Possession & Pressing, Jeu Placé, Gegenpressing, Bloc Bas, Jeu Direct."),
        ],
        font_size=10.8,
    )
    set_notes(s7, "Dans un espace 3D compact (Possession, Verticalité, Pressing Haut), K-Means obtient la meilleure stabilité bootstrap (ARI = 0,9115). En validation supervisée depuis les 18 stats collectives, LogisticRegression atteint 92,44 % (AUC 0,9937).")

    # =========================================================================
    # SLIDE 8 — AXE 3 : TACTICAL FIT (7 MÉTHODES, GROUPKFOLD, ROC + CM)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "07 • Axe 3 (Recrutement) — Tactical Fit Joueur ↔ Équipe", "Benchmark des 7 Méthodes en 5-fold GroupKFold (Hors-Club) • ROC-AUC = 0,8191", 8)

    add_card(s8, 0.55, 1.24, 12.23, 3.65, accent=AMBER)
    add_picture_fit(s8, "eval_axe3_roc_confusion.png", 0.65, 1.32, 12.03, 3.48)

    add_card(s8, 0.55, 5.02, 7.55, 1.92, accent=NAVY)
    add_table(
        s8, 0.68, 5.12, 7.3, 1.74,
        ["Méthode (5-fold GroupKFold)", "ROC-AUC (↑)", "P@10", "Accuracy (Top-1)", "Famille"],
        [
            ["LogisticRegression ★", "0,8191", "70,0 %", "51,11 % (2,56×)", "Supervisé Linéaire"],
            ["HistGradientBoosting", "0,7987", "63,3 %", "48,61 %", "Supervisé Boosting"],
            ["Hybride (Kernel + HGB)", "0,7917", "61,8 %", "48,48 %", "Ensemble"],
            ["RandomForest", "0,7852", "57,8 %", "46,78 %", "Supervisé Forêts"],
            ["k-NN / Kernel / Mahalanobis", "0,705 / 0,688 / 0,546", "40,9 / 40,7 / 34,4", "34,8 / 31,9 / 48,1", "Distances 36D"],
        ],
        highlight_row=0,
        font_size=9.4,
    )

    add_card(s8, 8.26, 5.02, 4.52, 1.92, accent=AMBER)
    add_bullets(
        s8, 8.42, 5.14, 4.2, 1.72,
        [
            ("Supervisé >> Distances (+11 à +27 pts AUC) : ", "apprend les poids discriminants de chaque style."),
            ("Pourquoi LogReg bat HistGB ? ", "Meilleure généralisation inter-clubs (GroupKFold) sur 36 vars Z-score + 7,7× plus rapide."),
            ("Continuité tactique : ", "0,0 % de confusion entre Possession et Jeu Direct."),
        ],
        font_size=10.6,
    )
    set_notes(s8, "Bien rappeler la difficulté de la tâche Axe 3 : prédire le style d'un club INCONNU (GroupKFold) à partir d'un seul joueur. Baseline aléatoire = 20 % ; LogisticRegression atteint 51,1 % Top-1, 70 % de Precision@10 et 0,8191 d'AUC.")

    # =========================================================================
    # SLIDE 9 — OPTIMISATIONS ML AVANCÉES (CALIBRATION, BACKTEST, SHAP, PADJ)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "08 • Ingénierie ML Avancée (v2.1)", "4 Optimisations Quantifiées : Calibration, Backtest Transferts, SHAP & PAdj", 9)

    cards_opt = [
        (
            "1. CALIBRATION PROBABILISTE (TEMPERATURE SCALING)",
            "Log-Loss : 0,3070 → 0,2296 (-25,21 %)",
            EMERALD,
            [
                ("Problème : ", "HistGradientBoosting sur-confiant (Log-Loss 0,307 vs 0,262 LogReg)."),
                ("Solution : ", "Temperature Scaling multiclasse (Guo et al., ICML 2017, T = 2,01)."),
                ("Gain : ", "-25,21 % de Log-Loss et Brier amélioré, tout en préservant 100 % de l'Accuracy (91,24 %)."),
            ],
        ),
        (
            "2. BACKTEST TEMPOREL (227 VRAIS TRANSFERTS 2024-25)",
            "Titulaires : 34,37 % vs < 1800m : 27,17 %",
            BLUE,
            [
                ("Protocole strict : ", "modèle entraîné UNIQUEMENT sur 2017–2024 (zéro fuite future)."),
                ("Évaluation : ", "227 transferts réels Top 5 scorés avec leurs stats AVANT transfert."),
                ("Résultat : ", "Fit moyen club réel = 30,34 % (Lift 1,52× vs hasard 20 %), +7,20 pts pour les titulaires ≥ 1800 min !"),
            ],
        ),
        (
            "3. EXPLICABILITÉ ANALYTIQUE SHAP (< 0,1 ms)",
            "φ_j(x, s) = w_{s,j} · (x_j − μ_j)",
            AMBER,
            [
                ("Objectif : ", "supprimer l'effet boîte noire dans la recommandation Tactical Fit."),
                ("Méthode : ", "contributions SHAP linéaires exactes en log-odds pour chaque recrue."),
                ("Exemple (Curtis Jones → Arsenal) : ", "+31,4 % Passes réussies, +11,0 % Passes 1/3, vigilance -14,7 % PrgP."),
            ],
        ),
        (
            "4. DÉFENSE PAdj & EMPIRICAL BAYES (2025-26)",
            "Biais possession défense : -58,7 % (|r| 0,184 → 0,076)",
            NAVY,
            [
                ("PAdj (Sigmoïde StatsBomb) : ", "neutralise le biais qui pénalise les défenseurs des équipes à forte possession (Clr, Blocks, Tkl_Def, Int)."),
                ("Drift 2025-26 analysé : ", "taux hybrides 28,2 % (21 journées) vs 22,8 % historique, quantifié par Empirical Bayes Shrinkage."),
            ],
        ),
    ]
    positions = [(0.55, 1.32), (6.80, 1.32), (0.55, 4.22), (6.80, 4.22)]
    for (ey, headline, col, blts), (x, y) in zip(cards_opt, positions):
        add_card(s9, x, y, 5.98, 2.68, accent=col)
        tb = s9.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.16), Inches(5.6), Inches(0.75))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = ey
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.2)
        r0.font.bold = True
        r0.font.color.rgb = col
        p1 = tf.add_paragraph()
        r1 = p1.add_run()
        r1.text = headline
        r1.font.name = "Calibri"
        r1.font.size = Pt(15.5)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        add_bullets(s9, x + 0.18, y + 0.92, 5.6, 1.65, blts, font_size=11.0)
    set_notes(s9, "Cette slide différencie fortement un TP niveau Master : calibration rigoureuse, backtest temporel réel sur 227 transferts prouvant la valeur prédictive hors-échantillon, SHAP individuel et PAdj StatsBomb.")

    # =========================================================================
    # SLIDE 10 — ARCHITECTURE DÉPLOIEMENT & DÉMO LIVE
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "09 • MLOps & Déploiement Full-Stack", "Architecture de Production Modulaire & Scénario de Démonstration Live", 10)

    # 3 couches d'architecture
    layers = [
        (
            "Couche ML & Artefacts (.joblib)",
            NAVY,
            [
                ("Pipeline reproductible : ", "python -m src.run_pipeline (random_state=42)."),
                ("Modèles sérialisés : ", "preprocessing_pipeline, pca_model, gmm_player_roles, calibrated_role_classifiers, kmeans_team_styles, tactical_fit_optimized."),
                ("Zéro re-fit au démarrage : ", "parité stricte entraînement / inférence."),
            ],
        ),
        (
            "Backend FastAPI + MLOps",
            BLUE,
            [
                ("Architecture Clean : ", "app/core/registry.py + 4 routeurs métier (overview, players, teams, scouting)."),
                ("Vectorisation NumPy : ", "zéro iterrows() → requêtes API < 50 ms."),
                ("Qualité industrielle : ", "11 tests automatisés pytest, Dockerfile multi-stage & CI GitHub Actions."),
            ],
        ),
        (
            "Frontend React 19 + TypeScript",
            EMERALD,
            [
                ("Stack moderne : ", "Vite + React 19 + TypeScript (strict) + TanStack Query + Three.js + Plotly."),
                ("100 % autonome hors-ligne : ", "polices et librairies bundlées localement dans app/web/."),
                ("Scénario Démo (3 min) : ", "Simulateur live → Recherche équipe & Cube 3D → Scouting SHAP + Moneyball → Benchmarks."),
            ],
        ),
    ]
    for i, (ti, col, blts) in enumerate(layers):
        x = 0.55 + i * 4.15
        add_card(s10, x, 1.38, 3.93, 4.15, accent=col)
        tb = s10.shapes.add_textbox(Inches(x + 0.18), Inches(1.58), Inches(3.58), Inches(0.45))
        r = tb.text_frame.paragraphs[0].add_run()
        r.text = ti
        r.font.name = "Calibri"
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = col
        add_bullets(s10, x + 0.18, 2.15, 3.58, 3.25, blts, font_size=12.0)

    # Bandeau démo en bas
    add_card(s10, 0.55, 5.75, 12.23, 1.15, accent=AMBER, bg=AMBER_SOFT)
    tbd = s10.shapes.add_textbox(Inches(0.8), Inches(5.92), Inches(11.7), Inches(0.85))
    tfd = tbd.text_frame
    tfd.word_wrap = True
    pd1 = tfd.paragraphs[0]
    rd1 = pd1.add_run()
    rd1.text = "Démonstration Interactive en Direct (http://127.0.0.1:8000) :"
    rd1.font.name = "Calibri"
    rd1.font.size = Pt(13)
    rd1.font.bold = True
    rd1.font.color.rgb = NAVY
    pd2 = tfd.add_paragraph()
    rd2 = pd2.add_run()
    rd2.text = "1) Simulateur Multi-ML (curseurs [P0,5 ; P99,5])   •   2) Recherche joueur (Galaxie 3D) & équipe (Cube 3D)   •   3) Recrutement Tactical Fit + SHAP + Moneyball   •   4) Benchmarks & Matrice de confusion"
    rd2.font.name = "Calibri"
    rd2.font.size = Pt(11.8)
    rd2.font.color.rgb = INK
    set_notes(s10, "Présenter brièvement l'architecture logicielle qui sert les vrais modèles .joblib, puis basculer sur l'application web locale pour une démo rapide des 3 axes.")

    # =========================================================================
    # SLIDE 11 — SYNTHÈSE FINALE & CONCLUSION
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10 • Synthèse & Perspectives", "Récapitulatif des Choix Scientifiques & Conclusion", 11)

    add_card(s11, 0.55, 1.30, 12.23, 3.45, accent=NAVY)
    add_table(
        s11, 0.72, 1.48, 11.9, 3.1,
        ["Étape / Axe", "Algorithmes comparés", "Modèle retenu", "Performance clé", "Justification ML"],
        [
            ["Réduction", "36 vars vs PCA", "PCA (7 axes)", "77,42 % variance", "Accord exact Kaiser = Horn = 7 ; stabilité GMM"],
            ["Axe 1a — Postes", "GMM (3 cov.), K-Means, CAH", "GMM full (K=9)", "BIC 284 946 • 23,3 % hyb.", "Covariances elliptiques + probabilités hybrides"],
            ["Axe 1b — Valid.", "HistGB, LogReg, ET, RF", "HistGB + Temp. Scal.", "91,2 % CV • AUC 0,9941", "97,7 % profils purs ; Log-Loss réduit de -25,2 %"],
            ["Axe 2 — Équipes", "K-Means, Spectral, GMM, CAH, BIRCH", "K-Means (K=5)", "99,3/100 • ARI 0,912", "Meilleure stabilité bootstrap en 3D (AUC CV 0,994)"],
            ["Axe 3 — Fit", "LogReg, HGB, Hyb., RF, kNN, Kern., Mah.", "LogReg + SHAP", "AUC 0,819 • P@10 70 %", "Généralisation GroupKFold + backtest 227 transferts"],
        ],
        highlight_row=None,
        font_size=10.2,
    )

    add_card(s11, 0.55, 4.95, 6.0, 1.95, accent=EMERALD)
    tbc1 = s11.shapes.add_textbox(Inches(0.75), Inches(5.08), Inches(5.6), Inches(0.32))
    rc1 = tbc1.text_frame.paragraphs[0].add_run()
    rc1.text = "Ce que ce TP Démontre"
    rc1.font.name = "Calibri"
    rc1.font.size = Pt(13.5)
    rc1.font.bold = True
    rc1.font.color.rgb = EMERALD
    add_bullets(
        s11, 0.75, 5.44, 5.6, 1.4,
        [
            ("Rigueur avant complexité : ", "la préparation (36 vars, correction COVID) et la validation (GroupKFold, calibration) font la différence."),
            ("Choix guidés par la donnée : ", "chaque algorithme est justifié par un benchmark chiffré et adapté à son espace."),
        ],
        font_size=11.0,
    )

    add_card(s11, 6.78, 4.95, 6.0, 1.95, accent=BLUE)
    tbc2 = s11.shapes.add_textbox(Inches(6.98), Inches(5.08), Inches(5.6), Inches(0.32))
    rc2 = tbc2.text_frame.paragraphs[0].add_run()
    rc2.text = "Perspectives d'Extension"
    rc2.font.name = "Calibri"
    rc2.font.size = Pt(13.5)
    rc2.font.bold = True
    rc2.font.color.rgb = BLUE
    add_bullets(
        s11, 6.98, 5.44, 5.6, 1.4,
        [
            ("Données événementielles & tracking : ", "intégrer Expected Threat (xT) et les graphes de passes (GNN)."),
            ("Apprentissage temporel : ", "modéliser la progression d'âge et la valorisation future (série temporelle)."),
        ],
        font_size=11.0,
    )
    set_notes(s11, "Conclure sur le tableau récapitulatif : chaque choix ML est validé empiriquement sans fuite de données. Remercier le professeur et ouvrir les questions.")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Présentation PowerPoint générée : {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
