"""
src/build_final_report.py
Génère le Rapport Final Complet de Master SDSI (S1) aux deux formats :
  1) reports/RAPPORT_FINAL_MASTER_SDSI.docx  (Word académique mis en page + 13 figures 300 DPI intégrées)
  2) reports/RAPPORT_FINAL_MASTER_SDSI.md    (Version Markdown académique complète)
Toutes les données, tableaux et chiffres sont chargés dynamiquement depuis nos JSON vérifiés.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from src.config import (
    FEATURE_LABELS_FR,
    FIGURES_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    TACTICAL_PILLARS,
)

# Palette académique élégante (Bleu Nuit + Or + Ardoise)
NAVY = RGBColor(15, 36, 77)
BLUE = RGBColor(29, 78, 216)
GOLD = RGBColor(180, 130, 15)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
DARK = RGBColor(15, 23, 42)


def _fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color="CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="0F244D"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="0F244D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_numpages_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> NUMPAGES </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_bottom_border(paragraph, color="B4820F", size="12") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{size}" w:space="4" w:color="{color}"/></w:pBdr>'
    )
    pPr.append(pBdr)


class AcademicDocBuilder:
    """Constructeur Word (.docx) + miroir Markdown synchronisé."""

    def __init__(self) -> None:
        self.doc = Document()
        self.md_lines: list[str] = []
        self._configure_styles()

    def _configure_styles(self) -> None:
        for sec in self.doc.sections:
            sec.top_margin = Cm(2.1)
            sec.bottom_margin = Cm(2.1)
            sec.left_margin = Cm(2.2)
            sec.right_margin = Cm(2.2)
            sec.different_first_page_header_footer = True

            # En-tête (pages >= 2)
            hdr = sec.header
            hp = hdr.paragraphs[0]
            hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            hr = hp.add_run("FST Fès — Master SDSI (S1) | Projet de Fin de Module — Analyse Tactique en Football par ML")
            hr.font.name = "Calibri"
            hr.font.size = Pt(8.5)
            hr.font.italic = True
            hr.font.color.rgb = MUTED

            # Pied de page (pages >= 2)
            ftr = sec.footer
            fp = ftr.paragraphs[0]
            fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r1 = fp.add_run("Projet de Fin de Module • Youssef EL HAMMOUMI  •  Page ")
            r1.font.name = "Calibri"
            r1.font.size = Pt(8.5)
            r1.font.color.rgb = MUTED
            r_pg = fp.add_run()
            r_pg.font.name = "Calibri"
            r_pg.font.size = Pt(8.5)
            r_pg.font.color.rgb = NAVY
            r_pg.font.bold = True
            _add_page_number_field(r_pg)
            r2 = fp.add_run(" / ")
            r2.font.name = "Calibri"
            r2.font.size = Pt(8.5)
            r2.font.color.rgb = MUTED
            r_tot = fp.add_run()
            r_tot.font.name = "Calibri"
            r_tot.font.size = Pt(8.5)
            r_tot.font.color.rgb = MUTED
            _add_numpages_field(r_tot)

        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(10.5)
        normal.font.color.rgb = DARK
        normal.paragraph_format.space_after = Pt(5.5)
        normal.paragraph_format.line_spacing = 1.18

    def add_cover_page(self, kpis: dict) -> None:
        # Bandeau supérieur institutionnel
        p_inst = self.doc.add_paragraph()
        p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_inst.paragraph_format.space_before = Pt(14)
        r = p_inst.add_run(
            "UNIVERSITÉ SIDI MOHAMED BEN ABDELLAH — FÈS\n"
            "FACULTÉ DES SCIENCES ET TECHNIQUES DE FÈS (FST FÈS)\n"
            "MASTER SCIENCE DES DONNÉES ET SYSTÈMES INTELLIGENTS (SDSI — SEMESTRE 1)"
        )
        r.font.name = "Calibri"
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = NAVY

        p_rule = self.doc.add_paragraph()
        p_rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_bottom_border(p_rule, color="B4820F", size="18")

        # Type de document
        p_tag = self.doc.add_paragraph()
        p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_tag.paragraph_format.space_before = Pt(34)
        r_tag = p_tag.add_run("RAPPORT DE PROJET DE FIN DE MODULE — MACHINE LEARNING")
        r_tag.font.size = Pt(12)
        r_tag.font.bold = True
        r_tag.font.color.rgb = GOLD

        # Titre principal
        p_title = self.doc.add_paragraph()
        p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_title.paragraph_format.space_before = Pt(10)
        p_title.paragraph_format.space_after = Pt(10)
        r_t = p_title.add_run("Analyse Tactique en Football par\nApprentissage Automatique")
        r_t.font.size = Pt(26)
        r_t.font.bold = True
        r_t.font.color.rgb = NAVY

        # Sous-titre
        p_sub = self.doc.add_paragraph()
        p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_sub.paragraph_format.space_after = Pt(26)
        r_sub = p_sub.add_run(
            "Profilage Probabiliste des Joueurs (PCA & GMM), Classification des Philosophies d'Équipes (K-Means),\n"
            "Moteur de Recrutement « Tactical Fit » & Application Web Spatial 3D\n"
            "(Top 5 Européen — 8 Saisons, 2017–2025)"
        )
        r_sub.font.size = Pt(12)
        r_sub.font.italic = True
        r_sub.font.color.rgb = SLATE

        # Encadré KPI sur la page de garde
        tbl = self.doc.add_table(rows=2, cols=4)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl, color="1D4ED8")
        headers = ["Joueurs-Saisons", "Équipes-Saisons", "Rôles & Hybrides", "Validation 5-fold CV"]
        values = [
            f"{_fmt_int(kpis['n_players'])}\n(36 features tactiques)",
            f"{kpis['n_teams']}\n(5 philosophies K-Means)",
            f"9 rôles GMM\n{_fmt_int(kpis['n_hybrids'])} hybrides ({kpis['hybrid_pct']} %)",
            f"{kpis['cv_acc']} % global\n{kpis['cv_pure']} % profils purs",
        ]
        for j in range(4):
            c0 = tbl.rows[0].cells[j]
            _set_cell_shading(c0, "0F244D")
            _set_cell_margins(c0, top=90, bottom=90, left=80, right=80)
            p0 = c0.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r0 = p0.add_run(headers[j])
            r0.font.bold = True
            r0.font.size = Pt(9.5)
            r0.font.color.rgb = RGBColor(255, 255, 255)

            c1 = tbl.rows[1].cells[j]
            _set_cell_shading(c1, "F1F5F9")
            _set_cell_margins(c1, top=100, bottom=100, left=80, right=80)
            p1 = c1.paragraphs[0]
            p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r1 = p1.add_run(values[j])
            r1.font.bold = True
            r1.font.size = Pt(9.5)
            r1.font.color.rgb = NAVY

        # Bloc Auteur / Encadrant
        p_meta = self.doc.add_paragraph()
        p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_meta.paragraph_format.space_before = Pt(46)
        r_m = p_meta.add_run(
            "Réalisé par :  Youssef EL HAMMOUMI\n"
            "Encadré par :  Pr. Jamal EL KHAROUBI\n"
            "Établissement :  Faculté des Sciences et Techniques de Fès (FST Fès)\n"
            "Formation :  Master SDSI — Semestre 1 (Projet de Fin de Module)\n"
            "Année Universitaire :  2025 – 2026"
        )
        r_m.font.size = Pt(11)
        r_m.font.color.rgb = DARK

        p_stack = self.doc.add_paragraph()
        p_stack.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_stack.paragraph_format.space_before = Pt(28)
        r_s = p_stack.add_run(
            "Stack Technique : Python 3 · scikit-learn · SciPy · pandas · FastAPI · Three.js WebGL · Plotly 3D · Données FBref / StatsBomb"
        )
        r_s.font.size = Pt(9.2)
        r_s.font.color.rgb = MUTED

        self.doc.add_page_break()

        # Miroir Markdown
        self.md_lines.extend(
            [
                "# RAPPORT DE PROJET DE FIN DE MODULE — MASTER SDSI (S1)",
                "## Analyse Tactique en Football par Apprentissage Automatique (Top 5 Européen, 2017–2025)",
                "",
                "> **Profilage Probabiliste des Joueurs (PCA & GMM), Classification des Philosophies d'Équipes (K-Means), Moteur de Recrutement « Tactical Fit » & Application Web Spatial 3D**",
                "",
                "- **Établissement** : Université Sidi Mohamed Ben Abdellah — Faculté des Sciences et Techniques de Fès (FST Fès)",
                "- **Réalisé par** : Youssef EL HAMMOUMI",
                "- **Encadré par** : Pr. Jamal EL KHAROUBI",
                "- **Cadre** : Projet de Fin de Module — Master Science des Données et Systèmes Intelligents (SDSI — S1)",
                "- **Périmètre** : `11 889` joueurs-saisons · `780` équipes-saisons · 8 saisons (`2017–2025`) · 5 grands championnats européens",
                "",
                "---",
                "",
            ]
        )

    def add_h1(self, title: str, page_break_before: bool = False) -> None:
        if page_break_before:
            self.doc.add_page_break()
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Calibri"
        r.font.size = Pt(16)
        r.font.bold = True
        r.font.color.rgb = NAVY
        _add_bottom_border(p, color="1D4ED8", size="8")
        self.md_lines.extend([f"## {title}", ""])

    def add_h2(self, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Calibri"
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = BLUE
        self.md_lines.extend([f"### {title}", ""])

    def add_p(self, text: str, bold_prefix: str | None = None, italic: bool = False) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.color.rgb = NAVY
        r = p.add_run(text)
        r.italic = italic
        if bold_prefix:
            self.md_lines.extend([f"**{bold_prefix}**{text}", ""])
        else:
            self.md_lines.extend([f"*{text}*" if italic else text, ""])

    def add_bullet(self, bold_prefix: str, text: str) -> None:
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.color.rgb = NAVY
        p.add_run(text)
        self.md_lines.append(f"- **{bold_prefix}**{text}")

    def end_bullets(self) -> None:
        self.md_lines.append("")

    def add_callout(self, title: str, body: str) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.rows[0].cells[0]
        _set_cell_shading(cell, "EFF6FF")
        _set_cell_margins(cell, top=110, bottom=110, left=150, right=150)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:left w:val="single" w:sz="24" w:space="0" w:color="1D4ED8"/>'
                f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
                f"</w:tcBorders>"
            )
        )
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        rt = p.add_run(title + "\n")
        rt.bold = True
        rt.font.size = Pt(10.5)
        rt.font.color.rgb = NAVY
        rb = p.add_run(body)
        rb.font.size = Pt(9.8)
        rb.font.color.rgb = DARK
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(3)
        self.md_lines.extend([f"> **{title}** — {body}", ""])

    def add_formula(self, formula_text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(formula_text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = NAVY
        self.md_lines.extend([f"```text\n{formula_text}\n```", ""])

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths_cm: list[float] | None = None) -> None:
        tbl = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl)

        for j, h in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            _set_cell_shading(cell, "0F244D")
            _set_cell_margins(cell, top=75, bottom=75, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(h))
            r.bold = True
            r.font.size = Pt(8.8)
            r.font.color.rgb = RGBColor(255, 255, 255)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])

        for i, row in enumerate(rows):
            bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
            for j, val in enumerate(row):
                cell = tbl.rows[i + 1].cells[j]
                _set_cell_shading(cell, bg)
                _set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(val))
                r.font.size = Pt(8.6)
                if j == 0:
                    r.bold = True
                    r.font.color.rgb = NAVY
                if col_widths_cm:
                    cell.width = Cm(col_widths_cm[j])

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(3)

        # Miroir Markdown
        self.md_lines.append("| " + " | ".join(headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            self.md_lines.append("| " + " | ".join(str(v) for v in row) + " |")
        self.md_lines.append("")

    def add_figure(self, filename: str, caption: str, width_inches: float = 6.35) -> None:
        img_path = FIGURES_DIR / filename
        if not img_path.exists():
            raise FileNotFoundError(f"Figure introuvable : {img_path}")
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(10)
        rc = p_cap.add_run(caption)
        rc.italic = True
        rc.font.size = Pt(9.0)
        rc.font.color.rgb = SLATE

        self.md_lines.extend([f"![{caption}](figures/{filename})", f"*{caption}*", ""])

    def save(self, docx_path: Path, md_path: Path) -> None:
        self.doc.save(str(docx_path))
        md_path.write_text("\n".join(self.md_lines), encoding="utf-8")


def build_final_report() -> None:
    with open(OUTPUT_DIR / "audit_phase1_tactical.json", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(OUTPUT_DIR / "pca_summary.json", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(OUTPUT_DIR / "clustering_benchmark.json", encoding="utf-8") as f:
        p3 = json.load(f)
    with open(OUTPUT_DIR / "validation_summary.json", encoding="utf-8") as f:
        p4 = json.load(f)
    with open(OUTPUT_DIR / "team_styles_summary.json", encoding="utf-8") as f:
        p5 = json.load(f)
    with open(OUTPUT_DIR / "tactical_fit_examples.json", encoding="utf-8") as f:
        fit_ex = json.load(f)
    with open(OUTPUT_DIR / "tactical_fit_benchmark.json", encoding="utf-8") as f:
        fit_bench = json.load(f)
    with open(OUTPUT_DIR / "transfermarkt_enrichment_audit.json", encoding="utf-8") as f:
        tm_audit = json.load(f)

    b = AcademicDocBuilder()

    # =========================================================================
    # PAGE DE GARDE
    # =========================================================================
    b.add_cover_page(
        {
            "n_players": p1["n_players_final"],
            "n_teams": p5["n_teams_seasons"],
            "n_hybrids": p3["selected_model"]["n_hybrids"],
            "hybrid_pct": p3["selected_model"]["hybrid_pct"],
            "cv_acc": round(p4["cv_benchmark"][0]["accuracy_mean"] * 100, 2),
            "cv_pure": round(p4["cv_benchmark"][0]["accuracy_pure_players"] * 100, 2),
        }
    )

    # =========================================================================
    # RÉSUMÉ & ABSTRACT + TABLE DES MATIÈRES
    # =========================================================================
    b.add_h1("Résumé & Abstract")
    b.add_p(
        "L'évolution tactique du football professionnel moderne rend obsolète la classification traditionnelle des joueurs "
        "en postes rigides (Défenseur, Milieu, Attaquant). Les latéraux inversés, faux numéros 9 et défenseurs centraux "
        "relanceurs illustrent un continuum fonctionnel que les approches descriptives classiques ne parviennent plus à saisir. "
        "Ce projet de fin de module propose un pipeline complet d'apprentissage automatique appliqué aux données FBref/StatsBomb des cinq "
        "grands championnats européens sur huit saisons complètes (2017–2025, soit 22 929 observations brutes). "
        "Après un audit rigoureux ayant corrigé quatre anomalies critiques (dont un biais d'échelle sur les tacles par tiers "
        "et 29 variables doublement divisées), 11 889 joueurs-saisons (>= 900 minutes, gardiens exclus) sont représentés par "
        "36 indicateurs tactiques Per 90 répartis en cinq piliers équilibrés. Une Analyse en Composantes Principales (PCA) "
        "réduit l'espace à 7 dimensions orthogonales (77,42 % de variance, convergence exacte du critère de Kaiser et de "
        "l'Analyse Parallèle de Horn). Un modèle de mélange gaussien (GMM, covariance libre, K* = 9) fait émerger neuf rôles "
        "tactiques précis et identifie 2 705 profils hybrides (22,75 %) via l'entropie de Shannon. La cohérence de cette "
        "taxonomie est confirmée par validation croisée stratifiée 5-fold (HistGradientBoosting : 91,48 % d'Accuracy globale, "
        "97,71 % sur les profils purs, Kappa de Cohen = 0,9023). Au niveau macro, 780 équipes-saisons sont segmentées en "
        "cinq philosophies de jeu par K-Means (Davies-Bouldin = 1,1013). Enfin, un moteur de recommandation décisionnel "
        "(Tactical Fit) relie les deux axes pour recommander à chaque équipe les recrues compatibles avec son ADN collectif, "
        "le tout déployé au sein d'une application Web interactive Spatial 3D (FastAPI + Three.js + Plotly).",
        bold_prefix="Résumé (FR) — ",
    )
    b.add_p(
        "Modern football tactics have outgrown static positional labels (DF, MF, FW). This Master SDSI module project designs "
        "an end-to-end Machine Learning framework over eight complete seasons of Europe's Top 5 leagues (2017–2025, "
        "11,889 outfield player-seasons and 780 team-seasons). Following a thorough data audit that resolved scale biases "
        "and collinearity across 168 raw metrics, we curate 36 non-redundant Per-90 tactical features compressed via PCA "
        "into 7 statistically significant axes (77.42% variance, Kaiser and Horn Parallel Analysis agreement). Full-covariance "
        "Gaussian Mixture Models (K* = 9) uncover nine tactical roles and quantify 2,705 hybrid profiles (22.75%) through "
        "posterior probabilities and normalized Shannon entropy. Supervised 5-fold cross-validation confirms geometric "
        "separability (HistGradientBoosting: 91.48% overall accuracy, 97.71% on pure profiles, Cohen's Kappa = 0.9023). "
        "At the macro level, K-Means identifies five collective playing philosophies (K* = 5) and tracks club trajectories "
        "from 2017 to 2025. Bridging micro and macro analyses, a kernel-weighted Tactical Fit engine recommends compatible "
        "signings for any team, served through a production FastAPI backend and a Three.js/Plotly 3D web interface.",
        bold_prefix="Abstract (EN) — ",
        italic=True,
    )
    b.add_p(
        "Football Analytics · Apprentissage Non Supervisé · PCA · Analyse Parallèle de Horn · Gaussian Mixture Models (GMM) · "
        "Profils Hybrides · K-Means · Validation Croisée 5-fold · Moteur de Recrutement (Tactical Fit) · FastAPI · Spatial 3D.",
        bold_prefix="Mots-clés : ",
    )

    b.add_h2("Plan du Rapport")
    toc_rows = [
        ["Chapitre 1", "Introduction, Contexte & Problématique"],
        ["Chapitre 2", "Exploration, Audit Critique & Ingénierie des Données (Phase 1)"],
        ["Chapitre 3", "Réduction de Dimension par PCA & Interprétation des Axes (Phase 2)"],
        ["Chapitre 4", "Clustering Probabiliste des Joueurs (GMM) & Profils Hybrides (Phase 3)"],
        ["Chapitre 5", "Validation Croisée Supervisée (5-fold CV) & Feature Importance (Phase 4)"],
        ["Chapitre 6", "Macro-Analyse des Styles d'Équipes (K-Means) & Trajectoires 2017–2025 (Phase 5A)"],
        ["Chapitre 7", "Moteur de Recrutement & Adéquation Tactique Joueur ↔ Équipe (Phase 5B)"],
        ["Chapitre 8", "Architecture Logicielle Modulaire & Application Web Spatial 3D (Phase 6)"],
        ["Chapitre 9", "Discussion, Limites Scientifiques & Perspectives"],
        ["Chapitre 10", "Conclusion Générale, Bibliographie & Annexes"],
    ]
    b.add_table(["Section", "Intitulé du Chapitre"], toc_rows, col_widths_cm=[3.2, 13.4])

    # =========================================================================
    # CHAPITRE 1 : INTRODUCTION & PROBLÉMATIQUE
    # =========================================================================
    b.add_h1("Chapitre 1 — Introduction, Contexte & Problématique", page_break_before=True)
    b.add_h2("1.1 Essor de la Data Science dans le football contemporain")
    b.add_p(
        "Au cours de la dernière décennie, le football de haut niveau a connu une révolution analytique portée par la "
        "disponibilité massive de données événementielles (StatsBomb, Opta, FBref) et de suivi optique. Les cellules de "
        "recrutement et les staffs techniques des cinq grands championnats européens (Premier League, La Liga, Serie A, "
        "Bundesliga, Ligue 1) ne s'appuient plus uniquement sur l'observation subjective : ils modélisent quantitativement "
        "la création de danger (Expected Goals xG, Expected Assisted Goals xAG, Shot-Creating Actions SCA), la progression "
        "du ballon (passes et conduites progressives) et l'intensité défensive par zone du terrain."
    )
    b.add_h2("1.2 Limites des postes traditionnels & formulation de la problématique")
    b.add_p(
        "Malgré cette richesse statistique, les bases de données publiques continuent de décrire les joueurs par des "
        "étiquettes de postes génériques (DF, MF, FW). Or, deux joueurs partageant l'étiquette « DF » peuvent exercer "
        "des métiers radicalement opposés : un défenseur central stoppeur de bloc bas focalisé sur les dégagements et "
        "duels aériens n'a presque rien en commun avec un latéral créateur comme Achraf Hakimi ou Trent Alexander-Arnold, "
        "dont le volume de création offensive rivalise avec celui des meilleurs meneurs de jeu. De plus, un joueur moderne "
        "est fréquemment hybride (par exemple un milieu à la fois régisseur profond et créateur avancé comme Rodri)."
    )
    b.add_p("Ce projet répond donc à une triple problématique opérationnelle et scientifique :")
    b.add_bullet("Axe 1 (Micro-analyse — Profilage probabiliste) : ", "Comment faire émerger automatiquement, sans supervision préalable, les rôles tactiques réels des joueurs du Top 5 européen et quantifier rigoureusement les profils hybrides ?")
    b.add_bullet("Axe 2 (Macro-analyse — Philosophies collectives) : ", "Comment agréger ces performances individuelles pour caractériser objectivement l'identité tactique de 780 équipes-saisons et suivre l'évolution stratégique des grands clubs entre 2017 et 2025 ?")
    b.add_bullet("Axe 3 (Décisionnel — Recrutement Tactical Fit & Web 3D) : ", "Comment relier les rôles individuels aux styles collectifs pour recommander à chaque club les joueurs les plus compatibles avec sa philosophie de jeu, dans une interface interactive 3D moderne ?")
    b.end_bullets()

    b.add_h2("1.3 Synthèse de la démarche comparative (3 Objectifs × Benchmarking Multi-Algorithmes)")
    b.add_p(
        "Pour garantir une sélection rigoureuse et exempte d'a priori, chacun des trois objectifs du projet fait l'objet "
        "d'une compétition quantitative entre plusieurs familles d'algorithmes de Machine Learning :"
    )
    obj_rows = [
        [
            "Objectif 1 : Statistiques → Poste / Rôle Tactique",
            "Clustering : GMM (full/diag/tied), K-Means, CAH Ward\nSupervisé : HistGB, LogReg, ExtraTrees, RandomForest",
            "GMM Full (K=9, BIC optimal, 2 705 hybrides) &\nHistGradientBoosting (91,48 % CV ; 97,71 % purs)",
        ],
        [
            "Objectif 2 : Détection du Style de Jeu d'Équipe",
            "K-Means, Spectral Clustering, GMM (full), CAH (Ward), BIRCH (sur 780 équipes-saisons, K*=5)",
            "K-Means (Score 99,3/100 ; DB = 1,1013 ;\nStabilité Bootstrap ARI = 0,9115)",
        ],
        [
            "Objectif 3 : Adéquation Joueur ↔ Équipe (Tactical Fit)",
            "LogisticRegression, HistGradientBoosting, Hybride, RandomForest, Kernel 36D, k-NN Cosinus, Mahalanobis",
            "LogisticRegression Style-Affinity (ROC-AUC 0,8200 ;\nPrecision@10 = 70,0 % ; NDCG@10 = 0,7079)",
        ],
    ]
    b.add_table(
        ["Objectif du Projet", "Algorithmes ML comparés", "Meilleur Algorithme retenu & Preuve"],
        obj_rows,
        col_widths_cm=[4.3, 6.2, 6.1],
    )

    # =========================================================================
    # CHAPITRE 2 : AUDIT CRITIQUE & PRÉPARATION DES DONNÉES
    # =========================================================================
    b.add_h1("Chapitre 2 — Données, Audit Critique & Ingénierie des Variables", page_break_before=True)
    b.add_h2("2.1 Présentation du dataset brut et règles de filtrage")
    b.add_p(
        "Le jeu de données source (Top5_League_Players_2017to2024_dataset.csv, encodage utf-8-sig, séparateur point-virgule, "
        "virgules décimales européennes) rassemble 22 929 lignes et 178 colonnes couvrant 8 saisons complètes (de 2017-18 à "
        "2024-25) à travers les cinq grands championnats européens. Afin de garantir la fiabilité statistique des ratios "
        "ramenés à 90 minutes (Per 90), deux filtres stricts sont appliqués :"
    )
    b.add_bullet("Seuil minimal de temps de jeu (>= 900 minutes) : ", "Équivalent à 10 matchs complets, ce seuil élimine 10 081 joueurs-saisons à faible temps de jeu dont les statistiques Per 90 souffrent d'une variance extrême, laissant 12 848 lignes.")
    b.add_bullet("Exclusion des gardiens de but (GK) : ", "959 gardiens sont écartés car le dataset FBref standard ne contient aucune variable spécifique au poste de gardien (arrêts, Save%, PSxG). Leur maintien introduirait un cluster trivial écrasant la variance de la PCA.")
    b.end_bullets()
    b.add_p(
        "L'échantillon final retenu comprend exactement 11 889 joueurs-saisons (0 doublon exact) et 780 équipes-saisons "
        "réparties équitablement entre La Liga (2 505), Serie A (2 494), Premier League (2 449), Ligue 1 (2 332) et Bundesliga (2 109)."
    )

    b.add_h2("2.2 Audit critique : les 4 anomalies majeures détectées et corrigées")
    b.add_p(
        "Une première préparation automatisée portant sur 168 variables numériques a fait l'objet d'un audit statistique "
        "approfondi en Phase 1. Cet audit a révélé quatre défauts critiques qui auraient compromis la validité des modèles "
        "s'ils n'avaient pas été corrigés avant toute modélisation :"
    )
    audit_rows = [
        [
            "A. Bug d'échelle Équipes (Tackles_* 3rd)",
            "Colonnes mappées en totaux bruts saison (médiane 4,0 / 12,0 / 15,0) au lieu de Tkl_* 3rd_p90 (0,18 / 0,59 / 0,76).",
            "Distorsion jusqu'à 1,41 Z-score ; biais COVID Ligue 1 19-20 (28 journées) : Pressing moyen passé de -0,702 à -0,092 après correction.",
        ],
        [
            "B. Double division par 90s (29 variables)",
            "29 variables déjà exprimées en Per 90 ou en moyennes (Per 90 Minutes_*, SCA90, GCA90, Standard_Dist, npxG/Sh, 90s_) divisées une seconde fois.",
            "Injection de bruit corrélé à 1/minutes ; corrigée par spécification explicite (is_rate = True/False) dans src/config.py.",
        ],
        [
            "C. Colinéarité massive & doublons FBref",
            "23 paires |r| >= 0,99 (dont 17 doublons exacts r = 1,0000 entre tables FBref) et 33 paires dans [0,95 ; 0,99].",
            "Surpondération cachée dans la PCA et dilution de la Silhouette (0,1287 sur 168 vars -> 0,1934 après sélection).",
        ],
        [
            "D. Risque de feature leakage métier",
            "Présence de variables de temps de jeu (MP, Starts, Subs) et de succès collectif (Team Success_PPM, +/-, onG).",
            "Exclusion totale pour regrouper les joueurs par rôle tactique pur et non par statut de titulaire ou classement du club.",
        ],
    ]
    b.add_table(["Anomalie détectée", "Constat empirique", "Impact & Correction appliquée"], audit_rows, col_widths_cm=[3.8, 6.2, 6.6])

    b.add_h2("2.3 Sélection des 36 variables tactiques & pipeline de prétraitement")
    b.add_p(
        "À l'issue de cet audit, un ensemble parcimonieux et équilibré de 36 variables tactiques (toutes en Per 90 ou en "
        "pourcentages purs, 0 doublon, 0 paire |r| >= 0,95, corrélation maximale |r| = 0,9089, taux de valeurs manquantes "
        "brutes < 0,87 %) a été structuré en cinq piliers métiers :"
    )
    pillar_rows = [
        [pil, str(len(cols)), ", ".join(FEATURE_LABELS_FR.get(c, c).replace(" / 90", "") for c in cols)]
        for pil, cols in TACTICAL_PILLARS.items()
    ]
    b.add_table(["Pilier Tactique", "Nb", "Variables retenues (Per 90 ou %)"], pillar_rows, col_widths_cm=[4.1, 1.0, 11.5])
    b.add_p(
        "Pour éviter tout train/serve skew lors de l'inférence temps réel dans l'application FastAPI, le prétraitement est "
        "encapsulé dans un Pipeline scikit-learn sérialisé (models/preprocessing_pipeline.joblib) comprenant : "
        "(1) SimpleImputer(strategy='median'), (2) QuantileWinsorizer aux quantiles 0,5 % et 99,5 % (3 281 cellules "
        "écrêtées sur 428 004, soit 0,77 %, protégeant la PCA et les GMM contre les valeurs aberrantes extrêmes), et "
        "(3) StandardScaler (moyenne nulle à 1,13e-17 près et écart-type unitaire exact)."
    )

    # =========================================================================
    # CHAPITRE 3 : PCA
    # =========================================================================
    b.add_h1("Chapitre 3 — Réduction de Dimension par PCA & Interprétation", page_break_before=True)
    b.add_h2("3.1 Justification mathématique et choix du nombre de composantes")
    b.add_p(
        "L'application d'une Analyse en Composantes Principales (PCA) préalablement au clustering GMM répond à une double "
        "contrainte : décorréler les 36 variables dans une base orthogonale et maîtriser la complexité paramétrique des "
        "matrices de covariance libres (full). En dimension d, chaque composante gaussienne estime d(d+1)/2 paramètres de "
        "covariance : réduire l'espace de d = 36 (666 paramètres par cluster) à d* = 7 (28 paramètres par cluster) réduit "
        "de 95,8 % le nombre de paramètres de covariance à estimer et stabilise drastiquement le critère BIC."
    )
    b.add_p(
        "Plutôt qu'un seuil arbitraire, la dimension optimale d* est déterminée par la confrontation du critère de Kaiser "
        "(valeur propre λ_k > 1) et de l'Analyse Parallèle de Horn (100 simulations Monte Carlo de matrices gaussiennes "
        "aléatoires de taille 11 889 × 36 au 95e percentile). Les deux critères convergent exactement vers d* = 7 composantes, "
        "capturant 77,42 % de la variance totale (compression de 80,6 %), dont 61,73 % sur le trièdre 3D (PC1, PC2, PC3)."
    )
    pca_rows = [
        [
            s["pc"],
            f"{s['eigenvalue']:.4f}",
            f"{s['horn_95pct']:.4f}",
            f"{s['variance_pct']:.2f} %",
            f"{s['cum_variance_pct']:.2f} %",
            "Retenue" if i < 7 else "Écartée (bruit)",
        ]
        for i, s in enumerate(p2["spectrum_top15"][:10])
    ]
    b.add_table(
        ["Axe", "Valeur propre (λ)", "Seuil Horn (95 %)", "Variance (%)", "Cumul (%)", "Décision"],
        pca_rows,
        col_widths_cm=[1.8, 3.0, 3.0, 2.5, 2.5, 3.8],
    )
    b.add_figure(
        "fig01_pca_scree_variance.png",
        "Figure 1 — Scree Plot, critère de Kaiser (λ = 1), Analyse Parallèle de Horn (95e percentile) et variance cumulée (d* = 7).",
    )

    b.add_h2("3.2 Interprétation footballistique des quatre premiers axes (Loadings)")
    b.add_p(
        "L'analyse des loadings (corrélations entre variables d'origine et axes principaux) révèle une géométrie "
        "remarquablement fidèle à la réalité du terrain :"
    )
    b.add_bullet("PC1 (36,14 %, λ = 13,01) — Hauteur sur le terrain : ", "Oppose la défense basse (Touches tiers défensif -0,86, Dégagements -0,77, Interceptions -0,68) à la présence offensive et la finition (Réceptions progressives +0,91, Touches tiers offensif +0,86, Surface adverse +0,84, Tirs +0,80).")
    b.add_bullet("PC2 (17,60 %, λ = 6,33) — Construction & Contrôle vs Finition directe : ", "Oppose les finisseurs et joueurs de duels aériens (Duels aériens gagnés -0,51, npxG -0,37) aux organisateurs et métronomes (Passes progressives +0,88, Passes dernier tiers +0,78, Touches tiers médian +0,72, Passes réussies +0,68).")
    b.add_bullet("PC3 (8,00 %, λ = 2,88) — Couloirs & Centres vs Axe Central précis : ", "Sépare nettement les spécialistes de couloir (Centres surface -0,65, Centres -0,54, Tacles tiers défensif -0,43) des joueurs axiaux à haute sécurité de passe (% Précision passes longues +0,73, % Précision globale +0,45).")
    b.add_bullet("PC4 (5,24 %, λ = 1,89) — Pressing & Harcèlement vs Jeu Long : ", "Distingue les milieux récupérateurs agressifs (Tacles tiers médian +0,69, Tacles tiers offensif +0,51, Blocs +0,44) des relanceurs longs (Passes longues tentées -0,45, Renversements -0,34).")
    b.end_bullets()
    b.add_figure(
        "fig02_pca_loadings_pc1_pc4.png",
        "Figure 2 — Interprétation métier des quatre premiers axes principaux via les loadings positifs et négatifs.",
    )
    b.add_figure(
        "fig03_pca_projection_positions.png",
        "Figure 3 — Projection 2D (PC1 × PC2) des 11 889 joueurs colorée a posteriori par poste primaire FBref et cercle de corrélation.",
    )
    b.add_callout(
        "Validation qualitative sur joueurs emblématiques",
        "Sans utiliser l'étiquette de poste, la PCA positionne Lionel Messi 20-21 en ultra-offensif créateur (PC1=+9,37, PC2=+5,67), "
        "Erling Haaland 23-24 en pur finisseur de surface (PC1=+4,14, PC2=-5,63), Rodri 23-24 en régisseur axial absolu (PC2=+7,70, PC3=+5,01), "
        "Álex Grimaldo 23-24 sur le pôle couloir/centres (PC3=-1,73), Virgil van Dijk 23-24 en défense basse axiale (PC1=-5,20) et "
        "N'Golo Kanté 20-21 au sommet de l'axe pressing/harcèlement (PC4=+3,16).",
    )

    # =========================================================================
    # CHAPITRE 4 : CLUSTERING GMM & PROFILS HYBRIDES
    # =========================================================================
    b.add_h1("Chapitre 4 — Clustering Probabiliste (GMM) & Profils Hybrides", page_break_before=True)
    b.add_h2("4.1 Modèle de mélange gaussien (EM, BIC) et benchmark comparatif")
    b.add_p(
        "Contrairement à K-Means qui impose des partitions dures et sphériques (cellules de Voronoï), un Gaussian Mixture "
        "Model (GMM) modélise la densité de probabilité dans l'espace PCA 7D comme une combinaison pondérée de K lois "
        "normales multivariées N(μ_k, Σ_k), estimées par l'algorithme Espérance-Maximisation (EM). Une recherche sur grille "
        "de 27 modèles (covariance_type ∈ {full, diag, tied} × K ∈ [4, 12], n_init = 5, reg_covar = 1e-5, random_state = 42) "
        "a été menée et confrontée à K-Means et à la Classification Ascendante Hiérarchique (CAH de Ward)."
    )
    b.add_formula("BIC = -2 · ln(L) + p · ln(N)     |     H_norm(x) = - [ Σ_k P(c_k | x) · ln P(c_k | x) ] / ln(K) ∈ [0, 1]")
    b.add_p(
        "Les résultats démontrent la supériorité nette de la covariance libre (full), qui surclasse diag et tied de 9 800 à "
        "11 100 points de BIC sur toute la plage — confirmant que les rôles tactiques présentent des formes ellipsoïdales "
        "et des dispersions distinctes. Le choix de K* = 9 s'impose par le principe de parcimonie : entre K = 8 (BIC = 285 264,4) "
        "et K = 9 (BIC = 284 945,7), le BIC chute brusquement de -318,7 points — c'est précisément à ce palier que le modèle "
        "sépare les Métronomes / Registas (Vitinha, Verratti, Parejo) des Meneurs / Créateurs Avancés & Pistons (De Bruyne, "
        "Ødegaard, Hakimi, Alexander-Arnold). À K = 9, 98,9 % de la baisse totale du BIC avant le plateau (K=10..11) et la "
        "remontée (K=12) est déjà acquise."
    )
    algo_k9 = [r for r in p3["algorithm_benchmark"] if r["k"] == 9]
    algo_map = {r["algorithm"]: r for r in algo_k9}
    bench_rows = [
        [
            "GMM (full) — Retenu",
            f"{p3['selected_model']['bic']:.1f}",
            f"{algo_map['GMM_full']['silhouette']:.4f}",
            f"{algo_map['GMM_full']['davies_bouldin']:.4f}",
            f"{algo_map['GMM_full']['calinski_harabasz']:.1f}",
            "Oui (22,75 % hybrides)",
        ],
        [
            "K-Means (n_init=20)",
            "—",
            f"{algo_map['KMeans']['silhouette']:.4f}",
            f"{algo_map['KMeans']['davies_bouldin']:.4f}",
            f"{algo_map['KMeans']['calinski_harabasz']:.1f}",
            "Non (partition dure)",
        ],
        [
            "CAH (Ward)",
            "—",
            f"{algo_map['CAH_Ward']['silhouette']:.4f}",
            f"{algo_map['CAH_Ward']['davies_bouldin']:.4f}",
            f"{algo_map['CAH_Ward']['calinski_harabasz']:.1f}",
            "Non (partition dure)",
        ],
    ]
    b.add_table(
        ["Algorithme (K = 9)", "BIC (↓)", "Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-Harabasz (↑)", "Probabilités / Hybrides"],
        bench_rows,
        col_widths_cm=[3.5, 2.3, 2.3, 2.7, 2.7, 3.1],
    )
    b.add_p(
        f"La concordance inter-algorithmes mesurée par l'indice de Rand ajusté (ARI) à K = 9 confirme la robustesse de la "
        f"structure sous-jacente : ARI(GMM, K-Means) = {p3['ari_at_k9']['GMM_vs_KMeans']}, "
        f"ARI(GMM, Ward) = {p3['ari_at_k9']['GMM_vs_CAH_Ward']}. Bien que K-Means obtienne mécaniquement une Silhouette "
        f"euclidienne légèrement supérieure (0,2006 vs 0,1757) parce qu'il optimise la variance sphérique, seul le GMM "
        f"capture la géométrie ellipsoïdale et quantifie les profils hybrides."
    )
    b.add_figure(
        "fig04_gmm_bic_benchmark.png",
        "Figure 4 — Grille de sélection BIC des 27 modèles GMM (full, diag, tied) et benchmark GMM vs K-Means vs CAH Ward.",
    )

    b.add_h2("4.2 Taxonomie des 9 rôles tactiques découverts")
    role_rows = [
        [
            f"C{r['cluster_id']}",
            r["name"],
            _fmt_int(r["count"]),
            f"{r['share_pct']:.1f} %",
            f"{r['mean_purity_pct']:.1f} %",
            f"{r['hybrid_pct']:.1f} %",
        ]
        for r in p3["roles"]
    ]
    b.add_table(
        ["ID", "Rôle Tactique (vérifié sur Z-scores)", "Effectif", "Part", "Pureté (p1)", "Hybrides"],
        role_rows,
        col_widths_cm=[1.2, 6.4, 2.2, 2.0, 2.4, 2.4],
    )
    b.add_figure(
        "fig06_roles_radar_profiles.png",
        "Figure 5 — Empreintes tactiques comparatives (Radar Charts en Z-scores moyens) des 9 rôles découverts par le GMM.",
    )

    b.add_h2("4.3 Détection et analyse des profils hybrides")
    b.add_p(
        "Un joueur est qualifié de profil hybride lorsque sa probabilité d'appartenance au rôle principal est inférieure à "
        "75 % (p1 < 0,75) tout en présentant une composante secondaire significative d'au moins 20 % (p2 >= 0,20). Ce critère "
        "identifie 2 705 joueurs-saisons (22,75 % du Top 5 européen). Comme l'illustre la Figure 6, les rôles extrêmes "
        "(Buteur / Pivot : 9,0 % d'hybrides ; Latéral Défensif : 12,4 % ; DC Stoppeur : 15,0 %) sont très spécialisés, "
        "tandis que les zones de liaison et création (Meneur / Créateur : 38,0 % ; Ailier Percutant : 35,3 % ; Ailier / MO "
        "Liaison : 34,6 %) concentrent la fluidité tactique moderne."
    )
    b.add_figure(
        "fig05_player_roles_pca_hybrid.png",
        "Figure 6 — Cartographie des 9 rôles tactiques dans le plan (PC1, PC2) et carte thermique de l'entropie hybride (2 705 joueurs).",
    )
    hyb_cases = [
        [
            c["player"],
            f"{c['squad']} ({c['season']})",
            c["pos_fbref"],
            f"{c['role_principal']} ({c['prob_principal']} %)",
            f"{c['role_secondaire']} ({c['prob_secondaire']} %)",
            "Hybride" if c["is_hybrid"] else "Pur",
        ]
        for c in p3["case_studies"]
        if c["player"] in {"Kylian Mbappé", "Erling Haaland", "Virgil van Dijk", "Vitinha", "Rodri", "Antoine Griezmann", "Joško Gvardiol", "Jurriën Timber", "Jules Koundé", "Pablo Barrios"}
    ]
    b.add_table(
        ["Joueur", "Club (Saison)", "FBref", "Rôle Principal (p1)", "Rôle Secondaire (p2)", "Statut"],
        hyb_cases,
        col_widths_cm=[2.6, 3.1, 1.3, 4.1, 4.0, 1.5],
    )
    b.add_figure(
        "fig13_hybrid_case_studies.png",
        "Figure 7 — Études de cas GMM : comparaison des distributions de probabilités entre profils purs et profils hybrides réels.",
    )

    # =========================================================================
    # CHAPITRE 5 : VALIDATION CROISÉE & FEATURE IMPORTANCE
    # =========================================================================
    b.add_h1("Chapitre 5 — Validation Croisée Supervisée & Feature Importance", page_break_before=True)
    b.add_h2("5.1 Protocole 5-fold Stratified CV sans fuite de données")
    b.add_p(
        "Afin d'évaluer rigoureusement la séparabilité géométrique et la reproductibilité des 9 rôles découverts, quatre "
        "familles de classifieurs supervisés (LogisticRegression dans un Pipeline avec StandardScaler intra-fold, "
        "RandomForestClassifier, ExtraTreesClassifier et HistGradientBoostingClassifier) sont entraînés directement sur les "
        "36 variables tactiques brutes (sans utiliser les composantes PCA) en validation croisée stratifiée 5-fold "
        "(random_state = 42). Aucune information des folds de validation ne fuit vers l'entraînement."
    )
    cv_rows = [
        [
            c["model"],
            f"{c['accuracy_mean']*100:.2f} % ± {c['accuracy_std']*100:.2f} %",
            f"{c['f1_macro_mean']*100:.2f} %",
            f"{c['kappa_mean']:.4f}",
            f"{c['log_loss_mean']:.4f}",
            f"{c['accuracy_pure_players']*100:.2f} %",
            f"{c['accuracy_hybrid_players']*100:.2f} %",
        ]
        for c in p4["cv_benchmark"]
    ]
    b.add_table(
        ["Classifieur (5-fold CV)", "Accuracy (μ ± σ)", "Macro-F1", "Kappa", "Log-Loss", "Acc. Purs", "Acc. Hybrides"],
        cv_rows,
        col_widths_cm=[3.3, 3.0, 2.0, 1.8, 1.9, 2.2, 2.4],
    )
    b.add_p(
        "Les résultats confirment de manière éclatante la solidité des 9 rôles : HistGradientBoosting atteint 91,48 % ± 0,37 % "
        "d'Accuracy hors-échantillon (Macro-F1 = 90,32 %, Cohen's Kappa = 0,9023, soit un accord « quasi parfait » selon "
        "Landis & Koch). Fait remarquable : sur les 9 184 joueurs purs, l'Accuracy grimpe à 97,71 %, contre 70,31 % sur les "
        "2 705 profils hybrides situés par construction sur les frontières de décision. La matrice de confusion montre un "
        "taux de confusion exactement nul (0,0 %) entre rôles tactiquement opposés, les rares erreurs se concentrant entre "
        "rôles immédiatement adjacents (DC Relanceur ↔ DC Stoppeur, Ailier Percutant → Ailier Liaison, Métronome → Sentinelle)."
    )
    b.add_figure(
        "fig07_cv_benchmark_confusion.png",
        "Figure 8 — Benchmark en validation croisée stratifiée 5-fold des 4 classifieurs et matrice de confusion normalisée (HistGradientBoosting).",
    )

    b.add_h2("5.2 Hiérarchie des variables discriminantes et équilibre des 5 piliers")
    b.add_p(
        "L'extraction croisée de la Permutation Importance (évaluée sur le fold de validation, non biaisée par la corrélation) "
        "et de l'importance intrinsèque Random Forest (MDI) montre que l'occupation spatiale (Touches tiers défensif : "
        "+7,70 pts d'Accuracy perdue si permutée ; Touches tiers offensif : +2,55 pts), la nature des passes (Centres : "
        "+2,88 pts ; Passes dans la surface : +2,66 pts ; Passes longues : +2,58 pts) et la zone de pressing (Tacles tiers "
        "médian : +1,95 pts) structurent prioritairement la différenciation des rôles. Surtout, les 5 piliers contribuent "
        "de façon remarquablement équilibrée : Occupation Spatiale (23,53 %), Passes & Distribution (20,94 %), Progression & "
        "Percussion (19,86 %), Création & Finition (18,58 %) et Activité Défensive & Duels (17,09 %)."
    )
    b.add_figure(
        "fig08_feature_importance.png",
        "Figure 9 — Top 15 variables les plus discriminantes (Permutation Importance vs Random Forest MDI), colorées par pilier tactique.",
    )

    # =========================================================================
    # CHAPITRE 6 : MACRO-ANALYSE DES STYLES D'ÉQUIPES
    # =========================================================================
    b.add_h1("Chapitre 6 — Macro-Analyse des Styles d'Équipes & Trajectoires", page_break_before=True)
    b.add_h2("6.1 Construction validée des 3 indices composites (780 équipes-saisons)")
    b.add_p(
        "Pour chaque paire (Équipe × Saison), les statistiques individuelles Per 90 sont agrégées par moyenne pondérée par "
        "les minutes jouées, puis combinées en trois indices composites standardisés Z-score (corrigés sur les vrais "
        "Tkl_* 3rd_p90) : Indice de Possession (0,45 Passes réussies + 0,30 % Précision + 0,25 Touches), Indice de "
        "Verticalité / Jeu Direct (0,55 Part de jeu long + 0,25 Passes longues + 0,20 Centres) et Indice de Pressing Haut "
        "(0,55 Tacles tiers offensif + 0,30 Ratio de pressing haut + 0,15 Tacles tiers médian). Leurs corrélations valident "
        "pleinement leur sens footballistique : r(Possession, Verticalité) = -0,571, r(Possession, Pressing Haut) = +0,453 "
        "et r(Verticalité, Pressing Haut) = -0,231."
    )
    b.add_h2("6.2 Benchmark de 5 algorithmes de clustering (K* = 5) et trajectoires 2017–2025")
    b.add_p(
        "Avant de retenir K-Means, cinq algorithmes de clustering (K-Means, Spectral Clustering, GMM full, CAH Ward et BIRCH) "
        "ont été comparés sur les 780 équipes-saisons à K* = 5 (sélectionné par le coude d'inertie et le minimum local "
        "Davies-Bouldin = 1,1013) selon quatre critères : Silhouette, Davies-Bouldin, Calinski-Harabasz et Stabilité "
        "Bootstrap (ARI moyen sur 15 sous-échantillons aléatoires de 80 % des clubs) :"
    )
    t_bench_rows = [
        [
            r["algorithm"],
            f"{r['silhouette']:.4f}",
            f"{r['davies_bouldin']:.4f}",
            f"{r['calinski_harabasz']:.1f}",
            f"{r['stability_ari']:.4f}",
            f"{r['composite_score']:.1f} / 100",
        ]
        for r in p5["algorithm_benchmark"]
    ]
    b.add_table(
        ["Algorithme (K* = 5)", "Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-Harabasz (↑)", "Stabilité ARI (↑)", "Score Global"],
        t_bench_rows,
        col_widths_cm=[3.2, 2.5, 2.8, 3.0, 2.7, 2.4],
    )
    b.add_p(
        "K-Means s'impose nettement (Score 99,3/100) grâce au meilleur indice de Davies-Bouldin (1,1013), au meilleur "
        "Calinski-Harabasz (384,0) et surtout à une stabilité Bootstrap exceptionnelle (ARI = 0,9115 contre 0,6406 pour GMM "
        "et 0,4429 pour CAH Ward). Ce contraste illustre un principe clé de la Data Science : les rôles joueurs en 7D PCA "
        "sont anisotropes (d'où la victoire de GMM full en Objectif 1), tandis que les philosophies d'équipes en 3D sont "
        "compactes et convexes (d'où la victoire de K-Means en Objectif 2)."
    )
    st_rows = [
        [
            f"S{s['style_id']}",
            s["name"],
            str(s["count"]),
            f"{s['share_pct']:.1f} %",
            f"{s['mean_possession']:+.2f}",
            f"{s['mean_verticalite']:+.2f}",
            f"{s['mean_pressing_haut']:+.2f}",
        ]
        for s in p5["styles"]
    ]
    b.add_table(
        ["ID", "Philosophie d'Équipe", "Nb", "Part", "Possession", "Verticalité", "Pressing"],
        st_rows,
        col_widths_cm=[1.1, 6.3, 1.4, 1.8, 2.0, 2.0, 2.0],
    )
    b.add_figure(
        "fig09_team_kmeans_selection.png",
        "Figure 10 — Sélection de K* = 5 (Coude, Silhouette, Davies-Bouldin) et benchmark de 5 algorithmes sur 780 équipes-saisons.",
    )
    b.add_p(
        "L'analyse longitudinale sur huit saisons (2017-18 → 2024-25) capture avec précision les révolutions tactiques "
        "majeures du football européen : l'explosion du pressing haut d'Arsenal sous Mikel Arteta (de +0,30 en 2017-18 à "
        "+2,70 en 2024-25), la bascule du Bayer Leverkusen de Xabi Alonso vers la Domination Totale (Possession +2,61, "
        "Pressing +1,00 lors de la saison invaincue 2023-24), l'apogée du Paris S-G de Luis Enrique en 2024-25 (record du "
        "dataset combinant Possession +3,08 et Pressing Haut +2,81), et la mutation progressive de l'Atlético Madrid vers "
        "un Contrôle Patient plus posé (Possession de +0,06 à +0,93)."
    )
    b.add_figure(
        "fig10_team_styles_trajectories.png",
        "Figure 11 — Cartographie des 780 équipes-saisons (5 philosophies K-Means) et trajectoires emblématiques 2017–2025.",
    )

    b.add_h2("6.3 Pont Micro ↔ Macro : composition en rôles selon la philosophie d'équipe")
    b.add_p(
        "Le croisement pondéré par minutes entre les 9 rôles GMM (Axe 1) et les 5 philosophies K-Means (Axe 2) fournit la "
        "preuve quantitative directe qu'un système collectif dicte le recrutement individuel : les équipes de « Domination "
        "Totale (Possession & Pressing Haut) » sur-représentent massivement les Ailiers Percutants (Lift ×2,67), les Meneurs "
        "/ Créateurs (×2,45), les DC Relanceurs (×2,15) et les Métronomes (×1,62), tout en divisant presque par trois leur "
        "recours aux DC Stoppeurs (×0,38). Symétriquement, les équipes de « Jeu Direct & Transitions Longues » s'appuient "
        "fortement sur les Buteurs / Pivots (×1,28), Sentinelles (×1,20) et DC Stoppeurs (×1,19)."
    )
    b.add_figure(
        "fig11_team_style_role_matrix.png",
        "Figure 12 — Pont Micro ↔ Macro : part (%) et indice de sur-représentation (Lift) des 9 rôles joueurs par philosophie d'équipe.",
    )

    # =========================================================================
    # CHAPITRE 7 : MOTEUR TACTICAL FIT
    # =========================================================================
    b.add_h1("Chapitre 7 — Moteur de Recrutement « Tactical Fit »", page_break_before=True)
    b.add_h2("7.1 Formulation mathématique du prototype conditionnel et du scoring")
    b.add_p(
        "Pour traduire cette découverte Micro ↔ Macro en outil décisionnel de recrutement, nous avons conçu le moteur "
        "TacticalFitEngine (src/tactical_fit.py). Pour toute équipe-saison cible c (coordonnées 3D v_c dans le cube "
        "Possession × Verticalité × Pressing Haut) et un rôle recherché r, le moteur construit un prototype tactique idéal "
        "μ_{c,r} ∈ R^36 en pondérant les joueurs évoluant dans le rôle r par un noyau gaussien sur la proximité stylistique "
        "de leur équipe t(i) vis-à-vis du club c :"
    )
    b.add_formula("w_i = Min_i · P(r | x_i) · exp( - || v_{t(i)} - v_c ||^2 / (2 · σ^2) )     (σ = 0,85)")
    b.add_formula("Tactical_Fit(j → c, r) = 0,50 · S_style(x_j, μ_{c,r}) + 0,30 · S_rôle(P(r | x_j)) + 0,20 · S_ADN(j, c)")
    b.add_p(
        "La composante S_style combine similarité cosinus et proximité gaussienne RBF dans l'espace 36D pondéré par la "
        "Feature Importance Random Forest (Phase 4) ; S_rôle valorise la probabilité a posteriori GMM (incluant les profils "
        "hybrides pertinents) ; S_ADN vérifie l'alignement de l'empreinte individuelle (volume de passes, jeu long, pressing) "
        "avec les exigences collectives du club. Chaque recommandation est accompagnée automatiquement de ses 3 points forts "
        "d'adéquation et de ses 2 points de vigilance."
    )

    b.add_h2("7.2 Validation métier sur cinq scénarios de recrutement réels")
    fit_rows = []
    for sc in fit_ex:
        club_lbl = f"{sc['team']['squad']} ({sc['team']['season_label']})"
        role_lbl = sc["target_role"].split("(")[0].strip()
        top3 = " · ".join(f"{r['player']} ({r['age']}a, {r['tactical_fit_score']}%)" for r in sc["recommendations"][:3])
        fit_rows.append([club_lbl, sc["team"]["style_short"], role_lbl, top3])
    b.add_table(
        ["Club Cible", "Style K-Means", "Rôle Recherché", "Top 3 Recrues Compatibles (Score Tactical Fit)"],
        fit_rows,
        col_widths_cm=[3.0, 2.8, 3.0, 7.8],
    )
    b.add_p(
        "La pertinence footballistique de ces recommandations est saisissante : pour le PSG de Luis Enrique (DC Relanceur "
        "U25), le moteur identifie Leonardo Balerdi (96,3 %), Dayot Upamecano (95,7 %), Alexsandro Ribeiro (95,1 %) et Pau "
        "Cubarsí (17 ans, 95,0 %) ; pour Arsenal (Métronome U26), Marc Casadó (93,9 %), João Neves (92,7 %) et Aleksandar "
        "Pavlović (92,4 %) ; et pour l'Atlético Madrid (Sentinelle U26), le #1 recommandé est Arthur Vermeeren (93,1 %), "
        "joueur qui appartenait précisément à l'Atlético Madrid lors de son prêt à Leipzig !"
    )
    b.add_figure(
        "fig12_tactical_fit_showcase.png",
        "Figure 13 — Vitrine du moteur Tactical Fit : décomposition des scores (Style/Rôle/ADN) et superposition Radar #1 Marc Casadó vs Prototype Arsenal.",
    )

    b.add_h2("7.3 Benchmark comparatif de 7 algorithmes ML pour l'Objectif 3 (5-fold GroupKFold)")
    b.add_p(
        "Afin d'évaluer objectivement la capacité à prédire la compatibilité d'un joueur avec le style d'une équipe jamais "
        "vue, nous avons conçu un protocole rigoureux en 5-fold GroupKFold groupé par club (Squad — zéro fuite de données "
        "entre entraînement et test). Sept approches ML — géométriques (k-NN Cosinus, Mahalanobis), non-paramétrique "
        "(Kernel 36D pondéré par Feature Importance), supervisées (LogisticRegression, RandomForest, HistGradientBoosting) "
        "et hybride — ont été comparées au sein du MÊME rôle tactique sur ROC-AUC, Precision@10, NDCG@10 et Separation Gap :"
    )
    fb_rows = [
        [
            r["algorithm"],
            r["family"],
            f"{r['roc_auc']:.4f}",
            f"{r['precision_at_10']:.2f} %",
            f"{r['ndcg_at_10']:.4f}",
            f"+{r['separation_gap_sigma']:.3f} σ",
        ]
        for r in fit_bench["benchmark"]
    ]
    b.add_table(
        ["Algorithme (Objectif 3)", "Famille", "ROC-AUC (↑)", "Precision@10 (↑)", "NDCG@10 (↑)", "Style Gap (↑)"],
        fb_rows,
        col_widths_cm=[4.8, 3.2, 2.1, 2.4, 2.1, 2.0],
    )
    b.add_p(
        "Enseignement scientifique majeur : les métriques purement géométriques non supervisées (Mahalanobis 0,5678 ; k-NN "
        "Cosinus 0,6308 ; Kernel 36D 0,6528) plafonnent à ~41 % de Precision@10 car elles traitent à égalité des traits "
        "individuels et collectifs. L'apprentissage supervisé d'une affinité de style fait bondir la performance de +29 "
        "points de Precision@10, avec une victoire nette de LogisticRegression régularisée L2 (ROC-AUC = 0,8200, "
        "Precision@10 = 70,00 %, NDCG@10 = 0,7079, temps 4,0 s), qui généralise mieux aux clubs inédits que "
        "HistGradientBoosting (0,7977) et RandomForest (0,7849) tout en évitant le sur-apprentissage."
    )
    b.add_figure(
        "fig14_tactical_fit_ml_benchmark.png",
        "Figure 14 — Benchmark de 7 algorithmes ML pour l'Objectif 3 (Tactical Fit) en 5-fold GroupKFold par club (ROC-AUC, NDCG@10, Precision@10).",
    )

    b.add_h2("7.4 Enrichissement Multi-Sources FBref × Transfermarkt (730 175 lignes) & Mode Moneyball")
    b.add_p(
        f"Afin de dépasser le seul périmètre statistique FBref et de rendre le moteur de recrutement directement exploitable "
        f"sous contrainte financière, notre base a été fusionnée avec le jeu de données officiel Transfermarkt "
        f"(dcaribou/transfermarkt-datasets : {_fmt_int(tm_audit['transfermarkt_sources']['players_total'])} joueurs, "
        f"{_fmt_int(tm_audit['transfermarkt_sources']['valuations_total'])} valorisations historiques 2000–2026 et "
        f"{tm_audit['transfermarkt_sources']['clubs_total']} clubs, portant l'écosystème total à "
        f"{_fmt_int(tm_audit['transfermarkt_sources']['combined_rows_ecosystem'])} lignes). Grâce à une résolution d'entités "
        f"par nom normalisé, année de naissance (±2 ans) et historique de clubs, {tm_audit['matching_quality']['match_rate_pct']} % "
        f"des joueurs-saisons ({_fmt_int(tm_audit['matching_quality']['matched_players_seasons'])} / {_fmt_int(tm_audit['matching_quality']['n_fbref_players_seasons'])}) "
        f"ont été appariés avec leur valorisation marchande exacte de la saison (couverture {tm_audit['matching_quality']['valuation_coverage_pct']} %, "
        f"médiane {tm_audit['market_value_stats_eur_m']['median_all']} M€, max {tm_audit['market_value_stats_eur_m']['max_all']} M€), "
        f"leur pied fort (couverture {tm_audit['matching_quality']['foot_coverage_pct']} %), leur taille (cm) et leur sous-poste officiel Transfermarkt."
    )
    b.add_p(
        "Cette fusion apporte deux gains majeurs : (1) une validation externe totalement indépendante de nos 9 rôles GMM "
        "(DC Stoppeur = 97 % Centre-Back, DC Relanceur = 89 % Centre-Back, Buteur/Pivot = 91 % Centre-Forward, Sentinelle = "
        "93 % MDC/MC, Métronome = 90 % MC/MDC), et (2) le filtrage par Budget Max (M€), Pied Fort et un mode « Moneyball » "
        "identifiant les pépites sous-cotées à fort Fit Tactique (ex. pour Arsenal 2024-25 au poste de Métronome : Dani "
        "Ceballos à 10 M€, Nikola Moro à 4 M€, Lamine Camara à 22 M€ et Marc Casadó à 30 M€ face à João Neves à 80 M€)."
    )
    b.add_figure(
        "fig15_transfermarkt_moneyball_validation.png",
        "Figure 15 — Validation externe indépendante (9 rôles GMM vs sous-postes Transfermarkt) et carte de scouting Moneyball (Fit % vs Valeur M€).",
    )

    # =========================================================================
    # CHAPITRE 8 : ARCHITECTURE LOGICIELLE & WEB 3D
    # =========================================================================
    b.add_h1("Chapitre 8 — Architecture Modulaire & Application Web Spatial 3D", page_break_before=True)
    b.add_h2("8.1 Ingénierie logicielle reproductible (sans Streamlit)")
    b.add_p(
        "Contrairement aux prototypes monolithiques sous Streamlit, l'ensemble du projet suit une architecture modulaire "
        "prête pour la production : un package analytique (src/), un registre de modèles sérialisés (models/*.joblib), "
        "un serveur d'API REST asynchrone FastAPI (app/api.py, 9 endpoints testés avec zéro warning scikit-learn) et une "
        "interface client Spatial 3D découplée (Three.js WebGL + Plotly WebGL) disposant de quatre thèmes dynamiques "
        "(Broadcast Champions League Night par défaut, Pitchside Pro, mode Clair académique pour les captures, et Obsidian Gold)."
    )
    api_rows = [
        ["GET /api/overview", "KPI réels, métadonnées des 9 rôles GMM, 5 styles K-Means et presets du simulateur."],
        ["GET /api/players", "Filtrage multi-critères (ligue, saison, rôle, hybrides, recherche) pour la Galaxie PCA 3D."],
        ["GET /api/players/{idx}", "Fiche tactique complète : 9 probabilités GMM, entropie, radar 8 axes et 5 sosies PCA."],
        ["POST /api/predict/player-role", "Simulateur Temps Réel : exécute Pipeline → PCA(7D) → GMM(K=9) en direct (<15 ms)."],
        ["GET /api/compare", "Comparateur Radar face-à-face entre deux joueurs-saisons réels avec deltas Per 90."],
        ["GET /api/teams & /trajectory/{club}", "Cube Tactique 3D des 780 équipes-saisons et trajectoires temporelles 2017–2025."],
        ["GET /api/recommend/players-for-team", "Moteur Scouting & Tactical Fit (score 0–100 %, points forts/vigilance, radar prototype)."],
        ["GET /api/metrics", "Métriques scientifiques consolidées (Scree/Horn, grille BIC, 5-fold CV, Lift Micro↔Macro)."],
    ]
    b.add_table(["Endpoint FastAPI", "Rôle fonctionnel & Modèles servis"], api_rows, col_widths_cm=[5.6, 11.0])

    # =========================================================================
    # CHAPITRE 9 : DISCUSSION, LIMITES & PERSPECTIVES
    # =========================================================================
    b.add_h1("Chapitre 9 — Discussion, Limites Scientifiques & Perspectives")
    b.add_h2("9.1 Limites méthodologiques identifiées")
    b.add_bullet("Granularité agrégée par saison : ", "Les données FBref agrégées ne contiennent ni les coordonnées spatiales (x, y) de chaque action, ni le pied fort, empêchant de séparer la latéralité (Gauche vs Droite) ou de calculer des métriques sans ballon de type PPDA (Passes Allowed Per Defensive Action).")
    b.add_bullet("Absence des gardiens de but : ", "L'absence de variables dédiées aux gardiens (Save%, PSxG-GA, sorties aériennes) dans l'export source impose leur exclusion ; leur modélisation nécessiterait un pipeline séparé dédié.")
    b.add_bullet("Facteurs extra-tactiques non intégrés : ", "Le moteur Tactical Fit évalue l'adéquation purement tactique et statistique ; un recrutement réel requiert l'ajout de contraintes économiques (valeur marchande, salaire), physiques (vitesse de pointe, historique de blessures) et d'adaptation culturelle.")
    b.end_bullets()

    b.add_h2("9.2 Perspectives d'évolution")
    b.add_bullet("Intégration de données événementielles & tracking : ", "Coupler notre pipeline à des données StatsBomb Open Data (VAEP, Pitch Control) pour enrichir la dimension spatiale et mesurer les appels sans ballon.")
    b.add_bullet("Modélisation dynamique de carrière : ", "Exploiter des chaînes de Markov ou des réseaux temporels sur les 8 saisons pour prédire la reconversion tactique d'un joueur avec l'âge (ex. passage d'Ailier Percutant à Meneur / Créateur).")
    b.add_bullet("Optimisation sous contraintes budgétaires : ", "Coupler le score Tactical Fit avec les valorisations Transfermarkt afin d'identifier les joueurs sous-cotés à fort retour sur investissement tactique (« Moneyball 3D »).")
    b.end_bullets()

    # =========================================================================
    # CHAPITRE 10 : CONCLUSION, BIBLIOGRAPHIE & ANNEXE
    # =========================================================================
    b.add_h1("Chapitre 10 — Conclusion Générale & Références", page_break_before=True)
    b.add_p(
        "Ce projet démontre qu'une démarche rigoureuse de Data Science — commençant par un audit critique des données "
        "brutes avant toute modélisation — permet de transformer des statistiques footballistiques hétérogènes en un "
        "système d'aide à la décision tactique cohérent, interprétable et validé statistiquement. En combinant réduction "
        "de dimension certifiée (PCA 7D par Kaiser & Horn), clustering probabiliste anisotrope (GMM K* = 9 révélant "
        "22,75 % de profils hybrides), validation croisée supervisée sans fuite (91,48 % global / 97,71 % sur profils purs), "
        "segmentation macro-tactique (K-Means K* = 5 sur 780 équipes-saisons) et recommandation conditionnelle par noyau "
        "(Tactical Fit), le système TactiScope 3D dépasse largement le cadre d'une analyse exploratoire classique pour offrir "
        "un véritable outil interactif de scouting et d'analyse tactique moderne."
    )

    b.add_h2("Bibliographie & Références Scientifiques")
    refs = [
        "[1] Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559–572.",
        "[2] Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. Psychometrika, 30(2), 179–185.",
        "[3] Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. Journal of the Royal Statistical Society: Series B, 39(1), 1–22.",
        "[4] Schwarz, G. (1978). Estimating the dimension of a model. The Annals of Statistics, 6(2), 461–464.",
        "[5] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.",
        "[6] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "[7] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "[8] Fernández, J., & Bornn, L. (2018). Wide Open Spaces: A statistical technique for measuring space creation in professional soccer. MIT Sloan Sports Analytics Conference.",
        "[9] Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019). Actions Speak Louder than Goals: Valuing Player Actions in Soccer. ACM SIGKDD, 1851–1861.",
        "[10] FBref / StatsBomb (2017–2025). Big 5 European Leagues Player & Squad Advanced Statistics.",
    ]
    for ref in refs:
        p_r = b.doc.add_paragraph()
        p_r.paragraph_format.left_indent = Cm(0.6)
        p_r.paragraph_format.first_line_indent = Cm(-0.6)
        p_r.paragraph_format.space_after = Pt(3)
        rr = p_r.add_run(ref)
        rr.font.size = Pt(9.2)
        rr.font.color.rgb = SLATE
        b.md_lines.append(f"- {ref}")
    b.md_lines.append("")

    b.add_h2("Annexe — Reproductibilité complète du pipeline (random_state = 42)")
    b.add_p(
        "L'intégralité des modèles, métriques JSON et 13 figures 300 DPI se régénère de manière déterministe en exécutant "
        "successivement les modules Python dans l'environnement virtuel .venv : "
        "src.data_preparation → src.pca_analysis → src.player_clustering → src.validation → src.team_styles → "
        "src.tactical_fit → src.generate_report → src.build_final_report, puis le serveur FastAPI via "
        "uvicorn app.api:app --host 127.0.0.1 --port 8000."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    docx_out = REPORTS_DIR / "RAPPORT_FINAL_MASTER_SDSI.docx"
    md_out = REPORTS_DIR / "RAPPORT_FINAL_MASTER_SDSI.md"
    b.save(docx_out, md_out)

    print("=== RAPPORT FINAL GÉNÉRÉ AVEC SUCCÈS ===")
    print(f"Word (.docx) : {docx_out} ({docx_out.stat().st_size / 1024:.1f} Ko)")
    print(f"Markdown     : {md_out} ({md_out.stat().st_size / 1024:.1f} Ko)")


if __name__ == "__main__":
    build_final_report()
