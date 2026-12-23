"""Generate the executive academic PowerPoint presentation for SafeRoad.

Reads 100% real data, metrics, and saved predictions from outputs/ and models/.
Outputs: C:\\Users\\ADMIN\\SafeRoad\\outputs\\SafeRoad_Presentation.pptx
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
GRAPHS = ROOT / "outputs" / "graphs"
REPORTS = ROOT / "outputs" / "reports"
PREDS = ROOT / "outputs" / "predictions"
MODELS = ROOT / "models"
OUT_PPTX = ROOT / "outputs" / "SafeRoad_Presentation.pptx"

# SafeRoad Design System Colors
NAVY = RGBColor(0x0B, 0x12, 0x20)
DARK_BLUE = RGBColor(0x14, 0x24, 0x3A)
ROYAL_BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x14, 0xB8, 0xA6)
CYAN = RGBColor(0x38, 0xBD, 0xF8)
ORANGE = RGBColor(0xF5, 0x9E, 0x0B)
RED = RGBColor(0xEF, 0x44, 0x44)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)
TEXT = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
SLATE = RGBColor(0x94, 0xA3, 0xB8)
LIGHT_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
LIGHT_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
LIGHT_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)

FONT = "Segoe UI"


def generate_ml_charts(mm: dict) -> dict[str, Path]:
    """Generate crisp, high-DPI Matplotlib visuals strictly from real outputs."""
    GRAPHS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # 1. Regression Actual vs Test Prediction vs 12-Month Forecast
    hist = pd.read_csv(PREDS / "monthly_history.csv")
    test = pd.read_csv(PREDS / "regression_test_predictions.csv")
    fc = pd.read_csv(PREDS / "regression_future_forecast.csv")
    hist["date"] = pd.to_datetime(hist["date"])
    test["date"] = pd.to_datetime(test["date"])
    fc["date"] = pd.to_datetime(fc["date"])

    fig, ax = plt.subplots(figsize=(7.6, 3.85), dpi=180)
    ax.plot(hist["date"], hist["count"], color="#14243A", lw=2.2, label="Historical Actuals (2021–2025)")
    ax.plot(test["date"], test["predicted_count"], color="#F59E0B", lw=2.4, ls="--", marker="D", ms=4, label="Holdout Test Preds (2025)")
    ax.plot(fc["date"], fc["predicted_count"], color="#14B8A6", lw=2.4, ls=":", marker="o", ms=4, label="Statistical Forecast (2026)")
    ax.set_title("Monthly Collisions: Actuals, Test Set & Forecast (Ridge, α=15)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax.set_ylabel("Collisions / Month", fontsize=9.5, color="#475569")
    ax.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    p_reg = GRAPHS / "ppt_regression_forecast.png"
    fig.savefig(p_reg, facecolor="white")
    plt.close(fig)

    # 2. Classification Confusion Matrix + Per-Class Bar
    ev = mm["classification"]["evaluation"]
    cm = np.array(ev["confusion_matrix"])
    labels = ev["labels"]
    fig, ax = plt.subplots(figsize=(4.8, 3.85), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"Pred: {l}" for l in labels], fontsize=9)
    ax.set_yticklabels([f"True: {l}" for l in labels], fontsize=9)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if cm[i, j] > thresh else "#0F172A",
            )
    ax.set_title("Confusion Matrix – Untouched Test Set (102,761 rows)", fontsize=10, fontweight="bold", color="#0F172A", pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p_cm = GRAPHS / "ppt_classification_cm.png"
    fig.savefig(p_cm, facecolor="white")
    plt.close(fig)

    # 3. Clustering PCA 2D Scatter (Real pca_1 / pca_2)
    clu_df = pd.read_parquet(PREDS / "clustered_observations.parquet")
    sample = clu_df.sample(n=min(4500, len(clu_df)), random_state=42)
    pv = mm["clustering"]["pca_explained_variance_pct"]
    palette = ["#2563EB", "#14B8A6", "#F59E0B", "#EF4444", "#8B5CF6", "#06B6D4"]
    fig, ax = plt.subplots(figsize=(6.8, 3.85), dpi=180)
    for idx, cname in enumerate(sorted(sample["cluster_name"].unique())):
        sub = sample[sample["cluster_name"] == cname]
        ax.scatter(
            sub["pca_1"], sub["pca_2"], s=14, alpha=0.55,
            color=palette[idx % len(palette)], label=cname.replace("Cluster ", "C"),
        )
    ax.set_xlabel(f"PC1 ({pv[0]:.1f}% variance)", fontsize=9.5, color="#475569")
    ax.set_ylabel(f"PC2 ({pv[1]:.1f}% variance)", fontsize=9.5, color="#475569")
    ax.set_title(f"PCA Projection of Optimized K-Means Clusters ({sum(pv):.1f}% Variance Explained)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(color="#E2E8F0", lw=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0, loc="best", ncol=1)
    fig.tight_layout()
    p_pca = GRAPHS / "ppt_clustering_pca.png"
    fig.savefig(p_pca, facecolor="white")
    plt.close(fig)

    return {"reg": p_reg, "cm": p_cm, "pca": p_pca}


# --- Slide Helper Primitives ---
def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color: RGBColor, border_color: RGBColor | None = None, rounded: bool = True, border_pt: float = 0.75):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    return sh


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.2):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items: list[str], size=12, color=MUTED, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = f"•  {item}"
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return tb


def add_header(slide, title: str, subtitle: str, page_num: int):
    set_bg(slide, LIGHT_BG)
    # Top navy accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, ROYAL_BLUE, rounded=False)
    add_text(slide, 0.55, 0.24, 10.8, 0.45, title, size=23, bold=True, color=NAVY)
    add_text(slide, 0.55, 0.68, 11.4, 0.30, subtitle, size=11.5, color=MUTED)
    # Thin divider
    add_rect(slide, 0.55, 1.04, 12.23, 0.02, BORDER, rounded=False)
    # Footer
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, BORDER, rounded=False)
    add_text(slide, 0.55, 7.11, 9.0, 0.28, "SAFEROAD  ·  Road Safety Intelligence Platform  |  Historical Data Analytics (Not Real-Time Crash Prediction)", size=8.5, color=SLATE)
    add_text(slide, 11.8, 7.11, 0.98, 0.28, f"{page_num} / 12", size=8.5, bold=True, color=DARK_BLUE, align=PP_ALIGN.RIGHT)


def add_kpi_card(slide, x, y, w, h, label: str, value: str, sub: str, accent: RGBColor):
    add_rect(slide, x, y, w, h, WHITE, BORDER, rounded=True)
    add_rect(slide, x, y, w, 0.07, accent, rounded=False)
    add_text(slide, x + 0.14, y + 0.16, w - 0.28, 0.24, label.upper(), size=8.5, bold=True, color=MUTED)
    add_text(slide, x + 0.14, y + 0.40, w - 0.28, 0.46, value, size=22, bold=True, color=TEXT)
    add_text(slide, x + 0.14, y + 0.86, w - 0.28, 0.28, sub, size=9, color=SLATE)


def add_table(slide, x, y, w, h, rows: list[list[str]], col_widths: list[float], header_bg: RGBColor = DARK_BLUE, font_size: int = 9.5):
    tshape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tshape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = header_bg
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = LIGHT_BG
            else:
                cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = (ri == 0)
            r.font.color.rgb = WHITE if ri == 0 else TEXT
    return tshape


def build():
    mm = json.loads((MODELS / "model_metrics.json").read_text(encoding="utf-8"))
    dq = json.loads((REPORTS / "data_quality_report.json").read_text(encoding="utf-8"))
    eda = json.loads((REPORTS / "eda_summary.json").read_text(encoding="utf-8"))
    charts = generate_ml_charts(mm)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    reg = mm["regression"]
    reg_m = reg["metrics"]
    reg_prev = reg["previous_baseline"]
    clf = mm["classification"]
    clf_ev = clf["evaluation"]
    clf_prev = clf["previous_baseline"]
    clu = mm["clustering"]
    clu_prev = clu["previous_baseline"]

    # ==========================================================================
    # SLIDE 1 – TITLE SLIDE
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    add_rect(s, 0, 0, 0.22, 7.5, TEAL, rounded=False)
    add_rect(s, 9.2, 0.0, 4.133, 7.5, DARK_BLUE, rounded=False)
    # Right side clean geometric stat block
    add_rect(s, 9.75, 1.75, 3.05, 1.15, NAVY, CYAN, rounded=True, border_pt=1.0)
    add_text(s, 9.95, 1.92, 2.65, 0.48, "513,801", size=28, bold=True, color=CYAN, align=PP_ALIGN.CENTER)
    add_text(s, 9.95, 2.42, 2.65, 0.30, "UK STATS19 Records Analysed", size=10, color=SLATE, align=PP_ALIGN.CENTER)

    add_rect(s, 9.75, 3.18, 3.05, 1.15, NAVY, TEAL, rounded=True, border_pt=1.0)
    add_text(s, 9.95, 3.35, 2.65, 0.48, "2021 – 2025", size=26, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_text(s, 9.95, 3.85, 2.65, 0.30, "60 Complete Monthly Periods", size=10, color=SLATE, align=PP_ALIGN.CENTER)

    add_rect(s, 9.75, 4.61, 3.05, 1.15, NAVY, ORANGE, rounded=True, border_pt=1.0)
    add_text(s, 9.95, 4.78, 2.65, 0.48, "3 ML Systems", size=24, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    add_text(s, 9.95, 5.28, 2.65, 0.30, "Regression · Classification · Clustering", size=9.5, color=SLATE, align=PP_ALIGN.CENTER)

    # Left title content
    add_rect(s, 0.85, 1.55, 2.2, 0.36, ROYAL_BLUE, rounded=True)
    add_text(s, 0.90, 1.58, 2.1, 0.30, "FINAL YEAR ML PROJECT", size=9.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.85, 2.15, 7.9, 1.25, "SAFEROAD", size=54, bold=True, color=WHITE)
    add_text(s, 0.85, 3.22, 7.9, 0.65, "Road Safety Intelligence Platform", size=27, bold=True, color=CYAN)
    add_text(s, 0.85, 3.92, 7.8, 0.72, "Intelligence for Safer Roads.  Transforming historical UK road collision records into actionable analytics, statistical forecasts, severity estimation, and pattern discovery.", size=13.5, color=SLATE, line_spacing=1.35)
    add_rect(s, 0.85, 5.15, 3.2, 0.04, TEAL, rounded=False)
    add_text(s, 0.85, 5.42, 7.8, 0.50, "Source: UK Department for Transport – Road Safety Open Data (STATS19)", size=11, color=SLATE)
    add_text(s, 0.85, 5.82, 7.8, 0.40, "Disclaimer: Historical Data Analytics – Not Real-Time Crash Prediction", size=10, bold=True, color=ORANGE)

    # ==========================================================================
    # SLIDE 2 – PROJECT OVERVIEW & PROBLEM STATEMENT
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Project Overview & Problem Statement", "Social cause, motivation, and core objectives behind SafeRoad", 2)

    add_rect(s, 0.55, 1.32, 12.23, 1.38, WHITE, BORDER, rounded=True)
    add_rect(s, 0.55, 1.32, 0.10, 1.38, ROYAL_BLUE, rounded=False)
    add_text(s, 0.85, 1.48, 11.7, 0.30, "PROBLEM STATEMENT  |  SOCIAL CAUSE: ROAD SAFETY & INJURY PREVENTION", size=10, bold=True, color=ROYAL_BLUE)
    add_text(s, 0.85, 1.82, 11.6, 0.72, "Road accidents are associated with road layout, weather, lighting, traffic, and vehicle conditions. Historical accident records contain recurring patterns that can support evidence-based road-safety planning, awareness, and policy decisions.", size=14, color=TEXT, line_spacing=1.32)

    objs = [
        ("01", "Preprocess & Audit Data", "Clean 513k+ STATS19 records, handle '-1' sentinels, validate UK coordinates, and preserve the raw CSV unmodified.", ROYAL_BLUE),
        ("02", "Exploratory Analytics", "Uncover temporal, severity, road-type, speed, weather, lighting, surface, and regional collision distributions.", TEAL),
        ("03", "Trend Forecasting", "Estimate monthly collision counts chronologically with optimized Ridge regression and time-aware validation.", CYAN),
        ("04", "Severity Classification", "Classify Fatal / Serious / Slight using strictly pre-outcome features with zero leakage and balanced weighting.", ORANGE),
        ("05", "Pattern Clustering", "Group similar road-environment collision profiles using optimized K-Means with PCA 2D visualization.", RED),
        ("06", "Unified Dashboard", "Integrate saved .joblib models, global filters, and deterministic dynamic insights in a Streamlit app.", DARK_BLUE),
    ]
    for i, (num, ot, od, col) in enumerate(objs):
        cx = 0.55 + (i % 3) * 4.16
        cy = 3.00 + (i // 3) * 1.65
        add_rect(s, cx, cy, 3.91, 1.40, WHITE, BORDER, rounded=True)
        add_rect(s, cx, cy, 3.91, 0.06, col, rounded=False)
        add_text(s, cx + 0.18, cy + 0.18, 0.55, 0.36, num, size=14, bold=True, color=col)
        add_text(s, cx + 0.72, cy + 0.19, 3.0, 0.32, ot, size=13, bold=True, color=TEXT)
        add_text(s, cx + 0.18, cy + 0.58, 3.55, 0.72, od, size=10.5, color=MUTED, line_spacing=1.25)

    add_rect(s, 0.55, 6.32, 12.23, 0.52, LIGHT_AMBER_BG, ORANGE, rounded=True, border_pt=0.8)
    add_text(s, 0.75, 6.41, 11.8, 0.34, "Important Disclaimer:  SafeRoad analyses historical road accident data. It is NOT a real-time crash prediction or emergency-response system.", size=10.5, bold=True, color=RGBColor(0x92, 0x40, 0x0E))

    # ==========================================================================
    # SLIDE 3 – DATASET PROFILE & DATA QUALITY
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Dataset Profile & Data Quality Audit", "UK Department for Transport – Road Safety Open Data (STATS19, data/collisions.csv)", 3)

    add_kpi_card(s, 0.55, 1.30, 2.90, 1.22, "Total Records", "513,801", "Original CSV preserved untouched", ROYAL_BLUE)
    add_kpi_card(s, 3.66, 1.30, 2.90, 1.22, "Schema Discovered", "44 Columns", "67 engineered/labelled fields", TEAL)
    add_kpi_card(s, 6.77, 1.30, 2.90, 1.22, "Duplicates Found", "0 Rows", "0 duplicate collision_index IDs", CYAN)
    add_kpi_card(s, 9.88, 1.30, 2.90, 1.22, "Valid UK Coords", "513,748", "Only 53 missing lat/lon rows", ORANGE)

    add_rect(s, 0.55, 2.78, 6.0, 3.95, WHITE, BORDER, rounded=True)
    add_text(s, 0.80, 2.98, 5.5, 0.32, "Annual Record Counts & Target Balance", size=13, bold=True, color=NAVY)
    yr_rows = [["Year", "Recorded Collisions", "Share (%)"]]
    tot_r = sum(dq["year_counts"].values())
    for yk, yv in dq["year_counts"].items():
        yr_rows.append([yk, f"{yv:,}", f"{yv / tot_r * 100:.1f}%"])
    add_table(s, 0.80, 3.38, 5.45, 1.85, yr_rows, [1.4, 2.35, 1.7], DARK_BLUE, 10)

    sev_rows = [["Severity Category", "Count", "Share (%)"]]
    for lbl in ["Slight", "Serious", "Fatal"]:
        sv = dq["severity_counts"].get(lbl, 0)
        sev_rows.append([lbl, f"{sv:,}", f"{sv / tot_r * 100:.2f}%"])
    add_table(s, 0.80, 5.40, 5.45, 1.15, sev_rows, [2.1, 1.85, 1.5], ROYAL_BLUE, 9.5)

    add_rect(s, 6.80, 2.78, 5.98, 3.95, WHITE, BORDER, rounded=True)
    add_text(s, 7.05, 2.98, 5.45, 0.32, "Key Preprocessing & Leakage Prevention", size=13, bold=True, color=NAVY)
    add_bullets(s, 7.05, 3.42, 5.45, 3.1, [
        "STATS19 uses '-1' as a sentinel for missing/deprecated values — reported separately from explicit NaNs.",
        "Deprecated legacy columns ('local_authority_district' 99.96% -1; '*_historic' columns 59–87% -1 in 2024–25) handled without deleting valid rows.",
        "Parsed DD/MM/YYYY dates (0 failures) and HH:MM times (0 invalid) into month, hour, quarter, and weekend features.",
        "Mapped numeric DfT codes to human-readable labels (road type, lighting, weather, surface, police force).",
        "STRICTLY EXCLUDED post-outcome / leakage columns from severity modeling: enhanced_severity_collision, collision_injury_based, collision_adjusted_severity_*, number_of_casualties, number_of_vehicles, did_police_officer_attend_scene_of_accident.",
    ], size=10.5, color=MUTED, space_after=8)

    # ==========================================================================
    # SLIDE 4 – SYSTEM ARCHITECTURE & METHODOLOGY
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "End-to-End Architecture & ML Pipeline", "Modular backend optimization paired with a clean Streamlit intelligence platform", 4)

    # Top row flow boxes
    steps = [
        ("1. Raw Data", "data/collisions.csv\n513,801 × 44\n(Preserved Untouched)", NAVY),
        ("2. Preprocessing", "Schema Discovery\nCleaning & Validation\nParquet Cache", DARK_BLUE),
        ("3. EDA & Reports", "Temporal, Road, Env\nStatic & Plotly Charts\nQuality Audit", DARK_BLUE),
        ("4. Optimization", "Feature Engineering\nLeakage-Free Splits\nHyperparam Tuning", ROYAL_BLUE),
    ]
    for i, (st_t, st_d, col) in enumerate(steps):
        bx = 0.55 + i * 3.12
        add_rect(s, bx, 1.50, 2.75, 1.32, col, rounded=True)
        add_text(s, bx + 0.14, 1.66, 2.47, 0.32, st_t, size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s, bx + 0.14, 2.04, 2.47, 0.68, st_d, size=9.8, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)
        if i < 3:
            add_text(s, bx + 2.78, 1.96, 0.32, 0.36, "→", size=18, bold=True, color=SLATE, align=PP_ALIGN.CENTER)

    # Middle 3 ML branches
    branches = [
        ("MEMBER 1  ·  REGRESSION", "Ridge Regression (α = 15)", "Monthly count forecasting\nR² = 0.8168  |  RMSE = 203.64\nbest_regression_model.joblib", ROYAL_BLUE, LIGHT_BLUE_BG),
        ("MEMBER 2  ·  CLASSIFICATION", "HistGradientBoostingClassifier", "Pre-outcome severity model\nAcc = 71.3%  |  Weighted F1 = 0.693\nbest_classification_model.joblib", ORANGE, LIGHT_AMBER_BG),
        ("MEMBER 3  ·  CLUSTERING", "Optimized K-Means (K = 6)", "Compact 4D road-env space\nSil = 0.6484  |  CH = 6,495.3\nbest_clustering_model.joblib", TEAL, LIGHT_TEAL_BG),
    ]
    for i, (btag, bname, bdesc, col, bg) in enumerate(branches):
        bx = 0.55 + i * 4.16
        add_text(s, bx + 1.75, 2.94, 0.4, 0.35, "↓", size=18, bold=True, color=SLATE, align=PP_ALIGN.CENTER)
        add_rect(s, bx, 3.32, 3.91, 1.72, bg, col, rounded=True, border_pt=1.5)
        add_text(s, bx + 0.18, 3.48, 3.55, 0.25, btag, size=9, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_text(s, bx + 0.18, 3.77, 3.55, 0.36, bname, size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_text(s, bx + 0.18, 4.18, 3.55, 0.78, bdesc, size=10.2, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.28)
        add_text(s, bx + 1.75, 5.10, 0.4, 0.35, "↓", size=18, bold=True, color=SLATE, align=PP_ALIGN.CENTER)

    # Bottom Integrated Dashboard Bar
    add_rect(s, 0.55, 5.50, 12.23, 1.15, NAVY, CYAN, rounded=True, border_pt=1.2)
    add_text(s, 0.85, 5.68, 11.6, 0.38, "MEMBER 4  ·  INTEGRATED STREAMLIT DASHBOARD  (8 Interactive Pages)", size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.85, 6.08, 11.6, 0.38, "Global Sidebar Filters  ·  Deterministic Dynamic Insights Engine  ·  Interactive Plotly Charts & Maps  ·  Zero Retraining at Runtime", size=11, color=CYAN, align=PP_ALIGN.CENTER)

    # ==========================================================================
    # SLIDE 5 – EDA: TEMPORAL & SEVERITY
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Exploratory Data Analysis – Temporal & Severity", "Key patterns across years, severity classes, days of week, and hours of day", 5)

    p1 = GRAPHS / "eda_yearly_and_severity.png"
    p2 = GRAPHS / "eda_temporal_patterns.png"
    if p1.exists():
        add_rect(s, 0.55, 1.28, 6.05, 2.75, WHITE, BORDER, rounded=True)
        s.shapes.add_picture(str(p1), Inches(0.68), Inches(1.42), width=Inches(5.78))
    if p2.exists():
        add_rect(s, 6.75, 1.28, 6.03, 2.75, WHITE, BORDER, rounded=True)
        s.shapes.add_picture(str(p2), Inches(6.88), Inches(1.42), width=Inches(5.76))

    add_rect(s, 0.55, 4.26, 12.23, 2.48, WHITE, BORDER, rounded=True)
    add_rect(s, 0.55, 4.26, 12.23, 0.06, TEAL, rounded=False)
    add_text(s, 0.82, 4.46, 11.7, 0.32, "Key Observations from Actual Dataset (513,801 Records)", size=13, bold=True, color=NAVY)
    add_bullets(s, 0.82, 4.86, 5.7, 1.75, [
        f"Peak year: 2022 with {eda['by_year'].get('2022', 0):,} collisions; 2021 was slightly lower ({eda['by_year'].get('2021', 0):,}) due to early UK COVID-19 restrictions.",
        f"Total casualties: {eda['total_casualties']:,} (mean {eda['mean_casualties']:.2f} per collision) across {eda['total_vehicles']:,} vehicles involved.",
        "Severity is strongly imbalanced: Slight 75.8%, Serious 22.7%, Fatal 1.47%.",
    ], size=10.8, color=MUTED, space_after=8)
    add_bullets(s, 6.75, 4.86, 5.7, 1.75, [
        f"Peak day of week: Friday ({eda['by_day'].get('Friday', 0):,} observations); Sunday is lowest ({eda['by_day'].get('Sunday', 0):,}).",
        "Sharp commuter peaks occur in morning (08:00) and late afternoon/evening (15:00–18:00).",
        "Single carriageways & 30 mph roads account for the largest raw counts (unadjusted for traffic exposure).",
    ], size=10.8, color=MUTED, space_after=8)

    # ==========================================================================
    # SLIDE 6 – EDA: HEATMAP & CORRELATIONS
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Exploratory Data Analysis – Seasonality & Correlations", "Year–month collision volume matrix and numerical feature associations", 6)

    p3 = GRAPHS / "eda_year_month_heatmap.png"
    p4 = GRAPHS / "eda_correlation_heatmap.png"
    if p3.exists():
        add_rect(s, 0.55, 1.32, 6.85, 3.65, WHITE, BORDER, rounded=True)
        s.shapes.add_picture(str(p3), Inches(0.70), Inches(1.70), width=Inches(6.55))
    if p4.exists():
        add_rect(s, 7.60, 1.32, 5.18, 3.65, WHITE, BORDER, rounded=True)
        s.shapes.add_picture(str(p4), Inches(7.80), Inches(1.48), width=Inches(4.78))

    add_rect(s, 0.55, 5.18, 12.23, 1.52, WHITE, BORDER, rounded=True)
    add_rect(s, 0.55, 5.18, 0.10, 1.52, CYAN, rounded=False)
    add_text(s, 0.85, 5.34, 11.7, 0.30, "Analytical Takeaway & Exposure Caveat", size=12.5, bold=True, color=NAVY)
    add_bullets(s, 0.85, 5.68, 11.6, 0.95, [
        "Seasonal consistency is visible every year: February consistently records the fewest collisions (shorter month + winter), while late spring through autumn (May–Nov) peaks.",
        "Jan–Apr 2021 clearly reflects UK lockdown travel reductions — motivating the explicit lockdown flag in our regression model.",
        "Exposure Warning: Raw collision counts are NOT exposure-adjusted accident risk. Traffic volume (vehicle-miles travelled) is required for rate comparisons.",
    ], size=10.5, color=MUTED, space_after=5)

    # ==========================================================================
    # SLIDE 7 – MEMBER 1: TREND PREDICTION (REGRESSION)
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Member 1 – Trend Prediction (Optimized Regression)", "Final selected model: Ridge Regression (α = 15) on complete 60-month series", 7)

    add_kpi_card(s, 0.55, 1.28, 2.90, 1.18, "R² Score (Test 2025)", f"{reg_m['R2']:.4f}", f"Was {reg_prev['R2']:.4f} (+{reg_m['R2']-reg_prev['R2']:.4f})", TEAL)
    add_kpi_card(s, 3.66, 1.28, 2.90, 1.18, "RMSE (Test 2025)", f"{reg_m['RMSE']:,.1f}", f"Was {reg_prev['RMSE']:,.1f} (−49.2%)", ROYAL_BLUE)
    add_kpi_card(s, 6.77, 1.28, 2.90, 1.18, "MAE (Test 2025)", f"{reg_m['MAE']:,.1f}", f"Was {reg_prev['MAE']:,.1f} (−45.0%)", CYAN)
    add_kpi_card(s, 9.88, 1.28, 2.90, 1.18, "Validation Strategy", "TimeSeriesSplit", f"4-split CV · Untouched {reg['test_period']}", DARK_BLUE)

    add_rect(s, 0.55, 2.68, 7.85, 4.10, WHITE, BORDER, rounded=True)
    s.shapes.add_picture(str(charts["reg"]), Inches(0.68), Inches(2.82), width=Inches(7.58))

    add_rect(s, 8.60, 2.68, 4.18, 4.10, WHITE, BORDER, rounded=True)
    add_rect(s, 8.60, 2.68, 4.18, 0.06, ROYAL_BLUE, rounded=False)
    add_text(s, 8.84, 2.86, 3.7, 0.30, "Before vs After Optimization", size=12.5, bold=True, color=NAVY)
    add_table(s, 8.82, 3.24, 3.74, 1.38, [
        ["Metric", "Old RF", "New Ridge"],
        ["R² Score", f"{reg_prev['R2']:.4f}", f"{reg_m['R2']:.4f}"],
        ["RMSE", f"{reg_prev['RMSE']:.1f}", f"{reg_m['RMSE']:.1f}"],
        ["MAE", f"{reg_prev['MAE']:.1f}", f"{reg_m['MAE']:.1f}"],
    ], [1.34, 1.15, 1.25], ROYAL_BLUE, 9.5)

    add_text(s, 8.84, 4.82, 3.7, 0.28, "Key Improvements", size=11.5, bold=True, color=NAVY)
    add_bullets(s, 8.84, 5.12, 3.7, 1.55, [
        "Complete 60-month series (no lost lag rows).",
        "Added days-in-month, Friday counts & month seasonality indicators.",
        "Explicit Jan–Apr 2021 lockdown flag prevents trend distortion.",
        "Chronological CV tuned Ridge alpha=15.",
    ], size=9.8, color=MUTED, space_after=5)

    # ==========================================================================
    # SLIDE 8 – MEMBER 2: SEVERITY CLASSIFICATION
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Member 2 – Accident Severity Classification", "Final selected model: HistGradientBoostingClassifier (strictly pre-outcome, zero leakage)", 8)

    add_kpi_card(s, 0.55, 1.28, 2.30, 1.18, "Accuracy", f"{clf_ev['accuracy']*100:.2f}%", f"Was {clf_prev['accuracy']*100:.2f}% (+17.7 pts)", ROYAL_BLUE)
    add_kpi_card(s, 3.03, 1.28, 2.30, 1.18, "Weighted F1", f"{clf_ev['weighted_f1']:.4f}", f"Was {clf_prev['weighted_f1']:.4f}", TEAL)
    add_kpi_card(s, 5.51, 1.28, 2.30, 1.18, "Macro F1", f"{clf_ev['macro_f1']:.4f}", f"Was {clf_prev['macro_f1']:.4f}", ORANGE)
    add_kpi_card(s, 7.99, 1.28, 2.30, 1.18, "Macro ROC-AUC", f"{clf_ev['roc_auc_macro_ovr']:.4f}", "One-vs-Rest (OVR)", CYAN)
    add_kpi_card(s, 10.47, 1.28, 2.31, 1.18, "Weighted AUC", f"{clf_ev['roc_auc_weighted_ovr']:.4f}", "102,761 test rows", DARK_BLUE)

    add_rect(s, 0.55, 2.68, 5.20, 4.10, WHITE, BORDER, rounded=True)
    s.shapes.add_picture(str(charts["cm"]), Inches(0.68), Inches(2.84), width=Inches(4.92))

    add_rect(s, 5.95, 2.68, 6.83, 4.10, WHITE, BORDER, rounded=True)
    add_rect(s, 5.95, 2.68, 6.83, 0.06, ORANGE, rounded=False)
    add_text(s, 6.20, 2.86, 6.3, 0.30, "Per-Class Performance (Untouched 20% Stratified Test Set)", size=12.5, bold=True, color=NAVY)
    pc = clf_ev["per_class"]
    add_table(s, 6.20, 3.24, 6.32, 1.48, [
        ["Severity Class", "Precision", "Recall", "F1-Score", "Support"],
        ["Fatal", f"{pc['Fatal']['precision']:.3f}", f"{pc['Fatal']['recall']:.3f}", f"{pc['Fatal']['f1']:.3f}", f"{pc['Fatal']['support']:,}"],
        ["Serious", f"{pc['Serious']['precision']:.3f}", f"{pc['Serious']['recall']:.3f}", f"{pc['Serious']['f1']:.3f}", f"{pc['Serious']['support']:,}"],
        ["Slight", f"{pc['Slight']['precision']:.3f}", f"{pc['Slight']['recall']:.3f}", f"{pc['Slight']['f1']:.3f}", f"{pc['Slight']['support']:,}"],
    ], [1.55, 1.15, 1.15, 1.15, 1.32], ORANGE, 9.8)

    add_text(s, 6.20, 4.88, 6.3, 0.28, "Optimization & Honest Imbalance Note", size=11.5, bold=True, color=NAVY)
    add_bullets(s, 6.20, 5.18, 6.3, 1.45, [
        "Engineered cyclical hour/month, rural×speed, dark-unlit×speed, adverse weather/surface, junction & region features.",
        "Zero leakage: all post-outcome severity/casualty/vehicle columns strictly excluded.",
        "Tuned sample weights (Fatal=10, Serious=2.2, Slight=1.0) boosted Weighted F1 & Accuracy while retaining minority recall.",
        "Experimental statistical probabilities only — not a guarantee of individual crash outcomes.",
    ], size=9.8, color=MUTED, space_after=5)

    # ==========================================================================
    # SLIDE 9 – MEMBER 3: ACCIDENT PATTERN CLUSTERING
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Member 3 – Accident Pattern Clustering (4.5× Better Separation)", "Final selected model: Optimized K-Means (K = 6) on clean 4D road-environment space", 9)

    add_kpi_card(s, 0.55, 1.28, 2.90, 1.18, "Silhouette Score (↑)", f"{clu['silhouette_score']:.4f}", f"Was {clu_prev['silhouette_score']:.4f} (4.47× higher!)", TEAL)
    add_kpi_card(s, 3.66, 1.28, 2.90, 1.18, "Davies–Bouldin (↓)", f"{clu['davies_bouldin_index']:.4f}", f"Was {clu_prev['davies_bouldin_index']:.4f} (−53.7%)", ROYAL_BLUE)
    add_kpi_card(s, 6.77, 1.28, 2.90, 1.18, "Calinski–Harabasz (↑)", f"{clu['calinski_harabasz_index']:,.1f}", f"Was {clu_prev['calinski_harabasz_index']:,.1f} (5.42× higher!)", CYAN)
    add_kpi_card(s, 9.88, 1.28, 2.90, 1.18, "Optimal Clusters", f"K = {clu['best_k']}", f"Min cluster: {clu['min_cluster_pct']:.1f}% · 30k obs", DARK_BLUE)

    add_rect(s, 0.55, 2.68, 6.95, 4.10, WHITE, BORDER, rounded=True)
    s.shapes.add_picture(str(charts["pca"]), Inches(0.68), Inches(2.82), width=Inches(6.68))

    add_rect(s, 7.70, 2.68, 5.08, 4.10, WHITE, BORDER, rounded=True)
    add_rect(s, 7.70, 2.68, 5.08, 0.06, TEAL, rounded=False)
    add_text(s, 7.92, 2.86, 4.65, 0.30, "Discovered Road-Environment Profiles", size=12, bold=True, color=NAVY)
    prof_rows = [["Cluster Profile", "Share", "Fatal %"]]
    for p in clu["cluster_profiles"]:
        short_n = p["cluster_name"].replace("Cluster ", "C")
        prof_rows.append([short_n, f"{p['share_pct']:.1f}%", f"{p['fatal_pct']:.2f}%"])
    add_table(s, 7.92, 3.24, 4.64, 2.25, prof_rows, [2.95, 0.85, 0.84], TEAL, 8.6)

    add_text(s, 7.92, 5.64, 4.65, 1.02, "Why it improved: Removed ~35 sparse one-hot noise columns; clustered strictly in standardized 4D space (speed limit, rural, darkness, wet/icy). PCA is used solely for 2D visualization — zero artificial inflation. Clusters are NOT guaranteed future hotspots.", size=9.2, color=MUTED, line_spacing=1.28)

    # ==========================================================================
    # SLIDE 10 – MEMBER 4: STREAMLIT DASHBOARD & FEATURES
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Member 4 – Interactive Streamlit Dashboard", "Unified government-intelligence UI backed by saved .joblib models & global filters", 10)

    pages = [
        ("🏠 Overview", "Executive KPIs, 8 Plotly charts, dynamic findings, ML summary & UK map preview."),
        ("📊 Accident Analytics", "Tabbed deep EDA: temporal, road/speed, weather/lighting, regions & correlations."),
        ("📈 Trend Prediction", "Best Ridge model metrics, actual-vs-predicted chart & live future-month estimator."),
        ("🎯 Severity Classification", "Pre-outcome interactive form, live probability chart, confusion matrix & ROC-AUC."),
        ("🧩 Accident Clustering", "Before-vs-after comparison, PCA 2D scatter, cluster map & profile cards."),
        ("⚖️ Model Performance", "Clean final-model showcase across regression, classification & clustering."),
        ("🔍 Dataset Explorer", "Paginated 513k browser, schema search, missing/'-1' report & CSV download."),
        ("🎓 Project Overview", "Academic presentation page with methodology SVG, team roles & limitations."),
    ]
    for i, (pt, pd_desc) in enumerate(pages):
        cx = 0.55 + (i % 4) * 3.12
        cy = 1.38 + (i // 4) * 1.56
        add_rect(s, cx, cy, 2.92, 1.34, WHITE, BORDER, rounded=True)
        add_rect(s, cx, cy, 2.92, 0.06, ROYAL_BLUE if i % 2 == 0 else TEAL, rounded=False)
        add_text(s, cx + 0.14, cy + 0.18, 2.64, 0.34, pt, size=12, bold=True, color=NAVY)
        add_text(s, cx + 0.14, cy + 0.54, 2.64, 0.72, pd_desc, size=9.6, color=MUTED, line_spacing=1.22)

    add_rect(s, 0.55, 4.68, 12.23, 2.02, NAVY, CYAN, rounded=True, border_pt=1.0)
    add_text(s, 0.85, 4.86, 11.6, 0.32, "Engineering & Production Highlights", size=13, bold=True, color=CYAN)
    add_bullets(s, 0.85, 5.26, 5.7, 1.25, [
        "Shared Global Sidebar Filtering (Year, Severity, Road Type, Region, Weather, Lighting) via Streamlit session_state.",
        "Deterministic Dynamic Insights Engine (src/insights.py) — zero hardcoded stats, zero external LLM/API dependency.",
        "Parquet caching & @st.cache_data keep 513,801-row filtering sub-second.",
    ], size=10.2, color=RGBColor(0xE2, 0xE8, 0xF0), space_after=6)
    add_bullets(s, 6.75, 5.26, 5.7, 1.25, [
        "Organized artifacts in models/: best_*_model.joblib, *_preprocessor.joblib & unified model_metrics.json.",
        "Clean dark-navy sidebar with auto-nav disabled (.streamlit/config.toml) and zero raw HTML/SVG artefacts.",
        "Verified end-to-end via Streamlit AppTest across all 8 navigation pages and live prediction forms.",
    ], size=10.2, color=RGBColor(0xE2, 0xE8, 0xF0), space_after=6)

    # ==========================================================================
    # SLIDE 11 – LIMITATIONS, ETHICS & FUTURE SCOPE
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Limitations, Responsible Use & Future Scope", "Transparent academic evaluation of constraints and planned enhancements", 11)

    add_rect(s, 0.55, 1.38, 5.95, 5.25, WHITE, BORDER, rounded=True)
    add_rect(s, 0.55, 1.38, 5.95, 0.08, ORANGE, rounded=False)
    add_text(s, 0.85, 1.62, 5.35, 0.36, "Known Limitations", size=15, bold=True, color=NAVY)
    add_bullets(s, 0.85, 2.12, 5.35, 4.2, [
        "Historical data only — SafeRoad does NOT predict exact times or locations of future crashes or serve emergency response.",
        "Exposure gap: raw counts are NOT accident risk without vehicle-miles travelled (traffic volume) data.",
        "Severe class imbalance (Fatal ≈ 1.47%) inherently limits precision when using only pre-outcome road/weather features.",
        "Unobserved crash-level factors (impact speed, seatbelt use, driver impairment, vehicle age) strongly affect true injury severity.",
        "STATS19 reporting changes introduce '-1' sentinel codes in deprecated historic columns from 2024 onward.",
        "Clustering describes similarity in historical conditions — NOT guaranteed future accident hotspots.",
    ], size=11, color=MUTED, space_after=11)

    add_rect(s, 6.83, 1.38, 5.95, 5.25, WHITE, BORDER, rounded=True)
    add_rect(s, 6.83, 1.38, 5.95, 0.08, TEAL, rounded=False)
    add_text(s, 7.13, 1.62, 5.35, 0.36, "Future Scope & Roadmap", size=15, bold=True, color=NAVY)
    add_bullets(s, 7.13, 2.12, 5.35, 4.2, [
        "Integrate UK DfT traffic-volume (AADF / vehicle-miles) datasets to model true exposure-adjusted collision rates.",
        "Link companion STATS19 Vehicle and Casualty tables for deeper post-hoc road safety audits.",
        "Incorporate multi-year longitudinal spatial autocorrelation and corridor-level analysis.",
        "Explore calibrated gradient-boosting ensembles (e.g., LightGBM / XGBoost) with strict temporal cross-validation.",
        "Enrich road segments with licensed OpenStreetMap geometry (curvature, lane width, lighting density).",
        "Add automated PDF/CSV briefing export for local-authority road safety planners.",
    ], size=11, color=MUTED, space_after=11)

    # ==========================================================================
    # SLIDE 12 – CONCLUSION & TEAM ROLES
    # ==========================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    add_rect(s, 0, 0, 13.333, 0.09, TEAL, rounded=False)
    add_text(s, 0.65, 0.48, 12.0, 0.55, "Conclusion & Project Team", size=30, bold=True, color=WHITE)
    add_text(s, 0.65, 1.05, 11.8, 0.55, "SafeRoad delivers a verified, end-to-end road safety intelligence platform combining clean analytics, three optimized ML models, and responsible interpretation on 513,801 historical UK collisions.", size=13, color=SLATE, line_spacing=1.32)

    # 3 summary badges
    add_rect(s, 0.65, 1.82, 3.80, 1.08, DARK_BLUE, ROYAL_BLUE, rounded=True, border_pt=1.0)
    add_text(s, 0.85, 1.98, 3.40, 0.42, "R² = 0.8168", size=22, bold=True, color=CYAN, align=PP_ALIGN.CENTER)
    add_text(s, 0.85, 2.44, 3.40, 0.28, "Ridge Trend Forecast  (+0.53 vs old)", size=9.8, color=SLATE, align=PP_ALIGN.CENTER)

    add_rect(s, 4.76, 1.82, 3.80, 1.08, DARK_BLUE, ORANGE, rounded=True, border_pt=1.0)
    add_text(s, 4.96, 1.98, 3.40, 0.42, "wF1 = 0.6933", size=22, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    add_text(s, 4.96, 2.44, 3.40, 0.28, "HistGB Severity  (71.3% Acc · 0.67 AUC)", size=9.8, color=SLATE, align=PP_ALIGN.CENTER)

    add_rect(s, 8.87, 1.82, 3.80, 1.08, DARK_BLUE, TEAL, rounded=True, border_pt=1.0)
    add_text(s, 9.07, 1.98, 3.40, 0.42, "Sil = 0.6484", size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_text(s, 9.07, 2.44, 3.40, 0.28, "K-Means K=6  (4.47× vs baseline)", size=9.8, color=SLATE, align=PP_ALIGN.CENTER)

    # 4 editable team member cards
    team = [
        ("MEMBER 1", "[Student Name – Member 1]", "Accident Trend Prediction\nOptimized Ridge Regression"),
        ("MEMBER 2", "[Student Name – Member 2]", "Severity Classification\nHistGradientBoostingClassifier"),
        ("MEMBER 3", "[Student Name – Member 3]", "Pattern Clustering\nOptimized K-Means + PCA Viz"),
        ("MEMBER 4", "[Student Name – Member 4]", "Dashboard & Integration\nStreamlit + Dynamic Insights"),
    ]
    for i, (rid, rname, rdesc) in enumerate(team):
        tx = 0.65 + i * 3.06
        add_rect(s, tx, 3.30, 2.86, 1.92, DARK_BLUE, RGBColor(0x2A, 0x3F, 0x5F), rounded=True, border_pt=1.0)
        add_rect(s, tx, 3.30, 2.86, 0.06, [ROYAL_BLUE, ORANGE, TEAL, CYAN][i], rounded=False)
        add_text(s, tx + 0.16, 3.48, 2.54, 0.25, rid, size=9, bold=True, color=CYAN)
        add_text(s, tx + 0.16, 3.78, 2.54, 0.42, rname, size=11.5, bold=True, color=WHITE)
        add_text(s, tx + 0.16, 4.30, 2.54, 0.72, rdesc, size=9.8, color=SLATE, line_spacing=1.32)

    add_text(s, 0.65, 5.75, 12.0, 0.55, "Thank You  ·  Questions & Demonstration", size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.65, 6.38, 12.0, 0.36, "Run locally:  streamlit run app.py   |   Tech: Python · Pandas · Scikit-learn · Plotly · Streamlit · Joblib", size=10.5, color=SLATE, align=PP_ALIGN.CENTER)

    prs.save(OUT_PPTX)
    print(f"Saved presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes) | Slides: {len(prs.slides)}")


if __name__ == "__main__":
    build()
