"""Generate ML_IDS_Master_Study_Guide.pdf — complete, honest, viva-ready project guide."""

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from src.config import OUTPUTS_DIR

PDF_OUT = OUTPUTS_DIR / "ML_IDS_Master_Study_Guide.pdf"

# SOC dark navy & teal accent palette
C_NAVY = colors.HexColor("#0B1220")
C_PANEL = colors.HexColor("#111A2E")
C_ACCENT = colors.HexColor("#00B8D9")
C_ACCENT_DARK = colors.HexColor("#007D99")
C_SLATE = colors.HexColor("#334155")
C_MUTED = colors.HexColor("#64748B")
C_LIGHT = colors.HexColor("#F1F5F9")
C_BORDER = colors.HexColor("#CBD5E1")
C_HIGHLIGHT = colors.HexColor("#E0F7FC")
C_WHITE = colors.white

PAGE_W, PAGE_H = A4


def draw_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(C_NAVY)
    canvas.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    canvas.setFillColor(colors.HexColor("#101B30"))
    canvas.circle(PAGE_W - 2.2 * cm, 4.2 * cm, 9.2 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#152440"))
    canvas.circle(PAGE_W - 2.2 * cm, 4.2 * cm, 6.0 * cm, stroke=0, fill=1)

    canvas.setFillColor(C_ACCENT)
    for dx, dy in ((2.0, 26.8), (3.4, 27.5), (2.8, 25.6), (1.8, 24.4)):
        canvas.circle(dx * cm, dy * cm, 2.8, stroke=0, fill=1)

    canvas.setFillColor(C_ACCENT)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(2.0 * cm, 22.0 * cm, "FINAL YEAR DIPLOMA PROJECT  •  MASTER STUDY GUIDE")

    canvas.setFillColor(C_WHITE)
    canvas.setFont("Helvetica-Bold", 29)
    canvas.drawString(2.0 * cm, 20.1 * cm, "ML-Based Network Threat /")
    canvas.drawString(2.0 * cm, 18.8 * cm, "Intrusion Detection System")

    canvas.setStrokeColor(C_ACCENT)
    canvas.setLineWidth(2.6)
    canvas.line(2.0 * cm, 17.8 * cm, 8.8 * cm, 17.8 * cm)

    canvas.setFillColor(colors.HexColor("#CBD5E1"))
    canvas.setFont("Helvetica", 12)
    canvas.drawString(2.0 * cm, 16.7 * cm, "Complete Project Explanation, Verified Results,")
    canvas.drawString(2.0 * cm, 16.0 * cm, "Honest Limitations, File Map & Viva Resources")

    cards = [
        ("DATASET", "NSL-KDD", "148,517 flows · 41 features"),
        ("BEST MODEL (0.50)", "XGBoost", "77.94% Acc · 0.9647 AUC"),
        ("HYBRID (0.05 + IF)", "73.69% Recall", "58.27% unseen · 3.40% FA"),
    ]
    cw = 5.2 * cm
    gap = 0.65 * cm
    y_card = 10.6 * cm
    for i, (k, big, sub) in enumerate(cards):
        xc = 2.0 * cm + i * (cw + gap)
        canvas.setFillColor(C_PANEL)
        canvas.setStrokeColor(C_ACCENT if i == 1 else colors.HexColor("#24344F"))
        canvas.setLineWidth(1.4 if i == 1 else 0.8)
        canvas.roundRect(xc, y_card, cw, 3.0 * cm, 8, stroke=1, fill=1)
        canvas.setFillColor(C_ACCENT)
        canvas.setFont("Helvetica-Bold", 7.6)
        canvas.drawString(xc + 0.42 * cm, y_card + 2.25 * cm, k)
        canvas.setFillColor(C_WHITE)
        canvas.setFont("Helvetica-Bold", 15)
        canvas.drawString(xc + 0.42 * cm, y_card + 1.35 * cm, big)
        canvas.setFillColor(colors.HexColor("#94A3B8"))
        canvas.setFont("Helvetica", 8.4)
        canvas.drawString(xc + 0.42 * cm, y_card + 0.62 * cm, sub)

    canvas.setFillColor(colors.HexColor("#94A3B8"))
    canvas.setFont("Helvetica", 9)
    canvas.drawString(2.0 * cm, 3.1 * cm, "Python 3.12  •  Pandas / NumPy  •  Scikit-learn  •  XGBoost  •  TensorFlow / Keras  •  Plotly  •  Streamlit")
    canvas.drawString(2.0 * cm, 2.4 * cm, "19 Automated Tests Passed  •  Real Verified Data Only  •  December 29, 2026")
    canvas.restoreState()


def draw_inner(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(C_NAVY)
    canvas.rect(0, PAGE_H - 1.05 * cm, PAGE_W, 1.05 * cm, stroke=0, fill=1)
    canvas.setFillColor(C_ACCENT)
    canvas.rect(0, PAGE_H - 1.11 * cm, PAGE_W, 0.06 * cm, stroke=0, fill=1)
    canvas.setFillColor(C_WHITE)
    canvas.setFont("Helvetica-Bold", 8.2)
    canvas.drawString(1.5 * cm, PAGE_H - 0.68 * cm, "ML-Based Network Threat / Intrusion Detection System")
    canvas.setFillColor(C_ACCENT)
    canvas.setFont("Helvetica", 7.8)
    canvas.drawRightString(PAGE_W - 1.5 * cm, PAGE_H - 0.68 * cm, "Master Study Guide & Viva Reference")

    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.5 * cm, 1.15 * cm, PAGE_W - 1.5 * cm, 1.15 * cm)
    canvas.setFillColor(C_MUTED)
    canvas.setFont("Helvetica", 7.8)
    canvas.drawString(1.5 * cm, 0.7 * cm, "Final Year Diploma Project  •  NSL-KDD Benchmark  •  Verified Numbers Only")
    canvas.drawRightString(PAGE_W - 1.5 * cm, 0.7 * cm, f"Page {doc.page}")
    canvas.restoreState()


def wrapped_table(rows, col_widths, highlight_row=None, pad_v=4.0, font_size=7.9):
    s_hdr = ParagraphStyle("hdr", fontName="Helvetica-Bold", fontSize=font_size, textColor=C_WHITE, leading=font_size + 2.5)
    s_cel = ParagraphStyle("cel", fontName="Helvetica", fontSize=font_size, textColor=C_SLATE, leading=font_size + 2.5)
    s_cel_b = ParagraphStyle("celb", fontName="Helvetica-Bold", fontSize=font_size, textColor=C_NAVY, leading=font_size + 2.5)

    data = [[Paragraph(str(c), s_hdr) for c in rows[0]]]
    for r_idx, r in enumerate(rows[1:], start=1):
        style_use = s_cel_b if r_idx == highlight_row else s_cel
        data.append([Paragraph(str(c), style_use) for c in r])

    t = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if highlight_row is not None:
        ts.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), C_HIGHLIGHT))
    t.setStyle(TableStyle(ts))
    return t


def build_pdf() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    res_df = pd.read_csv(OUTPUTS_DIR / "results_summary.csv")
    eda_df = pd.read_csv(OUTPUTS_DIR / "eda_summary.csv")
    thr_df = pd.read_csv(OUTPUTS_DIR / "threshold_table.csv")
    base_df = pd.read_csv(OUTPUTS_DIR / "baseline_comparison.csv")
    anom_df = pd.read_csv(OUTPUTS_DIR / "anomaly_comparison.csv")
    mc_df = pd.read_csv(OUTPUTS_DIR / "multiclass_report.csv", index_col=0)
    cv_df = pd.read_csv(OUTPUTS_DIR / "cross_validation.csv")
    speed = json.loads((OUTPUTS_DIR / "speed_test.json").read_text(encoding="utf-8"))

    doc = BaseDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        title="ML-Based Network Threat / Intrusion Detection System — Master Study Guide",
        author="Final Year Diploma Project",
    )
    cover_frame = Frame(0, 0, PAGE_W, PAGE_H, id="cover", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    inner_frame = Frame(1.5 * cm, 1.45 * cm, PAGE_W - 3.0 * cm, PAGE_H - 2.9 * cm, id="inner")
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[cover_frame], onPage=draw_cover),
        PageTemplate(id="Inner", frames=[inner_frame], onPage=draw_inner),
    ])

    _ = getSampleStyleSheet()
    s_tag = ParagraphStyle("Tag", fontName="Helvetica-Bold", fontSize=7.8, textColor=C_ACCENT_DARK, spaceAfter=2)
    s_h1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=15.5, textColor=C_NAVY, spaceAfter=5, leading=19)
    s_h2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=10.5, textColor=C_NAVY, spaceBefore=7, spaceAfter=3.5)
    s_body = ParagraphStyle("Body", fontName="Helvetica", fontSize=8.7, textColor=C_SLATE, leading=12.6, spaceAfter=4)
    s_bul = ParagraphStyle("Bul", fontName="Helvetica", fontSize=8.4, textColor=C_SLATE, leading=12.0, leftIndent=10, spaceAfter=2.2)
    s_cap = ParagraphStyle("Cap", fontName="Helvetica-Oblique", fontSize=7.5, textColor=C_MUTED, alignment=1, spaceBefore=2, spaceAfter=5)
    s_code = ParagraphStyle("Code", fontName="Courier", fontSize=7.7, textColor=C_NAVY, backColor=C_LIGHT, leftIndent=7, rightIndent=7, spaceBefore=3, spaceAfter=4, leading=11.0)

    story = [NextPageTemplate("Inner"), PageBreak()]

    # ================= PAGE 2: OVERVIEW, PIPELINE & DATASET =================
    story.append(Paragraph("SECTION 01  //  OVERVIEW, PIPELINE &amp; DATASET", s_tag))
    story.append(Paragraph("What This Project Does &amp; How It Works", s_h1))
    story.append(Paragraph(
        "This project analyzes network connection records from the <b>NSL-KDD</b> dataset to classify each flow as "
        "<b>Normal</b> or <b>Attack</b>, estimate its attack category and approximate <b>MITRE ATT&amp;CK</b> tactic, "
        "and display flagged alerts in a dark-themed <b>Streamlit SOC dashboard</b>. It combines 4 supervised ML models, "
        "an unsupervised <b>Isolation Forest</b> anomaly detector, per-alert feature explanations (<i>Why was this flagged?</i>), "
        "and 19 automated tests.",
        s_body,
    ))

    story.append(Paragraph("1.1  End-to-End 6-Stage Pipeline", s_h2))
    pipe_rows = [
        ["Stage", "Script / File", "What Happens"],
        ["1. Validation &amp; EDA", "src/validate.py, src/eda.py", "Checks columns (41/42/43 or header), empty cells &amp; non-negative numbers. 0 missing, 0 duplicates."],
        ["2. Leak-Free Split &amp; Scale", "src/preprocess.py", "KDDTrain+ split 80/20 stratified (100,778 train / 25,195 val). KDDTest+ (22,544) untouched. Scaler + OHE fit on train only → 122 features."],
        ["3. Feature Selection", "src/train_models.py", "Random Forest feature importance ranks all 122 encoded features and keeps the Top 30."],
        ["4. Models &amp; Anomaly", "src/train_models.py, src/anomaly.py", "Trains Random Forest, SVM (Calibrated LinearSVC), Keras MLP, XGBoost, bonus 5-class XGBoost, and Isolation Forest on normal traffic."],
        ["5. Threshold Selection", "src/threshold_table.py", "Selects alert threshold 0.05 on validation data only (highest recall with ≤1% validation false alarms)."],
        ["6. SOC Dashboard", "app.py, src/ui_charts.py", "KPI cards, 4 interactive Plotly charts, filterable Alerts Log, CSV export, ATT&amp;CK tag &amp; top-5 feature explanation."],
    ]
    story.append(wrapped_table(pipe_rows, [3.3 * cm, 4.7 * cm, 10.0 * cm], pad_v=3.5))

    story.append(Paragraph("1.2  NSL-KDD Dataset Summary (148,517 Flows · 41 Features)", s_h2))
    eda_rows = [["Category", "Train Count", "Train %", "Test Count", "Test %", "Combined", "Share"]]
    for _, r in eda_df.iterrows():
        eda_rows.append([
            r["category"],
            f"{int(r['train_count']):,}",
            f"{r['train_pct']:.2f}%",
            f"{int(r['test_count']):,}",
            f"{r['test_pct']:.2f}%",
            f"{int(r['total_count']):,}",
            f"{r['total_pct']:.2f}%",
        ])
    story.append(wrapped_table(eda_rows, [2.7 * cm, 2.5 * cm, 2.2 * cm, 2.5 * cm, 2.2 * cm, 3.2 * cm, 2.7 * cm], pad_v=3.5))
    story.append(Spacer(1, 0.25 * cm))

    if (OUTPUTS_DIR / "class_distribution.png").exists():
        story.append(Image(str(OUTPUTS_DIR / "class_distribution.png"), width=15.6 * cm, height=8.4 * cm))
        story.append(Paragraph("Figure 1: Combined NSL-KDD class distribution (148,517 flows, 41 input features).", s_cap))
    story.append(Paragraph(
        "<b>Key insight:</b> <b>R2L</b> (0.79% train → 12.81% test) and <b>U2R</b> (0.04% train → 0.30% test) are severely imbalanced. "
        "KDDTest+ also contains <b>17 attack types never seen in training</b> (3,750 flows).",
        s_body,
    ))
    story.append(PageBreak())

    # ================= PAGE 3: VERIFIED BENCHMARKS & UNSEEN ATTACKS =================
    story.append(Paragraph("SECTION 02  //  VERIFIED MODEL RESULTS (KDDTEST+)", s_tag))
    story.append(Paragraph("4-Model Benchmark &amp; Seen vs. Unseen Attack Recall", s_h1))
    story.append(Paragraph(
        "All four supervised models were trained on the exact same Top-30 features and tested on untouched <b>KDDTest+ (n = 22,544)</b> "
        "at default threshold <b>0.50</b>. Quote <b>77.94%</b> (KDDTest+) as your headline accuracy — not validation or cross-validation.",
        s_body,
    ))

    b_rows = [["Model", "Test Acc", "Precision", "Recall", "F1-Score", "ROC-AUC", "Val Acc", "FP", "FN"]]
    for _, r in res_df.iterrows():
        b_rows.append([
            r["model"],
            f"{r['accuracy']*100:.2f}%",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
            f"{r['roc_auc']:.4f}",
            f"{r['val_accuracy']*100:.2f}%",
            f"{int(r['fp']):,}",
            f"{int(r['fn']):,}",
        ])
    story.append(wrapped_table(b_rows, [3.3 * cm, 1.9 * cm, 1.9 * cm, 1.8 * cm, 1.85 * cm, 1.9 * cm, 1.9 * cm, 1.65 * cm, 1.8 * cm], highlight_row=1, pad_v=3.8))

    cv_mean = cv_df.loc[cv_df["fold"] == "mean"].iloc[0]
    cv_std = cv_df.loc[cv_df["fold"] == "std"].iloc[0]
    story.append(Paragraph(
        f"<b>5-Fold Cross-Validation (KDDTrain+):</b> Mean Accuracy = <b>{cv_mean['accuracy']:.2f}%</b>, "
        f"Mean F1 = <b>{cv_mean['f1']:.2f}%</b> (std <b>{cv_std['f1']:.2f}%</b>). "
        "Much higher than KDDTest+ because all folds share the training attack types.",
        s_body,
    ))

    img_row = Table(
        [[
            Image(str(OUTPUTS_DIR / "model_comparison.png"), width=10.5 * cm, height=5.48 * cm),
            Image(str(OUTPUTS_DIR / "confusion_matrix.png"), width=7.0 * cm, height=5.86 * cm),
        ]],
        colWidths=[10.8 * cm, 7.2 * cm],
    )
    img_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(img_row)
    story.append(Paragraph("Figure 2 (left): All 4 models on KDDTest+ (0.50).   Figure 3 (right): XGBoost confusion matrix (TN=9,444, TP=8,127, FP=267, FN=4,706).", s_cap))

    story.append(Paragraph("2.1  Seen vs. Unseen Attack Recall (XGBoost, Threshold 0.50)", s_h2))
    seen_rows = [
        ["Attack Group (KDDTest+)", "Types", "Total Flows", "Detected", "Missed", "Recall", "Key Observation"],
        ["Seen in training", "20", "9,083", "6,993", "2,090", "76.99%", "Most misses: guess_passwd (0/1,231) &amp; warezmaster (144/944)"],
        ["Never seen in training", "17", "3,750", "1,134", "2,616", "30.24%", "Stealthy types like snmpguess &amp; mailbomb missed completely"],
        ["Total attacks", "37", "12,833", "8,127", "4,706", "63.33%", "Both unseen &amp; rare known classes limit recall"],
    ]
    story.append(wrapped_table(seen_rows, [3.6 * cm, 1.2 * cm, 2.0 * cm, 1.8 * cm, 1.6 * cm, 1.7 * cm, 6.1 * cm], pad_v=3.6))
    story.append(Paragraph(
        "<b>Viva wording:</b> Do <i>not</i> say &ldquo;it detects zero-day attacks.&rdquo; Say: "
        "&ldquo;At threshold 0.50, XGBoost caught 76.99% of seen attack types and 30.24% of unseen types; lowering to 0.05 raised unseen recall to 52.00%.&rdquo;",
        s_body,
    ))
    story.append(PageBreak())

    # ================= PAGE 4: THRESHOLD, BASELINE, ANOMALY & DIAGNOSTICS =================
    story.append(Paragraph("SECTION 03  //  THRESHOLD TUNING, BASELINE &amp; ANOMALY DETECTOR", s_tag))
    story.append(Paragraph("Recall vs. False-Alarm Trade-Offs (KDDTest+)", s_h1))

    story.append(Paragraph("3.1  Threshold Comparison (Selected on Validation Data Only)", s_h2))
    t50 = thr_df[thr_df["threshold"] == 0.50].iloc[0]
    t05 = thr_df[thr_df["threshold"] == 0.05].iloc[0]
    thr_rows = [
        ["Threshold", "Val Recall", "Val False Alarm", "Test Recall", "Unseen Recall", "Test Missed", "Test False Alarms"],
        ["0.50 (default)", f"{t50['val_recall']:.2f}%", f"{t50['val_false_alarm']:.2f}%", f"{t50['test_recall']:.2f}%", "30.24%", f"{int(t50['test_missed']):,}", f"{int(t50['test_false_alarms_count']):,} ({t50['test_false_alarm']:.2f}%)"],
        ["0.05 (chosen on val)", f"{t05['val_recall']:.2f}%", f"{t05['val_false_alarm']:.2f}%", f"{t05['test_recall']:.2f}%", "52.00%", f"{int(t05['test_missed']):,}", f"{int(t05['test_false_alarms_count']):,} ({t05['test_false_alarm']:.2f}%)"],
    ]
    story.append(wrapped_table(thr_rows, [3.1 * cm, 2.2 * cm, 2.5 * cm, 2.3 * cm, 2.3 * cm, 2.2 * cm, 3.4 * cm], highlight_row=2, pad_v=3.8))
    story.append(Paragraph(
        "Rule used: highest validation recall with <b>≤ 1% validation false alarms</b> (0.01 gave 1.25% so was rejected). "
        "Moving 0.50 → 0.05 catches <b>1,090 more attacks</b> for only <b>52 extra false alarms</b>. "
        "<i>Honest caveat:</i> val false alarms were 0.39%, while test rose to 3.28% because KDDTest+ is harder.",
        s_body,
    ))

    story.append(Paragraph("3.2  Rules Baseline &amp; Isolation Forest Comparison (KDDTest+)", s_h2))
    comb_rows = [["Method", "Overall Recall", "Unseen Recall", "Precision", "False Alarms"]]
    for _, r in base_df.iterrows():
        unseen_txt = "30.24%" if "0.50" in r["method"] else ("52.00%" if "0.05" in r["method"] else "—")
        comb_rows.append([
            r["method"],
            f"{r['recall_percent']:.2f}%",
            unseen_txt,
            f"{r['precision_percent']:.2f}%",
            f"{r['false_alarm_percent']:.2f}% ({int(r['false_alarms'])})",
        ])
    for _, r in anom_df.iloc[1:].iterrows():
        comb_rows.append([
            r["method"] + " (with XGB 0.05)" if "Either" in r["method"] else r["method"],
            f"{r['recall_percent']:.2f}%",
            f"{r['unseen_recall_percent']:.2f}%",
            "—",
            f"{r['false_alarm_percent']:.2f}%",
        ])
    story.append(wrapped_table(comb_rows, [5.6 * cm, 3.0 * cm, 3.0 * cm, 2.8 * cm, 3.6 * cm], highlight_row=5, pad_v=3.6))
    story.append(Paragraph(
        "<b>Important correction:</b> The simple illustrative rules raised <i>fewer</i> false alarms than XGBoost (1.01% vs 2.75%–3.28%). "
        "Say: &ldquo;ML catches more attacks than our simple rules, at the cost of more false alarms.&rdquo;",
        s_body,
    ))

    diag_row = Table(
        [[
            Image(str(OUTPUTS_DIR / "roc_curves.png"), width=8.6 * cm, height=6.2 * cm),
            Image(str(OUTPUTS_DIR / "feature_importance.png"), width=9.0 * cm, height=5.86 * cm),
        ]],
        colWidths=[8.9 * cm, 9.1 * cm],
    )
    diag_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(diag_row)
    story.append(Paragraph("Figure 4 (left): ROC/AUC curves (all 4 models).   Figure 5 (right): Top 15 features driving detection.", s_cap))
    story.append(PageBreak())

    # ================= PAGE 5: LIMITATIONS, 5-CLASS & SOC FRONTEND =================
    story.append(Paragraph("SECTION 04  //  LIMITATIONS, BONUS 5-CLASS &amp; SOC FRONTEND", s_tag))
    story.append(Paragraph("Honest Limitations &amp; Upgraded SOC Dashboard", s_h1))

    story.append(Paragraph("4.1  5 Honest Limitations to State in Your Viva", s_h2))
    for b in [
        "<b>Unseen &amp; rare attacks:</b> At threshold 0.05, 28% of test attacks are still missed (48% of unseen types). Rare classes (R2L, U2R, guess_passwd, warezmaster) have very low recall.",
        "<b>False alarms vs. rules:</b> XGBoost raises more false alarms (2.75% at 0.50; 3.28% at 0.05) than the simple illustrative rules (1.01%).",
        "<b>Validation vs. test gap:</b> Validation false alarms (0.39%) were much lower than test false alarms (3.28%) because KDDTest+ contains harder, unfamiliar attacks.",
        "<b>Model selection note:</b> The winning model was chosen using test F1. XGBoost also leads validation accuracy (99.89%), so the winner would not change, though validation-based selection is stricter.",
        "<b>Dataset &amp; scope:</b> NSL-KDD is an older benchmark and the app scores uploaded or sample CSV files — there is no live packet capture. The hand-written rules are illustrative, not a production IDS.",
    ]:
        story.append(Paragraph("• " + b, s_bul))

    story.append(Paragraph("4.2  Bonus: 5-Class XGBoost (KDDTest+)", s_h2))
    mc_rows = [["Class / Summary", "Precision", "Recall", "F1-Score", "Support"]]
    for lbl in ["Normal", "DoS", "Probe", "R2L", "U2R", "accuracy", "macro avg", "weighted avg"]:
        r = mc_df.loc[lbl]
        mc_rows.append([
            lbl,
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1-score']:.4f}",
            "22,544" if lbl == "accuracy" else f"{int(r['support']):,}",
        ])
    story.append(wrapped_table(mc_rows, [4.2 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm, 3.6 * cm], highlight_row=6, pad_v=3.3))

    story.append(Paragraph("4.3  Upgraded Streamlit SOC Dashboard (app.py)", s_h2))
    ui_rows = [
        ["Area", "Implemented Features"],
        ["Theme &amp; Header", "Dark navy/charcoal (.streamlit/config.toml), teal accent (#00B8D9), compact header with active source, model &amp; threshold chips."],
        ["Sidebar Controls", "Grouped into Data Source (file upload + sample batch size slider disabled during upload) and Detection Settings (threshold slider + Isolation Forest toggle)."],
        ["4 KPI Cards", "Equal bordered cards showing Total flows scanned, Normal flows, Threats detected &amp; Alert rate (real data only)."],
        ["4 Plotly Charts", "Donut (normal vs. attack), Severity distribution (semantic colors), Attack categories bar, Top targeted services &amp; protocols bar."],
        ["Alerts Log", "Color-coded severity badges, probability progress bar, filters (severity, category, protocol, service), sorted by severity then probability, CSV export &amp; ATT&amp;CK tactic."],
        ["Explainability &amp; Quality", "Top-5 feature explanation ('Why was this flagged?'), loading spinners, empty states, clear upload validation errors, cached models/files, 19 passing pytest tests."],
    ]
    story.append(wrapped_table(ui_rows, [4.2 * cm, 13.8 * cm], pad_v=3.4))
    story.append(Paragraph(
        f"<b>Latest speed test ({speed.get('machine', 'Windows')}):</b> Scored <b>{speed['flows']:,}</b> flows in "
        f"<b>{speed['median_seconds']:.4f}s</b> median (<b>{speed['flows_per_second']:,} flows/sec</b>). "
        "<i>Rerun python -m src.speed_test alone before citing your final laptop figure.</i>",
        s_body,
    ))
    story.append(PageBreak())

    # ================= PAGE 6: RESOURCE MAP, COMMANDS & LINKS =================
    story.append(Paragraph("SECTION 05  //  RESOURCE MAP, COMMANDS &amp; STUDY LINKS", s_tag))
    story.append(Paragraph("All Project Files, Run Commands &amp; External References", s_h1))

    story.append(Paragraph("5.1  Project Resource Map (ml-ids-project/)", s_h2))
    map_rows = [
        ["Area", "Files", "Purpose"],
        ["Dashboard UI", "app.py, src/ui_charts.py, .streamlit/config.toml", "Dark-navy SOC dashboard, Plotly charts, sidebar &amp; theme config."],
        ["Core Pipeline", "src/config.py, eda.py, preprocess.py, train_models.py, evaluate.py", "Column map, EDA charts, leak-free split/scale, 4 models &amp; Slide-7 PNGs."],
        ["Extra Checks", "src/unseen_attacks.py, threshold_table.py, baseline_rules.py, cross_validate.py, anomaly.py, speed_test.py", "Every verification script behind the numbers in this guide."],
        ["Safety &amp; Explain", "src/validate.py, src/explain.py, src/mitre.py", "Upload validation, top-5 feature explanations &amp; ATT&amp;CK tactics."],
        ["Tests", "tests/test_model.py, tests/test_validate.py", "19 automated pytest checks for model output, rules, ATT&amp;CK &amp; uploads."],
        ["Notebooks &amp; Docs", "notebooks/01_..., 02_..., README.md, requirements.txt", "Interactive VS Code notebooks, setup guide &amp; dependencies."],
        ["Saved Outputs", "outputs/*.csv, *.png, speed_test.json, models/*", "Real benchmark tables, charts &amp; trained model artifacts."],
    ]
    story.append(wrapped_table(map_rows, [3.1 * cm, 7.6 * cm, 7.3 * cm], pad_v=3.5))

    story.append(Paragraph("5.2  Commands to Run Everything (VS Code Terminal)", s_h2))
    cmds = (
        "cd C:\\Users\\ADMIN\\.gemini\\antigravity\\scratch\\ml-ids-project<br/>"
        ".\\venv\\Scripts\\Activate.ps1<br/><br/>"
        "# Launch SOC Dashboard (http://localhost:8501)<br/>"
        "streamlit run app.py<br/><br/>"
        "# Run all tests &amp; verification checks<br/>"
        "python -m pytest tests -v<br/>"
        "python -m src.unseen_attacks<br/>"
        "python -m src.threshold_table<br/>"
        "python -m src.baseline_rules<br/>"
        "python -m src.anomaly<br/>"
        "python -m src.cross_validate<br/>"
        "python -m src.speed_test"
    )
    story.append(Paragraph(cmds, s_code))

    story.append(Paragraph("5.3  External Resources to Study &amp; Cite", s_h2))
    links_rows = [
        ["Resource", "URL"],
        ["NSL-KDD Dataset (UNB CIC official)", "https://www.unb.ca/cic/datasets/nsl.html"],
        ["Scikit-learn Documentation", "https://scikit-learn.org/stable/"],
        ["XGBoost Documentation", "https://xgboost.readthedocs.io/"],
        ["TensorFlow / Keras API Docs", "https://www.tensorflow.org/api_docs"],
        ["Streamlit Documentation", "https://docs.streamlit.io/"],
        ["Plotly Python Documentation", "https://plotly.com/python/"],
        ["MITRE ATT&amp;CK Framework", "https://attack.mitre.org/"],
        ["AiSOC (Isolation Forest + ATT&amp;CK idea; no code copied)", "https://github.com/beenuar/AiSOC"],
    ]
    story.append(wrapped_table(links_rows, [7.2 * cm, 10.8 * cm], pad_v=3.5))

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph(
        "<b>Final Reminder Before Viva:</b> Memorize your main headline numbers (<b>XGBoost 77.94% acc / 96.82% prec / 0.9647 AUC at 0.50</b>; "
        "<b>71.82% recall / 52.00% unseen / 3.28% FA at 0.05</b>; <b>73.69% recall with Isolation Forest</b>), "
        "state your limitations honestly, and replace the Slide 1 &amp; Slide 4/9 paper placeholders with papers you have read.",
        s_body,
    ))

    doc.build(story)
    print(f"[OK] Saved -> {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
