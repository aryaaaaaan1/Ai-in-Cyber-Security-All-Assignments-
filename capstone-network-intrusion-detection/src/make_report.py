"""
make_report.py
--------------
Builds report/Capstone_Report.pdf from the real outputs in results/.  All numbers are read
from results/metrics.json etc., so re-running train.py and this script keeps them consistent.

Usage:
    python src/make_report.py --name "Aryan" --roll "2401010127" \
        --program "B.Tech (CSE)" --institute "Your Institute"
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle, PageBreak)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "Capstone_Report.pdf"

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="[Your Name]")
ap.add_argument("--roll", default="[Your Roll No.]")
ap.add_argument("--program", default="[Programme / Semester]")
ap.add_argument("--institute", default="[Institute Name]")
args = ap.parse_args()

M = json.loads((RES / "metrics.json").read_text())
ds, mods, best, labels = M["dataset"], M["models"], M["best_model"], M["labels"]
cm, pc, bn = M["confusion_matrix"], M["per_class"], M["binary"]
bm = mods[best]

# confusion pairs (true -> predicted), largest first
pairs = sorted(((cm[i][j], labels[i], labels[j]) for i in range(len(labels))
                for j in range(len(labels)) if i != j and cm[i][j] > 0), reverse=True)
attack_to_normal = sum(cm[i][0] for i in range(1, len(labels)))
worst = min(labels[1:], key=lambda k: pc[k]["recall"])

ss = getSampleStyleSheet()
BLUE = colors.HexColor("#1f4e79")
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.2, leading=14.5,
                      alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=BLUE,
                    spaceBefore=14, spaceAfter=7, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=BLUE,
                    spaceBefore=9, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontSize=8.8, leading=11, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=10)
code = ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=9.6,
                      backColor=colors.HexColor("#f3f5f8"), borderPadding=5, leftIndent=4,
                      rightIndent=4, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=8.8, leading=11, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)


def P(t, s=body): return Paragraph(t, s)
def B(items): return [Paragraph(t, bullet, bulletText="-") for t in items]


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c0cc")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width, caption):
    w, h = PILImage.open(RES / name).size
    return [Image(str(RES / name), width=width, height=width * h / w), P(caption, cap)]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.8 * inch, 0.5 * inch, "Capstone Project Report - AI in Cyber Security")
    canvas.drawRightString(A4[0] - 0.8 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


S = []
# ------------------------------------------------------------------ cover
S += [Spacer(1, 1.2 * inch),
      P("CAPSTONE PROJECT REPORT", ParagraphStyle("c0", parent=body, fontSize=12, alignment=TA_CENTER,
                                                  textColor=colors.HexColor("#666666"))),
      Spacer(1, 10),
      P("Network Intrusion Detection using Machine Learning",
        ParagraphStyle("c1", parent=h1, fontSize=24, leading=30, alignment=TA_CENTER, spaceAfter=8)),
      P("Course: AI in Cyber Security", ParagraphStyle("c2", parent=body, fontSize=13, alignment=TA_CENTER)),
      Spacer(1, 0.7 * inch),
      table([["Submitted by", args.name], ["Roll number", args.roll], ["Programme", args.program],
             ["Institute", args.institute], ["Submitted to", "Course Coordinator, AI in Cyber Security"],
             ["Submission date", "30 November 2026"]], [1.7 * inch, 4.3 * inch], header=False),
      Spacer(1, 0.6 * inch),
      P("Repository: GitHub (same repository as Assignments 1-5)",
        ParagraphStyle("c3", parent=body, alignment=TA_CENTER, textColor=colors.HexColor("#555555"))),
      PageBreak()]

# --------------------------------------------------------------- abstract
S += [P("Abstract", h1),
      P("An Intrusion Detection System (IDS) watches network traffic and raises an alarm when a connection "
        "looks malicious. This project builds a machine-learning IDS that classifies each network connection "
        "into one of four classes: <b>Normal</b>, <b>DoS</b> (denial of service), <b>Probe</b> (port scanning) "
        "and <b>R2L</b> (remote-to-local, e.g. password guessing). Every connection is described by "
        f"{ds['n_features']} features modelled on the KDD Cup 99 / NSL-KDD benchmark (protocol, service, flag, "
        "byte counts, connection counts, error rates, login indicators). Four classifiers are trained on "
        f"{ds['train_size']} connections and tested on {ds['test_size']} unseen ones. The best model, "
        f"<b>{best}</b>, reaches an accuracy of <b>{bm['accuracy']:.2%}</b> and a macro F1-score of "
        f"<b>{bm['macro_f1']:.3f}</b>; treating all attacks as one group it detects <b>{bn['detection_rate']:.1%}</b> "
        f"of attacks with a false-alarm rate of <b>{bn['false_alarm_rate']:.1%}</b>. "
        "<b>Important:</b> the lab environment had no internet access, so the experiments use a synthetic "
        "dataset (Section 5), not real network traffic. The pipeline accepts a real dataset in the same format, "
        "but the reported figures must not be read as real-world performance.")]

# ------------------------------------------------------------ 1 intro
S += [P("1. Introduction and Problem Statement", h1),
      P("Networks are constantly exposed to attacks. A <b>DoS</b> attack floods a server with half-open "
        "connections until it stops responding. A <b>Probe</b> (port scan) tries many services on many hosts to "
        "find open doors. An <b>R2L</b> attack tries to gain access from a remote machine, typically by guessing "
        "passwords on services such as FTP, SSH or Telnet. Signature-based IDS tools catch known attacks but "
        "need constant rule updates; a machine-learning IDS learns the statistical behaviour of each traffic "
        "type and can flag similar connections automatically."),
      P("<b>Problem statement:</b> Given the summary features of a network connection, automatically decide "
        "whether it is normal or which type of attack it is, with high detection rate and a low false-alarm rate."),
      P("2. Objectives", h1)]
S += B(["Understand how DoS, Probe and R2L attacks differ in their network-level features.",
        "Build a multi-class classification pipeline with proper train/test split and cross-validation.",
        "Compare four classifiers using accuracy, macro precision / recall / F1 and the confusion matrix.",
        "Report the IDS-specific measures: detection rate and false-alarm rate.",
        "Analyse the errors and provide a command-line tool that classifies new connections."])

# ----------------------------------------------------- 3 proposed solution
S += [P("3. Proposed Solution", h1),
      P("Each connection record is encoded (categorical fields one-hot encoded, numeric fields kept or scaled) "
        "and passed to a classifier that outputs one of the four labels together with class probabilities.")]
flow = ["Connection record", "Encoding (one-hot + scaling)", "Stratified 80/20 split",
        "Train 4 models + 5-fold CV", f"Select best by macro F1 ({best})", "Saved model + predict.py"]
cells, widths = [], []
for i, t in enumerate(flow):
    cells.append(Paragraph(t, ParagraphStyle("f", parent=cell, alignment=TA_CENTER, fontSize=7.6, leading=9.4)))
    widths.append(0.98 * inch)
    if i < len(flow) - 1:
        cells.append(Paragraph("&gt;", ParagraphStyle("a", parent=cell, alignment=TA_CENTER, fontName="Helvetica-Bold")))
        widths.append(0.22 * inch)
ft = Table([cells], colWidths=widths)
sty = [("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
for i in range(0, len(cells), 2):
    sty += [("BOX", (i, 0), (i, 0), 0.8, BLUE), ("BACKGROUND", (i, 0), (i, 0), colors.HexColor("#eaf1f9")),
            ("TOPPADDING", (i, 0), (i, 0), 8), ("BOTTOMPADDING", (i, 0), (i, 0), 8)]
ft.setStyle(TableStyle(sty))
S += [ft, P("Figure 1: System pipeline.", cap)]

# ---------------------------------------------------------- 4 technologies
S += [P("4. Technologies Used", h1),
      table([["Component", "Technology", "Purpose"],
             ["Language", "Python 3", "All code"],
             ["ML library", "scikit-learn", "Pipelines, models, cross-validation, metrics"],
             ["Data handling", "pandas, NumPy", "Dataset generation and tables"],
             ["Visualisation", "Matplotlib", "Charts and figures"],
             ["Model storage", "joblib", "Saving / loading the trained model"],
             ["Report", "ReportLab", "Generating this PDF"],
             ["Version control", "Git / GitHub", "Submission and documentation"]],
            [1.4 * inch, 1.7 * inch, 3.7 * inch])]

# --------------------------------------------------------------- 5 dataset
cc = ds["class_counts"]
S += [P("5. Dataset", h1),
      P(f"The dataset (<font face='Courier'>data/connections.csv</font>) contains <b>{ds['total']}</b> connection "
        f"records: " + ", ".join(f"<b>{cc[c]}</b> {c}" for c in labels) + ". The classes are imbalanced, as in real IDS data."),
      P("<b>Origin and limitation.</b> The records are <b>synthetically generated</b> by "
        "<font face='Courier'>src/generate_dataset.py</font> because KDD / NSL-KDD / CICIDS could not be "
        "downloaded without internet access. Each class has a profile based on how the attack typically looks: "
        "DoS has hundreds of connections to one host with many half-open (S0) flags; Probe touches many "
        "different services and gets many rejected (REJ) connections; R2L targets ftp/ssh/telnet/smtp with failed "
        "logins; Normal traffic is mostly successful (SF) web, DNS and mail sessions. To keep the task realistic, "
        "difficulty is added deliberately: 5% of DoS, 8% of Probe and 15% of R2L records are generated to look "
        "like normal traffic (stealthy, low-and-slow attacks), and 2% of Normal records look like scanners. "
        "Even so, synthetic data is cleaner than real traffic, so the scores are optimistic."),
      *fig("01_class_distribution.png", 3.2 * inch, "Figure 2: Class distribution (imbalanced).")]

# --------------------------------------------------------- 6 features
S += [P("6. Features", h1),
      P(f"Each record has {ds['n_features']} features (3 categorical, 17 numeric) following the NSL-KDD naming.")]
S += [table([["Group", "Features", "What it reveals"],
             ["Connection basics", "duration, protocol_type, service, flag", "Type of session; S0 / REJ flags indicate half-open or refused connections"],
             ["Volume", "src_bytes, dst_bytes, wrong_fragment", "Floods carry almost no payload; fragments are used in some DoS tricks"],
             ["Traffic statistics", "count, srv_count, dst_host_count, dst_host_srv_count", "How many connections to the same host / service recently"],
             ["Error rates", "serror_rate, rerror_rate, same_srv_rate, diff_srv_rate", "SYN errors (DoS), rejects and service diversity (Probe)"],
             ["Content / login", "logged_in, failed_logins, hot, num_compromised, root_shell", "Password guessing and compromise indicators (R2L)"]],
            [1.3 * inch, 2.7 * inch, 2.8 * inch])]

# ------------------------------------------------------- 7 implementation
S += [P("7. Implementation Details", h1), P("<b>Project structure</b>"),
      Preformatted("capstone-network-intrusion-detection/\n"
                   "  data/connections.csv          labelled connection records\n"
                   "  src/generate_dataset.py       builds the synthetic dataset\n"
                   "  src/train.py                  trains, evaluates, saves model and figures\n"
                   "  src/predict.py                classifies new connections (--demo or --csv)\n"
                   "  src/make_report.py            builds this PDF from results/\n"
                   "  models/best_model.joblib      trained model (preprocessing + classifier)\n"
                   "  results/                      metrics.json, figures, error analysis\n"
                   "  report/Capstone_Report.pdf    this report", code),
      P("<b>Methodology</b>")]
S += B([f"<b>Split:</b> stratified 80/20 split (seed 42): {ds['train_size']} training and {ds['test_size']} test records; test data is never used for fitting.",
        "<b>Preprocessing:</b> one-hot encoding of protocol, service and flag; standardisation of numeric features for Logistic Regression only (tree models do not need it). Preprocessing and model live in one scikit-learn Pipeline, so there is no data leakage.",
        "<b>Models:</b> Logistic Regression, Decision Tree (max depth 10), Random Forest (200 trees) and Gradient Boosting. Class weights are balanced for the first three to handle the imbalance.",
        "<b>Validation:</b> 5-fold stratified cross-validation (macro F1) on the training portion.",
        "<b>Selection:</b> highest macro F1 on the test set; saved as <font face='Courier'>models/best_model.joblib</font>.",
        "<b>Metrics:</b> accuracy, macro precision / recall / F1, per-class report, confusion matrix, detection rate and false-alarm rate."])
S += [Preformatted(
    "model = Pipeline([('prep', prep(scale=False)),\n"
    "                  ('clf', RandomForestClassifier(n_estimators=200,\n"
    "                          class_weight='balanced', random_state=42))])\n"
    "cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='f1_macro')\n"
    "model.fit(X_tr, y_tr)\n"
    "pred = model.predict(X_te)", code)]

# ----------------------------------------------------------------- 8 results
rows = [["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "CV macro F1 (mean +/- sd)"]]
for n, r in mods.items():
    rows.append([("<b>%s</b>" % n) if n == best else n, f"{r['accuracy']:.4f}", f"{r['macro_precision']:.4f}",
                 f"{r['macro_recall']:.4f}", f"{r['macro_f1']:.4f}",
                 f"{r['cv_macro_f1_mean']:.4f} +/- {r['cv_macro_f1_std']:.4f}"])
S += [P("8. Results", h1),
      P(f"Table 1 shows the test-set results. <b>{best}</b> is best on macro F1. Cross-validation scores are close "
        "to the test scores, so the models do not appear to overfit the particular split. The differences between "
        "the top three models are under one percentage point of macro F1, so the ranking should not be over-interpreted."),
      KeepTogether([table(rows, [1.5 * inch, 0.8 * inch, 1.1 * inch, 1.0 * inch, 0.8 * inch, 1.6 * inch]),
                    P("Table 1: Performance of the four classifiers on the held-out test set.", cap)]),
      *fig("02_model_comparison.png", 4.6 * inch, "Figure 3: Macro F1-score of each model.")]

prow = [["Class", "Precision", "Recall", "F1-score", "Support"]]
for c in labels:
    prow.append([c, f"{pc[c]['precision']:.3f}", f"{pc[c]['recall']:.3f}", f"{pc[c]['f1-score']:.3f}",
                 f"{int(pc[c]['support'])}"])
S += [P(f"8.1 Per-class results ({best})", h2),
      KeepTogether([table(prow, [1.4 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.0 * inch]),
                    P("Table 2: Precision, recall and F1 for each traffic class.", cap)]),
      P(f"Treating all three attack types as one group, the IDS detected <b>{bn['TP']}</b> of {bn['TP'] + bn['FN']} "
        f"attacks (detection rate <b>{bn['detection_rate']:.1%}</b>) and raised <b>{bn['FP']}</b> false alarms on "
        f"{bn['FP'] + bn['TN']} normal connections (false-alarm rate <b>{bn['false_alarm_rate']:.1%}</b>).")]

two = Table([[Image(str(RES / "03_confusion_matrix.png"), width=3.1 * inch, height=3.1 * inch * 4.0 / 4.6),
              Image(str(RES / "04_feature_importance.png"), width=3.5 * inch, height=3.5 * inch * 4.0 / 5.8)]],
            colWidths=[3.2 * inch, 3.6 * inch])
two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
imp = pd.read_csv(RES / "feature_importance_top12.csv", index_col=0).iloc[:, 0]
S += [P("8.2 Confusion matrix and feature importance", h2),
      KeepTogether([two, P("Figure 4 (left): confusion matrix. Figure 5 (right): the 12 most important features.", cap)]),
      P(f"The most influential features were <b>{imp.index[0]}</b>, <b>{imp.index[1]}</b> and <b>{imp.index[2]}</b>. "
        "These rankings reflect how the synthetic classes were generated and would differ on real traffic.")]

sample = (RES / "sample_predictions.txt").read_text().strip()
S += [P("8.3 Console output of the working system", h2),
      P("The command <font face='Courier'>python src/predict.py --demo</font> classifies four hand-made connections:"),
      Preformatted(sample, code),
      P("Figure 6: Output of predict.py. Normal browsing, a SYN-flood style burst, a port scan and SSH password "
        "guessing are each assigned to the expected class.", cap)]

# -------------------------------------------------------------- 9 errors
S += [P("9. Error Analysis", h1),
      P(f"The model misclassified {M['misclassified_count']} of {ds['test_size']} test records. The most frequent confusions were:")]
S += B([f"<b>{t} predicted as {p}:</b> {n} records" for n, t, p in pairs[:3]])
S += [P(f"Overall, {attack_to_normal} of the {bn['TP'] + bn['FN']} attacks were missed because they were labelled "
        f"<i>Normal</i>; {worst} had the lowest recall ({pc[worst]['recall']:.1%}). This is expected from how the "
        "dataset was built: a share of attack records deliberately looks like normal traffic, and such stealthy "
        "attacks are also the hardest case for real IDS products. Conversely, a few normal records that resemble "
        "scanners were flagged as Probe. In practice the trade-off between missed attacks and false alarms is "
        "tuned with the decision threshold or class weights.")]

# ------------------------------------------------------ 10 limitations
S += [P("10. Limitations and Future Work", h1)]
S += B(["<b>Synthetic data:</b> the main limitation; results on NSL-KDD, CICIDS2017 or live traffic will differ and must be re-measured.",
        "<b>Connection-level features only:</b> no packet payloads, no temporal sequence modelling, no encrypted-traffic handling.",
        "<b>Four classes:</b> real networks have many more attack families (botnets, web attacks, zero-days) and benign drift.",
        "<b>Static model:</b> traffic patterns change, so the model needs periodic retraining; an adaptive attacker can also try to evade it.",
        "<b>Future work:</b> train on a real benchmark, add sequence / deep models (LSTM, autoencoder for anomaly detection), real-time capture with a packet-capture library, and explainability (SHAP)."])

S += [P("11. Conclusion", h1),
      P(f"This project delivers an end-to-end machine-learning IDS: a feature set modelled on NSL-KDD, a comparison of "
        f"four classifiers with cross-validation, per-class and IDS-specific evaluation, error analysis and a "
        f"command-line tool. The {best} achieved {bm['accuracy']:.2%} accuracy, macro F1 of {bm['macro_f1']:.3f}, "
        f"a detection rate of {bn['detection_rate']:.1%} and a false-alarm rate of {bn['false_alarm_rate']:.1%} on the "
        "synthetic test set. The limitations above make clear that validation on real traffic is the necessary next step.")]

S += [P("References", h1)]
S += B(["M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani, <i>A Detailed Analysis of the KDD CUP 99 Data Set</i>, IEEE CISDA, 2009.",
        "R. Sommer, V. Paxson, <i>Outside the Closed World: On Using Machine Learning for Network Intrusion Detection</i>, IEEE Symposium on Security and Privacy, 2010.",
        "L. Breiman, <i>Random Forests</i>, Machine Learning, 45(1), 5-32, 2001.",
        "F. Pedregosa et al., <i>Scikit-learn: Machine Learning in Python</i>, Journal of Machine Learning Research, 12, 2825-2830, 2011."])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="Capstone Project Report - Network Intrusion Detection", author=args.name)
doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Wrote", OUT)
