"""Build the 10-minute presentation (PowerPoint) and the experiment log document (Word and PDF)
from the files in results/. Usage: python report/build_slides_and_log.py
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Cm as DCm, Pt as DPt, RGBColor as DRGB
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, REP = ROOT / "results", ROOT / "results" / "figures", ROOT / "report"
eda = json.loads((RES / "eda_summary.json").read_text())
best = json.loads((RES / "best_params.json").read_text())
final = pd.read_csv(RES / "final_test_results.csv").set_index("model")
tuning = pd.read_csv(RES / "tuning_results.csv")
rq1 = pd.read_csv(RES / "rq1_summary.csv")
rq2 = pd.read_csv(RES / "rq2_summary.csv").set_index(["model", "strategy"])
tests = pd.read_csv(RES / "rq2_paired_tests.csv").set_index(["model", "strategy", "metric"])
log = pd.read_csv(RES / "experiment_log.csv")
LR, RF, ANN = M = ["Logistic Regression", "Random Forest", "ANN"]
r1 = lambda m, f, c: float(rq1[(rq1.model == m) & (rq1.train_fraction == f)][c].iloc[0])
r2 = lambda m, s, c: float(rq2.loc[(m, s), c])
NAVY, GREY, WHITE, ACCENT = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x60, 0x70), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xC7, 0x7A, 0x00)

# =========================================================================== slides
prs = Presentation()
prs.slide_width, prs.slide_height = Cm(33.867), Cm(19.05)
BLANK = prs.slide_layouts[6]
W = 33.867


def text(slide, x, y, w, h, lines, size=18, colour=GREY, bold=False, bullet=False, gap=6):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lead, rest = line if isinstance(line, tuple) else (None, line)
        if bullet:
            r0 = p.add_run(); r0.text = "•  "; r0.font.size = Pt(size); r0.font.color.rgb = ACCENT; r0.font.bold = True
        if lead:
            r = p.add_run(); r.text = lead + " "; r.font.bold = True; r.font.size = Pt(size); r.font.color.rgb = NAVY; r.font.name = "Calibri"
        r = p.add_run(); r.text = rest; r.font.size = Pt(size); r.font.color.rgb = colour; r.font.bold = bold; r.font.name = "Calibri"
        p.space_after = Pt(gap)
    return box


def slide(title, number):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Cm(2.3))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, 1.2, 0.45, W - 4, 1.5, title, size=26, colour=WHITE, bold=True)
    text(s, W - 2.6, 18.0, 2, 0.8, str(number), size=11)
    text(s, 1.2, 18.0, 20, 0.8, "SIS 6117 Machine Learning | Group assignment | Online purchase intention", size=11)
    return s


def picture(s, name, x, y, w=None, h=None):
    s.shapes.add_picture(str(FIG / name), Cm(x), Cm(y), width=Cm(w) if w else None, height=Cm(h) if h else None)


def table(s, x, y, w, head, rows, size=13, col_w=None):
    shape = s.shapes.add_table(len(rows) + 1, len(head), Cm(x), Cm(y), Cm(w), Cm(0.9 * (len(rows) + 1)))
    t = shape.table
    for j, hd in enumerate(head):
        c = t.cell(0, j); c.text = str(hd); c.fill.solid(); c.fill.fore_color.rgb = NAVY
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, WHITE
        if col_w:
            t.columns[j].width = Cm(col_w[j])
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v); c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF7) if i % 2 == 0 else WHITE
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.color.rgb, r.font.bold = Pt(size), RGBColor(0x16, 0x20, 0x2E), j == 0
    return t


# 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 2, 4.2, W - 4, 5, "Predicting online purchase intention", size=44, colour=WHITE, bold=True)
text(s, 2, 7.6, W - 4, 3, "A comparative and experimental evaluation of Logistic Regression, Random Forest and a feedforward neural network", size=22, colour=RGBColor(0xD6, 0xE0, 0xEC))
text(s, 2, 12.6, W - 4, 3, ["Group [number]: Abdurrahman, Mishal, Sooklal, Luqman Thuposee", "SIS 6117 Machine Learning | MSc Artificial Intelligence | University of Mauritius | December 2026"], size=16, colour=RGBColor(0xD6, 0xE0, 0xEC))

# 2 problem and dataset
s = slide("Problem and dataset", 2)
text(s, 1.2, 3.0, 18.5, 12, [
    ("Task.", "Predict whether an online shopping session ends in a purchase (binary classification)."),
    ("Why it matters.", "A missed buyer is a lost sale; a wrongly targeted visitor is a wasted incentive. Precision and recall both count."),
    ("Data.", f"Online Shoppers Purchasing Intention, UCI repository (Sakar and Kastro, 2018): {eda['rows_raw']:,} sessions, 17 features, one year, one retailer."),
    ("Features.", "Pages visited and time spent by page type, bounce and exit rates, page value, month, visitor type, browser, region, traffic source."),
    ("Why this dataset.", "Public and traceable, meets the size requirements, not used in the practicals, imbalanced and mixed-type, which makes both research questions testable."),
], size=17, bullet=True, gap=10)
picture(s, "eda_class_balance.png", 20.6, 3.4, w=12)

# 3 EDA
s = slide("What the exploratory analysis told us", 3)
picture(s, "eda_distributions.png", 1.0, 2.9, w=19.5)
picture(s, "eda_correlation.png", 21.2, 2.7, w=11.6)
text(s, 1.2, 12.0, 19.5, 6, [
    f"No missing values; {eda['duplicates_removed']} duplicate rows removed, leaving {eda['rows_clean']:,} sessions ({100 * eda['positive_rate']:.1f}% purchases).",
    "Counts, durations and page value are heavily right-skewed: log1p transform instead of deleting long sessions.",
    "PageValues is the strongest signal; several feature pairs are redundant.",
    "Accuracy is misleading here (84% by always predicting no purchase): we select on F1 and report PR AUC.",
], size=15, bullet=True, gap=6)

# 4 method
s = slide("Experimental protocol", 4)
steps = [("Clean", "drop duplicates"), ("Split", "70 / 15 / 15, stratified, fixed seed"), ("Preprocess", "fit on training part only: log1p, scaling, one-hot"), ("Tune", "validation F1 over a grid"), ("Experiments", "RQ1 and RQ2 on development data, 5 repeats"), ("Test", "used once, at the end")]
bw = (W - 2.4 - 5 * 0.5) / 6
for i, (a, b) in enumerate(steps):
    x = 1.2 + i * (bw + 0.5)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(3.4), Cm(bw), Cm(3.6)); box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF7); box.line.color.rgb = NAVY
    text(s, x + 0.2, 3.6, bw - 0.4, 1, a, size=17, colour=NAVY, bold=True)
    text(s, x + 0.2, 4.7, bw - 0.4, 2.2, b, size=12.5)
text(s, 1.2, 8.0, W - 2.4, 9, [
    ("Leakage control.", "Every fit goes through one function that fits scalers, encoders and any oversampling on the training portion only."),
    ("Same inputs for all models.", "64 columns after encoding; identical splits and metrics for the three models."),
    ("Metrics.", "Precision, recall and F1 on the purchase class at threshold 0.5; ROC AUC and PR AUC."),
    ("Traceability.", f"{len(log)} dated trials in the experiment log, stored as CSV and in PostgreSQL."),
], size=17, bullet=True, gap=10)

# 5 models and tuning
s = slide("Three models and their tuning", 5)
h = best[ANN]["hidden"]
table(s, 1.2, 3.0, W - 2.4, ["Model", "Why", "Hyperparameters searched", "Selected", "Validation F1 range"], [
    [LR, "Linear, interpretable baseline", "C, penalty (8 configurations)", f"C = {best[LR]['C']:g}, {best[LR]['penalty'].upper()}", f"{tuning[tuning.model == LR].f1.min():.3f} to {tuning[tuning.model == LR].f1.max():.3f}"],
    [RF, "Non-linear, robust on tabular data", "trees, depth, leaf size (12)", f"{best[RF]['n_estimators']} trees, unlimited depth, leaf >= {best[RF]['min_samples_leaf']}", f"{tuning[tuning.model == RF].f1.min():.3f} to {tuning[tuning.model == RF].f1.max():.3f}"],
    ["ANN (Keras)", "Learns feature interactions", "layers, dropout, learning rate (12)", f"({h[0]}, {h[1]}) ReLU, dropout {best[ANN]['dropout']}, lr {best[ANN]['learning_rate']}", f"{tuning[tuning.model == ANN].f1.min():.3f} to {tuning[tuning.model == ANN].f1.max():.3f}"],
], size=13, col_w=[5.0, 6.6, 7.0, 8.2, 4.667])
picture(s, "tuning_validation_f1.png", 1.2, 7.6, w=20.5)
text(s, 22.4, 7.8, 10.4, 9, [
    ("ANN.", "ReLU hidden layers, sigmoid output, binary cross-entropy, Adam, dropout and early stopping."),
    ("Insensitive.", "Logistic Regression barely reacts to C or penalty."),
    ("Failed attempt.", "Random Forests limited to depth 6: precision about 0.87 but recall near 0.2."),
], size=14, bullet=True, gap=8)

# 6 final results
s = slide("Final evaluation on the untouched test set", 6)
table(s, 1.2, 3.0, W - 2.4, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "Fit time (s)"],
      [[m] + [f"{final.loc[m, c]:.3f}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")] + [f"{final.fit_seconds[m]:.2f}"] for m in M], size=14, col_w=[7.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.667])
picture(s, "final_confusion_matrices.png", 1.0, 7.4, w=18.5)
picture(s, "final_roc_pr.png", 19.9, 7.3, w=13.2)
text(s, 1.2, 13.9, 31, 4, [
    f"F1 differs by only {final.f1.max() - final.f1.min():.3f} between models, less than the spread between repeated splits (about 0.02): no clear winner on F1.",
    f"Random Forest: most precise and best at ranking (PR AUC {final.pr_auc[RF]:.3f}). ANN: highest recall. Logistic Regression: close behind and the simplest.",
], size=15, bullet=True, gap=6)

# 7 RQ1
s = slide("RQ1: how much training data does each model need?", 7)
picture(s, "rq1_learning_curves.png", 1.0, 2.8, w=22)
lo, hi = rq1.train_fraction.min(), rq1.train_fraction.max()
text(s, 23.6, 3.0, 9.4, 14, [
    ("Design.", "6 training sizes, 5 repeats, 3 models = 90 fits; hyperparameters fixed."),
    (LR + ".", f"Flat: F1 {r1(LR, lo, 'f1_mean'):.3f} with {r1(LR, lo, 'n_train'):.0f} sessions, {r1(LR, hi, 'f1_mean'):.3f} with all."),
    (RF + ".", f"Most data-hungry: {r1(RF, lo, 'f1_mean'):.3f} to {r1(RF, hi, 'f1_mean'):.3f}, still rising."),
    ("ANN.", f"Gains up to about 2,000 sessions ({r1(ANN, 0.25, 'f1_mean'):.3f}), then flat; unstable when data are scarce."),
    ("Cost.", "ANN slowest (3 to 5 s); all are cheap on this dataset."),
], size=14, bullet=True, gap=9)
text(s, 1.2, 11.4, 22, 6, [("Answer.", "With little labelled data use Logistic Regression. The ANN leads from about 2,000 sessions. The Random Forest needs the full data and is the model most likely to improve with more.")], size=16, gap=6)

# 8 RQ2
s = slide("RQ2: which class-imbalance treatment works best?", 8)
picture(s, "rq2_imbalance.png", 1.0, 2.8, w=22)
pv = lambda m, st: float(tests.loc[(m, st, "f1"), "p_value"])
text(s, 23.6, 3.0, 9.4, 14, [
    ("Design.", "4 treatments, 5 repeats, 3 models = 60 fits; treatment applied to the training part only; paired t-tests."),
    ("All models.", "Recall up by 17 to 28 points, precision down by 16 to 22."),
    (RF + ".", f"F1 {r2(RF, 'none', 'f1_mean'):.3f} to {r2(RF, 'class_weight', 'f1_mean'):.3f} with class weights (p = {pv(RF, 'class_weight'):.3f})."),
    (LR + ".", f"F1 {r2(LR, 'none', 'f1_mean'):.3f} to {r2(LR, 'class_weight', 'f1_mean'):.3f} (p = {pv(LR, 'class_weight'):.3f})."),
    ("ANN.", f"No change in F1 (p = {pv(ANN, 'class_weight'):.2f}); recall {r2(ANN, 'none', 'recall_mean'):.2f} to {r2(ANN, 'class_weight', 'recall_mean'):.2f}."),
], size=14, bullet=True, gap=9)
text(s, 1.2, 10.6, 22, 7, [("Answer.", "Treatments move the operating point; they do not improve ranking (PR AUC never rises). Class weights are enough: SMOTE was never clearly better and is more complex.")], size=16, gap=6)

# 9 discussion
s = slide("Critical discussion and limitations", 9)
table(s, 1.2, 3.0, W - 2.4, ["Criterion", LR, RF, "ANN"], [
    ["Test F1 / PR AUC", f"{final.f1[LR]:.3f} / {final.pr_auc[LR]:.3f}", f"{final.f1[RF]:.3f} / {final.pr_auc[RF]:.3f}", f"{final.f1[ANN]:.3f} / {final.pr_auc[ANN]:.3f}"],
    ["Data needed", "Very little", "Most", "Moderate"],
    ["Gain from imbalance treatment", "Small, significant", "Largest", "None in F1"],
    ["Hyperparameter sensitivity", "Low", "High (depth)", "Moderate"],
    ["Interpretability", "Coefficients", "Importances", "Low"],
], size=14)
text(s, 1.2, 9.2, W - 2.4, 9, [
    ("Recommendation.", "Random Forest with class weights: best ranking, best F1 once imbalance is handled, cheap to train."),
    ("Single test split.", "Differences between models on the test set are within noise; the repeated experiments are more reliable."),
    ("Threshold fixed at 0.5.", "Tuning the threshold may match the imbalance treatments and should be compared."),
    ("PageValues dominates.", "It is only known late in a session, so early prediction would be harder than reported."),
    ("One retailer, one year, random split.", "Seasonal drift and transfer to other shops are untested."),
], size=16, bullet=True, gap=8)

# 10 conclusions
s = slide("Conclusions and demonstration", 10)
text(s, 1.2, 3.2, 19, 13, [
    "Under one leakage-free protocol the three models reach a similar F1 of about 0.66 on unseen sessions.",
    "Training-set size matters least for Logistic Regression and most for the Random Forest.",
    "Imbalance treatments trade precision for recall; simple class weights are sufficient.",
    "The neural network did not beat a well-configured Random Forest on this tabular task.",
    "Next steps: threshold tuning, a time-based split, gradient-boosted trees.",
], size=18, bullet=True, gap=12)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(21.2), Cm(3.3), Cm(11.4), Cm(11.2)); box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF7); box.line.color.rgb = NAVY
text(s, 21.7, 3.6, 10.4, 10.6, [
    ("Deliverables", ""),
    "Technical report (PDF)",
    "Executed notebook and source code",
    f"Experiment log: {len(log)} dated trials",
    "Web application with live predictions, backed by PostgreSQL",
    "11 browser tests (Playwright)",
    ("Demo", "https://purchase-intention-study.onrender.com"),
], size=15, gap=8)
pass  # the presentation is built by report/build_slides.py


# =========================================================================== experiment log document
doc = Document()
sec = doc.sections[0]; sec.left_margin = sec.right_margin = DCm(2.2); sec.top_margin = sec.bottom_margin = DCm(2)
doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", DPt(10.5)
for lvl in (1, 2):
    doc.styles[f"Heading {lvl}"].font.color.rgb = DRGB(0x1F, 0x3A, 0x5F); doc.styles[f"Heading {lvl}"].font.name = "Calibri"


def dtable(head, rows, size=8.5):
    t = doc.add_table(rows=1, cols=len(head)); t.style = "Light Grid Accent 1"
    for i, hd in enumerate(head):
        t.rows[0].cells[i].text = str(hd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = DPt(0)
                for r in p.runs:
                    r.font.size = DPt(size)
    doc.add_paragraph()


doc.add_heading("Experiment log", 0)
doc.add_paragraph("SIS 6117 Machine Learning, group assignment: predicting online purchase intention. Group [number].")
doc.add_paragraph(f"This document summarises the machine-readable log results/experiment_log.csv, which holds one row per model fit: {len(log)} trials recorded between {log.timestamp.min().replace('T', ' ')} and {log.timestamp.max().replace('T', ' ')}. Each row stores the timestamp, stage, model, imbalance treatment, seed, training fraction, training-set size, hyperparameters, all metrics, the confusion-matrix counts and the fit time. The log is written automatically by the function log_trial in src/mlcore.py at the moment each fit finishes.")
doc.add_heading("1. Trials by stage", 1)
counts = log.groupby(["stage", "model"]).size().unstack(fill_value=0)
span = log.groupby("stage").timestamp.agg(["min", "max"])
dtable(["Stage", *counts.columns, "First trial", "Last trial"], [[st, *counts.loc[st].tolist(), span.loc[st, "min"][11:], span.loc[st, "max"][11:]] for st in ["tuning", "tuning-selected", "final-test", "RQ1", "RQ2"]], size=9.5)
doc.add_heading("2. Runs, unsuccessful attempts and decisions", 1)
arch = RES / "archive"
smoke = pd.read_csv(arch / "smoke_test_experiment_log.csv") if (arch / "smoke_test_experiment_log.csv").exists() else None
run1 = pd.read_csv(arch / "run1_experiment_log.csv") if (arch / "run1_experiment_log.csv").exists() else None
shallow = tuning[(tuning.model == RF) & tuning.params.str.contains('"max_depth": 6')]
items = [
    ("Smoke test with reduced grids" + (f" ({len(smoke)} trials, {smoke.timestamp.min().replace('T', ' ')})" if smoke is not None else "") + ".",
     "The pipeline was first run with two configurations per model, two training fractions and two repeats to check that every stage ran end to end. Decision: results from this run are not reported; the log is kept in results/archive."),
    ("First full run" + (f" ({len(run1)} trials, started {run1.timestamp.min().replace('T', ' ')})" if run1 is not None else "") + ": log format defect.",
     "The browser tests of the web application failed while loading the log. Cause: RQ1 rows carried an extra training-fraction column and selection rows carried fewer metrics, so the CSV rows had different widths and the last notebook cell could not read the file. Decision: the logger was changed to write a fixed set of columns, the first-run log was re-laid out without changing any value and archived, and the whole study was run again from a clean state. The second run reproduced the first run's metrics because all seeds are fixed."),
    ("Third run after restructuring the code into six notebooks.",
     "The single notebook was split into six numbered notebooks (exploration, preprocessing, training, RQ1, RQ2, final evaluation) so that each stage can be run and inspected separately, and the final test evaluation was moved to the last notebook. Each stage now replaces its own earlier rows in the log when it is re-run. The study was executed again; the trials listed in this document are from that run. The second-run log is kept in results/archive."),
    ("Random Forest limited to depth 6 (tuning).",
     f"Four configurations with max_depth = 6 reached validation precision of about {shallow.precision.mean():.2f} but recall between {shallow.recall.min():.2f} and {shallow.recall.max():.2f} (F1 {shallow.f1.min():.3f} to {shallow.f1.max():.3f}). Shallow trees on imbalanced data rarely vote for the minority class. Decision: rejected by the selection rule; the observation motivated research question 2."),
    ("Logistic Regression: regularisation had almost no effect (tuning).",
     f"Validation F1 stayed between {tuning[tuning.model == LR].f1.min():.3f} and {tuning[tuning.model == LR].f1.max():.3f} across C from 0.01 to 10 and both penalties. Decision: keep the best configuration; conclude that the model is limited by its linear form, not by regularisation."),
    ("ANN: imbalance treatments did not raise F1 (RQ2).",
     f"Expected an improvement as for the other models. Observed F1 of {r2(ANN, 'none', 'f1_mean'):.3f} without treatment and {r2(ANN, 'class_weight', 'f1_mean'):.3f}, {r2(ANN, 'random_oversampling', 'f1_mean'):.3f} and {r2(ANN, 'smote', 'f1_mean'):.3f} with class weights, random oversampling and SMOTE; PR AUC fell with both oversampling methods. Decision: report as an unexpected outcome and interpret through the unchanged ranking quality."),
    ("SMOTE on one-hot encoded columns (RQ2).",
     "SMOTE was applied after preprocessing, so synthetic rows contain fractional category values. Decision: keep the result, state the limitation in the report and name SMOTE-NC as the appropriate alternative."),
    ("Evaluation data for the research questions.",
     "Decision taken before running RQ1 and RQ2: use repeated 80/20 splits of the development data (training plus validation) so that the test set is used only once, for the final comparison."),
]
for a, b in items:
    p = doc.add_paragraph(style="List Number")
    p.add_run(a + " ").bold = True
    p.add_run(b)
doc.add_heading("3. Hyperparameter trials (validation set)", 1)
tl = log[log.stage == "tuning"]
dtable(["Time", "Model", "Parameters", "Precision", "Recall", "F1", "PR AUC", "Fit (s)"],
       [[r.timestamp[11:], r.model, r.params.replace('"', ""), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.pr_auc:.3f}", f"{r.fit_seconds:.2f}"] for r in tl.itertuples()], size=8)
doc.add_heading("4. Final evaluation (test set, used once)", 1)
ft = log[log.stage == "final-test"]
dtable(["Time", "Model", "Parameters", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "TP", "FP", "FN", "TN"],
       [[r.timestamp[11:], r.model, r.params.replace('"', ""), f"{r.accuracy:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.roc_auc:.3f}", f"{r.pr_auc:.3f}", int(r.tp), int(r.fp), int(r.fn), int(r.tn)] for r in ft.itertuples()], size=8)
doc.add_heading("5. RQ1 trials (training-set size)", 1)
q = log[log.stage == "RQ1"]
dtable(["Time", "Model", "Seed", "Fraction", "Train n", "Precision", "Recall", "F1", "PR AUC", "Fit (s)"],
       [[r.timestamp[11:], r.model, r.seed, f"{r.train_fraction:g}", int(r.n_train), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.pr_auc:.3f}", f"{r.fit_seconds:.2f}"] for r in q.itertuples()], size=8)
doc.add_heading("6. RQ2 trials (class-imbalance treatment)", 1)
q = log[log.stage == "RQ2"]
dtable(["Time", "Model", "Seed", "Treatment", "Train n", "Precision", "Recall", "F1", "PR AUC", "Fit (s)"],
       [[r.timestamp[11:], r.model, r.seed, r.strategy.replace("_", " "), int(r.n_train), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.pr_auc:.3f}", f"{r.fit_seconds:.2f}"] for r in q.itertuples()], size=8)
out = REP / "Experiment_Log.docx"
doc.save(out)
print("saved", out)
try:
    from docx2pdf import convert
    convert(str(out), str(out.with_suffix(".pdf")))
    convert(str(REP / "ML_Group_Assignment_Slides.pptx")) if False else None
    print("saved", out.with_suffix(".pdf"))
except Exception as exc:
    print("PDF conversion failed:", exc)
