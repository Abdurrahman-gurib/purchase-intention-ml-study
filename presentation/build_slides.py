"""Build the 10-minute presentation from the files in results/.

Layout: white slides, brand mark and course details in the header, navy title with a
grey subtitle, hairline rules, a "Key point" line and a footer with the slide number.
Usage: python presentation/build_slides.py
"""
import json
from pathlib import Path

import pandas as pd
import qrcode
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, REP = ROOT / "results", ROOT / "results" / "figures", ROOT / "presentation"
URL = "https://purchase-intention-study.onrender.com"
BRAND = "Purchase Intent Study"
GROUP = "Group [number]"
MEMBERS = ["Abdurrahman", "Mishal", "Sooklal", "Luqman Thuposee"]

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
pv = lambda m, s: float(tests.loc[(m, s, "f1"), "p_value"])
tr = lambda m: tuning[tuning.model == m].f1

NAVY, TITLE, INK, MUTED = RGBColor(0x0F, 0x1B, 0x2D), RGBColor(0x21, 0x3C, 0x59), RGBColor(0x1F, 0x2A, 0x37), RGBColor(0x5C, 0x69, 0x75)
ACCENT, LINE, WHITE = RGBColor(0x24, 0x57, 0xD6), RGBColor(0xD9, 0xDE, 0xE5), RGBColor(0xFF, 0xFF, 0xFF)
W, H, MX = 33.867, 19.05, 1.4

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(W), Cm(H)
BLANK = prs.slide_layouts[6]
state = {"n": 0}


def text(s, x, y, w, h, parts, size=14, colour=INK, bold=False, align=None, gap=4, line=None):
    """parts: a string, or a list of paragraphs; a paragraph is a string or a list of (text, colour, bold) runs."""
    box = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, par in enumerate([parts] if isinstance(parts, str) else parts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for run in ([(par, colour, bold)] if isinstance(par, str) else par):
            r = p.add_run()
            r.text, r.font.size, r.font.name = run[0], Pt(size), "Calibri"
            r.font.color.rgb, r.font.bold = run[1] or colour, run[2]
        p.space_after = Pt(gap)
        if align:
            p.alignment = align
        if line:
            p.line_spacing = line
    return box


def flat(shape):
    try:
        shape.shadow.inherit = False
    except Exception:
        pass
    return shape


def rule(s, x, y, w, colour=LINE, weight=0.75):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x), Cm(y), Cm(x + w), Cm(y))
    c.line.color.rgb, c.line.width = colour, Pt(weight)
    flat(c)


def mark(s, x, y, size):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(y), Cm(size), Cm(size))
    box.adjustments[0] = 0.22
    box.fill.solid(); box.fill.fore_color.rgb = ACCENT; box.line.fill.background(); flat(box)
    for i, h in enumerate((0.34, 0.6, 0.24)):
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x + size * (0.24 + i * 0.21)), Cm(y + size * (0.78 - h)), Cm(size * 0.1), Cm(size * h))
        b.fill.solid(); b.fill.fore_color.rgb = WHITE; b.line.fill.background(); flat(b)


def slide(title, subtitle, presenter=None, key=None):
    state["n"] += 1
    s = prs.slides.add_slide(BLANK)
    mark(s, MX, 0.75, 0.85)
    text(s, MX + 1.1, 0.9, 12, 0.7, BRAND, size=12, colour=NAVY, bold=True)
    text(s, W - MX - 16, 0.95, 16, 0.6, f"University of Mauritius  |  SIS 6117  |  {GROUP}  |  Group assignment", size=9, colour=MUTED, align=PP_ALIGN.RIGHT)
    text(s, MX, 2.0, W - 2 * MX, 1.4, title, size=28, colour=TITLE, bold=True)
    text(s, MX, 3.45, W - 2 * MX, 0.8, subtitle, size=13.5, colour=MUTED)
    if key:
        text(s, MX, 16.75, W - 2 * MX, 0.9, [[("Key point   ", ACCENT, True), (key, NAVY, True)]], size=13)
    rule(s, MX, 17.85, W - 2 * MX)
    text(s, MX, 18.05, 18, 0.5, f"{BRAND}  |  academic project using the public UCI Online Shoppers dataset", size=8, colour=MUTED)
    text(s, W - MX - 12.2, 18.05, 11, 0.5, f"Presented by {presenter}" if presenter else "", size=8, colour=MUTED, align=PP_ALIGN.RIGHT)
    text(s, W - MX - 1.0, 18.05, 1.0, 0.5, f"{state['n']:02d}", size=8, colour=NAVY, bold=True, align=PP_ALIGN.RIGHT)
    return s


def label(s, x, y, t, w=12):
    text(s, x, y, w, 0.6, t, size=11, colour=ACCENT, bold=True)


def grid(s, x, y, widths, head, rows, row_h=1.05, size=12.5, first_accent=False):
    """Table drawn with hairlines only, like the reference deck."""
    total = sum(widths)
    cx = x
    for w, h in zip(widths, head):
        text(s, cx, y, w - 0.3, 0.5, h, size=9.5, colour=MUTED, bold=True)
        cx += w
    rule(s, x, y + 0.62, total, colour=RGBColor(0xB8, 0xC0, 0xCC))
    yy = y + 0.8
    for row in rows:
        cx = x
        for j, (w, v) in enumerate(zip(widths, row)):
            col = (ACCENT if first_accent else TITLE) if j == 0 else INK
            text(s, cx, yy, w - 0.3, row_h - 0.2, str(v), size=size, colour=col, bold=j == 0)
            cx += w
        yy += row_h
        rule(s, x, yy - 0.12, total)
    return yy


def picture(s, name, x, y, w=None, h=None, caption=None, n=None):
    pic = s.shapes.add_picture(str(FIG / name), Cm(x), Cm(y), width=Cm(w) if w else None, height=Cm(h) if h else None)
    pic.line.color.rgb, pic.line.width = LINE, Pt(0.75)
    if caption:
        text(s, x, y + pic.height / 360000 + 0.15, pic.width / 360000, 0.9, [[(f"Figure {n}. ", INK, True), (caption, MUTED, False)]], size=8.5)
    return pic


def big_number(s, x, y, value, caption, w=8, nw=None):
    nw = nw or (1.3 + 0.42 * len(value))
    text(s, x, y, nw, 1.0, value, size=20, colour=TITLE, bold=True)
    text(s, x + nw + 0.2, y + 0.22, w - nw - 0.2, 1.0, caption, size=11, colour=INK)


# --------------------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK)
text(s, MX, 0.9, 14, 0.6, "University of Mauritius", size=11, colour=NAVY, bold=True)
text(s, MX, 1.6, 16, 0.6, "MSc Artificial Intelligence  |  SIS 6117 Machine Learning", size=9.5, colour=MUTED)
text(s, W - MX - 10, 0.9, 10, 0.6, GROUP, size=11, colour=NAVY, bold=True, align=PP_ALIGN.RIGHT)
text(s, W - MX - 10, 1.6, 10, 0.6, "Group assignment presentation", size=9.5, colour=MUTED, align=PP_ALIGN.RIGHT)
mark(s, MX, 4.5, 2.0)
text(s, MX, 7.3, W - 2 * MX, 2.4, BRAND, size=54, colour=NAVY, bold=True)
text(s, MX, 9.9, 26, 1.8, "A comparative and experimental evaluation of Logistic Regression, Random Forest and a feedforward neural network for predicting online purchase intention", size=18, colour=MUTED, line=1.1)
rule(s, MX, 12.9, W - 2 * MX)
text(s, MX, 13.4, 8, 0.5, "Presented by", size=9.5, colour=INK, bold=True)
text(s, MX, 14.2, 9, 3, MEMBERS[:2], size=12.5, colour=INK, gap=6)
text(s, MX + 9.4, 14.2, 9, 3, MEMBERS[2:], size=12.5, colour=INK, gap=6)
text(s, MX + 20.4, 13.4, 8, 0.5, "Scope", size=9.5, colour=INK, bold=True)
text(s, MX + 20.4, 14.2, 10, 3, [f"{eda['rows_raw']:,} real shopping sessions (UCI)", "Three models, two research questions", "Deployed web application with PostgreSQL"], size=12.5, colour=INK, gap=6)
state["n"] = 0

# --------------------------------------------------------------------------- 2 problem and data
s = slide("Which shopping sessions end in a purchase?", "The prediction task, the dataset we chose and what the exploratory analysis told us", MEMBERS[0],
          key=f"Only {100 * eda['positive_rate']:.1f}% of sessions end in a purchase, so accuracy is misleading and we select models on F1.")
text(s, MX, 4.7, 16.2, 2, "A shop that can estimate the chance of a purchase can direct offers to undecided visitors. A missed buyer is a lost sale; a wrongly targeted visitor is a wasted incentive.", size=13.5, colour=INK, line=1.1)
y = grid(s, MX, 7.0, [5.2, 11.0], ["What we needed", "What the dataset provides"], [
    ["A real prediction task", "Binary target: did the session end in a purchase?"],
    ["Enough data", f"{eda['rows_raw']:,} sessions and 17 input features (brief: 1,000 and 8)"],
    ["A credible source", "UCI repository, Sakar and Kastro (2018), CC BY 4.0"],
    ["Room for experiments", "Class imbalance and mixed feature types make both questions testable"]], row_h=1.2, size=12.5)
label(s, MX, y + 0.35, "What the exploratory analysis told us")
text(s, MX, y + 1.1, 16.2, 3.4, [f"No missing values; {eda['duplicates_removed']} duplicate rows removed, leaving {eda['rows_clean']:,} sessions.",
                                 "Counts, durations and page value are heavily right-skewed: log transform, not deletion.",
                                 "PageValues is the strongest signal; several feature pairs are redundant."], size=12.5, colour=INK, gap=5)
picture(s, "eda_class_balance.png", 19.0, 4.7, h=5.0, caption="Class balance after cleaning.", n=1)
picture(s, "eda_distributions.png", 26.0, 4.7, w=6.5)
text(s, 26.0, 8.15, 6.5, 1.2, "Skewed features before (top) and after (bottom) the log transform.", size=8.5, colour=MUTED)
picture(s, "eda_correlation.png", 19.0, 10.6, h=5.2, caption="Spearman correlation with the target.", n=2)
picture(s, "eda_conversion.png", 26.0, 11.4, w=6.5)
text(s, 26.0, 13.75, 6.5, 1.2, "Conversion rate by month and by visitor type.", size=8.5, colour=MUTED)

# --------------------------------------------------------------------------- 3 protocol
s = slide("One protocol for three models", "How the data were split and prepared so that the comparison is fair and free of leakage", MEMBERS[0],
          key="Every fit passes through one function that fits scalers, encoders and oversampling on the training portion only.")
label(s, MX, 4.7, "The route every experiment follows")
steps = [("Clean", "drop duplicates"), ("Split", "70 / 15 / 15, stratified"), ("Prepare", "log1p, scaling, one-hot"), ("Tune", "validation F1"), ("Experiment", "RQ1 and RQ2, 5 repeats"), ("Test", "used once")]
sw = (W - 2 * MX) / 6
for i, (a, b) in enumerate(steps):
    x = MX + i * sw
    text(s, x, 5.5, sw - 1.6, 0.7, a, size=14, colour=TITLE, bold=True)
    text(s, x, 6.25, sw - 1.2, 0.6, b, size=10, colour=MUTED)
    if i < 5:
        text(s, x + sw - 1.5, 5.5, 1.2, 0.7, "→", size=16, colour=MUTED)
rule(s, MX, 7.3, W - 2 * MX)
y = grid(s, MX, 7.7, [6.2, 8.4, 9.2], ["Decision", "What we did", "Why"], [
    ["Skewed features", "log1p, then standardisation", "Compresses long tails without deleting real sessions"],
    ["Categorical codes", "One-hot; rare levels grouped", "Codes have no order; avoids near-empty columns"],
    ["Selection metric", "F1 on the purchase class", "Balances missed buyers against wasted incentives"],
    ["Research questions", "Repeated 80/20 splits of development data", "Keeps the test set untouched until the end"]], row_h=1.25, size=12.5)
label(s, 26.2, 7.7, "Reported checks")
big_number(s, 26.2, 8.5, f"{len(log)}", "dated trials in the experiment log", w=6.4)
big_number(s, 26.2, 10.0, "64", "input columns after encoding", w=6.4)
big_number(s, 26.2, 11.5, "5", "repeats per experimental condition", w=6.4)
big_number(s, 26.2, 13.0, "1", "evaluation on the test set", w=6.4)

# --------------------------------------------------------------------------- 4 models and tuning
h = best[ANN]["hidden"]
shallow = tuning[(tuning.model == RF) & tuning.params.str.contains('"max_depth": 6')]
s = slide("Three models and how they were tuned", "Two conventional algorithms from the module and one feedforward network built with Keras", MEMBERS[1],
          key=f"A Random Forest limited to depth 6 had precision near {shallow.precision.mean():.2f} but recall near {shallow.recall.mean():.2f}: the failed attempt that motivated RQ2.")
grid(s, MX, 4.7, [4.6, 7.2, 6.0, 3.4], ["Model", "Why it was chosen", "Selected configuration", "Validation F1"], [
    [LR, "Fast, interpretable linear baseline", f"C = {best[LR]['C']:g}, {best[LR]['penalty'].upper()} penalty", f"{tr(LR).min():.3f} to {tr(LR).max():.3f}"],
    [RF, "Non-linear, robust on tabular data", f"{best[RF]['n_estimators']} trees, unlimited depth, leaf of {best[RF]['min_samples_leaf']}+", f"{tr(RF).min():.3f} to {tr(RF).max():.3f}"],
    ["ANN (Keras)", "Learns feature interactions", f"({h[0]}, {h[1]}) ReLU units, dropout {best[ANN]['dropout']}", f"{tr(ANN).min():.3f} to {tr(ANN).max():.3f}"]], row_h=1.5, size=12.5, first_accent=True)
label(s, MX, 11.0, "Network design")
text(s, MX, 11.75, 21, 4.4, ["ReLU hidden layers: cheap, and no saturation for positive inputs.",
                             "One sigmoid output with binary cross-entropy loss: the task is binary.",
                             "Adam optimiser, batch size 64; dropout and early stopping as regularisers.",
                             "32 configurations tried in total; each one is in the experiment log."], size=12.5, colour=INK, gap=5)
picture(s, "tuning_validation_f1.png", 23.2, 4.7, w=9.3, caption="Validation F1 of every configuration tried.", n=3)
picture(s, "final_ann_learning_curve.png", 23.2, 9.6, h=5.6, caption="ANN training and hold-out loss.", n=4)

# --------------------------------------------------------------------------- 5 final results
s = slide("Results on unseen sessions", f"The tuned models evaluated once on the test set of {int(final.tp[LR] + final.fn[LR] + final.fp[LR] + final.tn[LR]):,} sessions", MEMBERS[1],
          key=f"F1 differs by only {final.f1.max() - final.f1.min():.3f} between models, within the noise of repeated splits; they differ in how they get there.")
grid(s, MX, 4.7, [5.0, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3], ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"],
     [[m] + [f"{final.loc[m, c]:.3f}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")] for m in M], row_h=1.05, size=12, first_accent=True)
label(s, MX, 9.3, "How each model reaches a similar F1")
text(s, MX, 10.05, 18.6, 5, [
    [("Random Forest  ", TITLE, True), (f"most precise ({final.precision[RF]:.3f}), fewest false alarms ({int(final.fp[RF])}), best ranking (PR AUC {final.pr_auc[RF]:.3f}), but misses {int(final.fn[RF])} purchases.", INK, False)],
    [("ANN  ", TITLE, True), (f"highest recall ({final.recall[ANN]:.3f}): finds {int(final.tp[ANN])} of {int(final.tp[ANN] + final.fn[ANN])} purchases; slowest to train ({final.fit_seconds[ANN]:.1f} s).", INK, False)],
    [("Logistic Regression  ", TITLE, True), ("close behind on every metric with the simplest, most interpretable model.", INK, False)],
    [("What drives predictions  ", TITLE, True), ("PageValues carries about half of the Random Forest importance.", INK, False)]], size=12.5, gap=8)
picture(s, "final_confusion_matrices.png", 20.6, 4.7, w=11.9, caption="Confusion matrices on the test set.", n=5)
picture(s, "final_roc_pr.png", 20.6, 9.6, w=11.9, caption="ROC and precision-recall curves on the test set.", n=6)

# --------------------------------------------------------------------------- 6 RQ1
lo, hi = rq1.train_fraction.min(), rq1.train_fraction.max()
s = slide("RQ1: how much training data does each model need?", "Six training-set sizes, five repeats and three models (90 fits); hyperparameters fixed", MEMBERS[2],
          key="With little labelled data use Logistic Regression; the Random Forest is the model most likely to improve with more.")
picture(s, "rq1_learning_curves.png", MX, 4.7, w=19.4, caption="Mean F1 (band: one standard deviation) and mean fit time against the number of training sessions.", n=7)
grid(s, 21.8, 4.7, [4.4, 2.1, 2.1, 2.1], ["Mean F1 at", f"{r1(LR, lo, 'n_train'):.0f}", f"{r1(LR, 0.25, 'n_train'):,.0f}", f"{r1(LR, hi, 'n_train'):,.0f}"],
     [[m, f"{r1(m, lo, 'f1_mean'):.3f}", f"{r1(m, 0.25, 'f1_mean'):.3f}", f"{r1(m, hi, 'f1_mean'):.3f}"] for m in M], row_h=1.0, size=12.5, first_accent=True)
label(s, 21.8, 9.2, "What we found")
text(s, 21.8, 9.95, 10.7, 6.5, [
    [("Logistic Regression  ", TITLE, True), ("nearly flat: low variance, it saturates with a few hundred sessions.", INK, False)],
    [("ANN  ", TITLE, True), (f"gains up to about 2,000 sessions, then flat; unstable at the smallest size (SD {r1(ANN, lo, 'f1_sd'):.2f}).", INK, False)],
    [("Random Forest  ", TITLE, True), ("still rising at the largest size, driven by recall.", INK, False)],
    [("Cost  ", TITLE, True), (f"ANN is slowest ({r1(ANN, hi, 'fit_seconds_mean'):.1f} s); all are cheap on this dataset.", INK, False)]], size=12.5, gap=7)

# --------------------------------------------------------------------------- 7 RQ2
s = slide("RQ2: which class-imbalance treatment works best?", "Four treatments, five repeats and three models (60 fits); treatment applied to the training portion only; paired t-tests", MEMBERS[2],
          key="Treatments move the decision point but never improve ranking (PR AUC); simple class weights are enough.")
picture(s, "rq2_imbalance.png", MX, 4.7, w=19.4, caption="Precision, recall and F1 by model and treatment (mean and standard deviation over five repeats).", n=8)
grid(s, 21.8, 4.7, [4.4, 2.1, 2.1, 2.1], ["F1", "None", "Weights", "p"],
     [[m, f"{r2(m, 'none', 'f1_mean'):.3f}", f"{r2(m, 'class_weight', 'f1_mean'):.3f}", f"{pv(m, 'class_weight'):.3f}"] for m in M], row_h=1.0, size=12.5, first_accent=True)
label(s, 21.8, 9.2, "What we found")
text(s, 21.8, 9.95, 10.7, 6.5, [
    [("All models  ", TITLE, True), ("recall up by 17 to 28 points, precision down by 16 to 22.", INK, False)],
    [("Random Forest  ", TITLE, True), ("largest and significant gain: its default decision point was too cautious.", INK, False)],
    [("ANN  ", TITLE, True), (f"no change in F1; recall {r2(ANN, 'none', 'recall_mean'):.2f} to {r2(ANN, 'class_weight', 'recall_mean'):.2f} with class weights.", INK, False)],
    [("Unexpected  ", TITLE, True), ("SMOTE, the most elaborate method, was never clearly better than class weights.", INK, False)]], size=12.5, gap=7)

# --------------------------------------------------------------------------- 8 discussion
s = slide("Critical comparison and limits", "What separates the three models, what we would deploy, and the limits we state openly", MEMBERS[3],
          key="We would deploy the Random Forest with class weights: best ranking, best F1 once imbalance is handled, cheap to train.")
grid(s, MX, 4.7, [6.4, 4.6, 4.6, 4.6], ["Criterion", LR, RF, "ANN"], [
    ["Test F1 / PR AUC", f"{final.f1[LR]:.3f} / {final.pr_auc[LR]:.3f}", f"{final.f1[RF]:.3f} / {final.pr_auc[RF]:.3f}", f"{final.f1[ANN]:.3f} / {final.pr_auc[ANN]:.3f}"],
    ["Data needed (RQ1)", "Very little", "Most; still improving", "Moderate"],
    ["Gain from treatment (RQ2)", "Small, significant", "Largest", "None in F1"],
    ["Hyperparameter sensitivity", "Low", "High (depth)", "Moderate"],
    ["Training cost", "Lowest", "Low", "Highest"],
    ["Interpretability", "Coefficients", "Feature importances", "Low"]], row_h=1.05, size=12.5)
label(s, 23.0, 4.7, "Limits we state openly")
text(s, 23.0, 5.5, 9.5, 10.5, [
    "Single test split: differences between models on it are within noise.",
    "Threshold fixed at 0.5; tuning it may match the imbalance treatments.",
    "PageValues is only known late in a session, so early prediction would be harder.",
    "One retailer, one year, random split: seasonal drift is untested.",
    "SMOTE was applied to one-hot columns; SMOTE-NC would be more appropriate.",
    "Small grids and five repeats."], size=12.5, colour=INK, gap=8)

# --------------------------------------------------------------------------- 9 deployment evidence
s = slide("From notebook to a tested web application", "The trained models are served by a Flask application on Render, with PostgreSQL for the experiment log and predictions", MEMBERS[3],
          key="Every result in the report can be reproduced from the repository and inspected in the live application.")
boxes = [("Web application", "Flask", "Results, charts, prediction form"), ("Models", "scikit-learn and NumPy", "Three trained models loaded at start"), ("Database", "PostgreSQL", "Experiment log and every prediction")]
bw = 6.0
for i, (a, b, c) in enumerate(boxes):
    x = MX + i * (bw + 1.1)
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x), Cm(4.9), Cm(bw), Cm(2.6)); box.fill.solid(); box.fill.fore_color.rgb = WHITE; box.line.color.rgb = LINE; flat(box)
    text(s, x + 0.35, 5.1, bw - 0.6, 0.6, a, size=13, colour=TITLE, bold=True)
    text(s, x + 0.35, 5.85, bw - 0.6, 0.5, b, size=10, colour=ACCENT, bold=True)
    text(s, x + 0.35, 6.5, bw - 0.6, 0.9, c, size=10, colour=INK)
    if i < 2:
        text(s, x + bw + 0.2, 5.7, 0.8, 0.7, "→", size=16, colour=MUTED)
label(s, MX, 8.4, "Quality checks")
text(s, MX, 9.15, 20.2, 6, [
    "19 end-to-end browser tests (Playwright, Chromium) run against PostgreSQL, locally and on the deployed site.",
    "The tests cover every page, the charts, the log filter, the prediction form, the JSON API, input validation and persistence.",
    "The tests caught a real defect: log rows of unequal width. The logger was fixed and the whole study re-run.",
    "Source code is on GitHub; each push to main is deployed automatically."], size=12.5, colour=INK, gap=7)
label(s, 23.0, 4.7, "Reported evidence")
big_number(s, 23.0, 5.5, f"{len(log)}", "model fits logged", w=9.5)
big_number(s, 23.0, 7.0, "19 / 19", "browser tests passing", w=9.5)
big_number(s, 23.0, 8.5, "3", "models served live", w=9.5)
big_number(s, 23.0, 10.0, "2", "database tables", w=9.5)
text(s, 23.0, 11.9, 9.5, 3, ["Free hosting: the first request after a pause can take up to a minute.", "The application is a demonstration; it is not part of the experimental results."], size=10, colour=MUTED, gap=6)

# --------------------------------------------------------------------------- 10 thank you
s = prs.slides.add_slide(BLANK)
text(s, MX, 0.9, 14, 0.6, "University of Mauritius", size=11, colour=NAVY, bold=True)
text(s, MX, 1.6, 16, 0.6, "MSc Artificial Intelligence  |  SIS 6117 Machine Learning", size=9.5, colour=MUTED)
text(s, W - MX - 10, 0.9, 10, 0.6, GROUP, size=11, colour=NAVY, bold=True, align=PP_ALIGN.RIGHT)
text(s, W - MX - 10, 1.6, 10, 0.6, "Group assignment presentation", size=9.5, colour=MUTED, align=PP_ALIGN.RIGHT)
text(s, MX, 5.2, 18, 2.4, "Thank you", size=54, colour=NAVY, bold=True)
text(s, MX, 8.0, 18, 1, "We welcome your questions", size=20, colour=MUTED)
rule(s, MX, 10.6, 19)
text(s, MX, 11.0, 10, 0.5, "Try the application", size=9.5, colour=INK, bold=True)
text(s, MX, 11.8, 19, 3.4, [[("1    ", ACCENT, True), ("Scan the code", INK, True), (f" or visit {URL.replace('https://', '')}", INK, False)],
                            [("2    ", ACCENT, True), ("Open Try a prediction", INK, True), (" and describe a shopping session to test the three models", INK, False)],
                            [("3    ", ACCENT, True), ("Open Experiment log", INK, True), (f" to inspect all {len(log)} trials", INK, False)]], size=12.5, gap=12)
card = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(22.6), Cm(3.6), Cm(9.9), Cm(13.6)); card.fill.solid(); card.fill.fore_color.rgb = WHITE; card.line.color.rgb = LINE; flat(card)
mark(s, 24.6, 4.3, 0.9)
text(s, 25.75, 4.45, 6, 0.7, BRAND, size=14, colour=NAVY, bold=True)
qr_path = REP / "_qr.png"
qr = qrcode.QRCode(border=1, box_size=12); qr.add_data(URL); qr.make(fit=True)
qr.make_image(fill_color="black", back_color="white").save(qr_path)
s.shapes.add_picture(str(qr_path), Cm(24.55), Cm(5.8), width=Cm(6.0))
btn = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(23.9), Cm(12.4), Cm(7.3), Cm(1.1)); btn.adjustments[0] = 0.2
btn.fill.solid(); btn.fill.fore_color.rgb = ACCENT; btn.line.fill.background(); flat(btn)
text(s, 23.9, 12.62, 7.3, 0.7, "Scan to open the application", size=12, colour=WHITE, bold=True, align=PP_ALIGN.CENTER)
text(s, 22.9, 14.0, 9.3, 0.6, "You are welcome to test it yourself", size=10.5, colour=NAVY, bold=True, align=PP_ALIGN.CENTER)
text(s, 22.9, 14.75, 9.3, 0.6, URL.replace("https://", ""), size=9, colour=MUTED, align=PP_ALIGN.CENTER)
rule(s, MX, 17.85, W - 2 * MX)
text(s, MX, 18.05, 18, 0.5, f"{BRAND}  |  academic project using the public UCI Online Shoppers dataset", size=8, colour=MUTED)

prs.save(REP / "ML_Group_Assignment_Slides.pptx")
qr_path.unlink(missing_ok=True)
print("saved", REP / "ML_Group_Assignment_Slides.pptx", "slides:", len(prs.slides))
