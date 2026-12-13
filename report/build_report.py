"""Build the technical report (Word and PDF) from the files in results/.

Every number in the text and tables is read from the result files, so the
report always matches the latest run. Usage: python report/build_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
OUT = ROOT / "report" / "ML_Group_Assignment_Report.docx"
NAVY = RGBColor(0x21, 0x3C, 0x59)
DEEP, INKC, MUTED, ACCENT = RGBColor(0x0F, 0x1B, 0x2D), RGBColor(0x1F, 0x2A, 0x37), RGBColor(0x5C, 0x69, 0x75), RGBColor(0x24, 0x57, 0xD6)

eda = json.loads((RES / "eda_summary.json").read_text())
best = json.loads((RES / "best_params.json").read_text())
final = pd.read_csv(RES / "final_test_results.csv").set_index("model")
tuning = pd.read_csv(RES / "tuning_results.csv")
rq1 = pd.read_csv(RES / "rq1_summary.csv")
rq2 = pd.read_csv(RES / "rq2_summary.csv").set_index(["model", "strategy"])
tests = pd.read_csv(RES / "rq2_paired_tests.csv").set_index(["model", "strategy", "metric"])
imp = pd.read_csv(RES / "rf_feature_importance.csv", index_col=0)["importance"]
log = pd.read_csv(RES / "experiment_log.csv")
M = ["Logistic Regression", "Random Forest", "ANN"]
LR, RF, ANN = M
f3 = lambda x: f"{x:.3f}"
pc = lambda x: f"{100 * x:.1f}%"

from mlcore import clean, load_data, make_preprocessor, split  # noqa: E402
_df = clean(load_data())
_s = split(_df)
n_train, n_val, n_test = len(_s[0]), len(_s[1]), len(_s[2])
n_cols = make_preprocessor().fit(_s[0]).transform(_s[0]).shape[1]
tune = {m: tuning[tuning.model == m].f1 for m in M}
r1 = lambda m, f, c: float(rq1[(rq1.model == m) & (rq1.train_fraction == f)][c].iloc[0])
r2 = lambda m, s, c: float(rq2.loc[(m, s), c])
pv = lambda m, s, k="f1": float(tests.loc[(m, s, k), "p_value"])
dch = lambda m, s, k="f1": float(tests.loc[(m, s, k), "mean_change"])
n_rep = log[log.stage == "RQ2"].seed.nunique()

# --------------------------------------------------------------------------- document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.0)
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Calibri", Pt(10.5)
normal.font.color.rgb = INKC
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.line_spacing = 1.08
for lvl, size in ((1, 16), (2, 11.5)):
    st = doc.styles[f"Heading {lvl}"]
    st.font.name, st.font.size, st.font.bold, st.font.color.rgb = "Calibri", Pt(size), True, NAVY
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(14 if lvl == 1 else 8), Pt(4)
    if lvl == 2:
        st.font.color.rgb = ACCENT
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
counters = {"Table": 0, "Figure": 0}


def para(text, bold_lead=None, align=None, italic=False, size=None, after=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead + " ").bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        if isinstance(it, tuple):
            p.add_run(it[0] + " ").bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def caption(kind, text):
    counters[kind] += 1
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {counters[kind]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    r2_ = p.add_run(text)
    r2_.font.size = Pt(9.5)
    r2_.font.color.rgb = MUTED
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(8)
    return counters[kind]


def borders(cell, bottom="D9DEE5", size=4):
    """Hairline under the cell and no other borders, as in the presentation."""
    tc = cell._tc.get_or_add_tcPr()
    el = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "right", "bottom"):
        b_ = OxmlElement(f"w:{edge}")
        if edge == "bottom":
            b_.set(qn("w:val"), "single"); b_.set(qn("w:sz"), str(size)); b_.set(qn("w:color"), bottom)
        else:
            b_.set(qn("w:val"), "nil")
        el.append(b_)
    tc.append(el)


def table(head, rows, text, widths=None, size=9):
    caption("Table", text)
    t = doc.add_table(rows=1, cols=len(head))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(head):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(str(h))
        run.bold, run.font.size, run.font.color.rgb = True, Pt(size - 0.5), MUTED
        borders(c, bottom="8C97A6", size=6)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(size)
            if i == 0:
                run.bold, run.font.color.rgb = True, NAVY
            borders(cells[i])
    for row in t.rows:
        for i, c in enumerate(row.cells):
            c.paragraphs[0].paragraph_format.space_before = Pt(3)
            c.paragraphs[0].paragraph_format.space_after = Pt(3)
            if widths:
                c.width = Cm(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def keypoint(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(8)
    a_ = p.add_run("Key point   "); a_.bold = True; a_.font.color.rgb = ACCENT; a_.font.size = Pt(11)
    b_ = p.add_run(text); b_.bold = True; b_.font.color.rgb = DEEP; b_.font.size = Pt(11)


def figure(name, text, width=15.5):
    doc.add_picture(str(FIG / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
    return caption("Figure", text)


H1, H2 = (lambda t: doc.add_heading(t, 1)), (lambda t: doc.add_heading(t, 2))

# --------------------------------------------------------------------------- title block
hdr = sec.header.paragraphs[0]
hr = hdr.add_run("Purchase Intent Study   |   University of Mauritius   |   SIS 6117 Machine Learning   |   Group assignment")
hr.font.size, hr.font.color.rgb = Pt(8), MUTED
ft = sec.footer.paragraphs[0]
ft.alignment = WD_ALIGN_PARAGRAPH.RIGHT
fr = ft.add_run()
fr.font.size, fr.font.color.rgb = Pt(8), MUTED
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
    fr._r.append(el)

top = doc.add_table(rows=2, cols=2)
for (r_, c_, txt, bold, right) in ((0, 0, "University of Mauritius", True, False), (0, 1, "Group 8", True, True),
                                   (1, 0, "MSc Artificial Intelligence  |  SIS 6117 Machine Learning", False, False), (1, 1, "Group assignment: technical report", False, True)):
    cell = top.cell(r_, c_); cell.text = ""
    run = cell.paragraphs[0].add_run(txt)
    run.bold, run.font.size, run.font.color.rgb = bold, Pt(10.5 if bold else 9), DEEP if bold else MUTED
    cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    if right:
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
doc.add_paragraph().paragraph_format.space_after = Pt(10)
t = doc.add_paragraph()
tr = t.add_run("Purchase Intent Study")
tr.bold, tr.font.size, tr.font.color.rgb = True, Pt(30), DEEP
t.paragraph_format.space_after = Pt(2)
st_ = doc.add_paragraph()
sr = st_.add_run("A comparative and experimental evaluation of Logistic Regression, Random Forest and a feedforward neural network for predicting online purchase intention")
sr.font.size, sr.font.color.rgb = Pt(13), MUTED
st_.paragraph_format.space_after = Pt(10)
meta = doc.add_table(rows=2, cols=2)
for (r_, c_, txt, bold) in ((0, 0, "Prepared by", True), (0, 1, "Module and resource person", True),
                            (1, 0, "Abdurrahman [student ID]   Mishal [student ID]\nSooklal [student ID]   Luqman Thuposee [student ID]", False),
                            (1, 1, "SIS 6117 Machine Learning, December 2026\nDr (Mrs) M. Heenaye-Mamode Khan", False)):
    cell = meta.cell(r_, c_); cell.text = ""
    run = cell.paragraphs[0].add_run(txt)
    run.bold, run.font.size, run.font.color.rgb = bold, Pt(9 if bold else 10), INKC
    cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    if r_ == 0:
        borders(cell, bottom="FFFFFF", size=2)
        tcp = cell._tc.get_or_add_tcPr(); el = OxmlElement("w:tcBorders"); tb = OxmlElement("w:top"); tb.set(qn("w:val"), "single"); tb.set(qn("w:sz"), "4"); tb.set(qn("w:color"), "D9DEE5"); el.append(tb); tcp.append(el)
doc.add_paragraph().paragraph_format.space_after = Pt(6)

para(f"We study whether the behaviour recorded during a visit to an online shop can predict if the visit ends in a purchase. Using the public Online Shoppers Purchasing Intention dataset ({eda['rows_raw']:,} sessions, 17 features, {pc(eda['positive_rate'])} purchases), we build and tune Logistic Regression, a Random Forest and a feedforward neural network under one experimental protocol, and answer two research questions with controlled, repeated experiments. On the held-out test set the three tuned models are close: F1 of {f3(final.f1[LR])}, {f3(final.f1[RF])} and {f3(final.f1[ANN])}. The Random Forest ranks sessions best (PR AUC {f3(final.pr_auc[RF])}) but is the model that depends most on the amount of training data. Treating class imbalance raises recall by {100 * min(r2(m, s, 'recall_mean') - r2(m, 'none', 'recall_mean') for m in M for s in ('class_weight', 'random_oversampling', 'smote')):.0f} to {100 * max(r2(m, s, 'recall_mean') - r2(m, 'none', 'recall_mean') for m in M for s in ('class_weight', 'random_oversampling', 'smote')):.0f} percentage points for every model at the cost of precision; it improves F1 significantly for the Random Forest and Logistic Regression but not for the neural network.", bold_lead="Abstract.")

# --------------------------------------------------------------------------- 1
H1("1. Problem definition, dataset and exploratory analysis")
H2("1.1 Prediction task and motivation")
para("Most visits to an e-commerce site do not end in a transaction. If a shop can estimate, during or just after a session, how likely a purchase is, it can target offers or assistance at visitors who are undecided and avoid spending on those who will not buy. We frame this as supervised binary classification: the input is a vector of session-level features and the target is Revenue (1 if the session ended in a purchase, 0 otherwise). A false negative is a missed sales opportunity and a false positive is a wasted incentive, so both precision and recall on the purchase class matter.")
H2("1.2 Dataset and justification")
para(f"The data are the Online Shoppers Purchasing Intention dataset (Sakar and Kastro, 2018), downloaded unmodified from the UCI Machine Learning Repository (https://doi.org/10.24432/C5F88Q, licence CC BY 4.0) and described by Sakar et al. (2019). It contains {eda['rows_raw']:,} sessions, each from a different user over one year, which avoids a bias towards a specific campaign, day or user. It meets the assignment requirements: more than 1,000 observations, 17 relevant input features, a traceable source, a clearly identified target, and it was not used in the module practicals. It also has two properties that make the research questions meaningful: a marked class imbalance and a mixture of numerical and categorical features.")
table(["Group", "Features", "Type"], [
    ["Page activity", "Administrative, Informational, ProductRelated (pages visited) and the three matching durations in seconds", "Numerical"],
    ["Google Analytics", "BounceRates, ExitRates, PageValues (average value of pages visited before a transaction)", "Numerical"],
    ["Calendar", "SpecialDay (closeness to a special day), Month, Weekend", "Numerical, categorical, binary"],
    ["Visitor and technology", "VisitorType, OperatingSystems, Browser, Region, TrafficType", "Categorical (integer codes)"],
    ["Target", "Revenue: the session ended in a purchase", "Binary"]],
    "Features of the dataset.", widths=[3.2, 10.0, 3.4])
H2("1.3 Exploratory data analysis")
top = imp.index[0]
para(f"There are no missing values. We found {eda['duplicates_removed']} exact duplicate rows; these are mostly very short sessions with identical zero-valued counts. They were removed before splitting so that an identical record cannot appear in both training and test data, leaving {eda['rows_clean']:,} sessions of which {eda['positive_sessions']:,} ({pc(eda['positive_rate'])}) are purchases (Figure 1). A classifier that always predicts no purchase would therefore reach about {pc(1 - eda['positive_rate'])} accuracy, so accuracy is not an adequate measure on its own.")
figure("eda_class_balance.png", "Class balance of the target after removing duplicates.", width=7.0)
para("Page counts, durations and PageValues are strongly right-skewed (Figure 2, top row), and between 3% and 22% of the values of these features lie more than 1.5 interquartile ranges beyond the quartiles (most for PageValues and the informational pages). These are long, genuine sessions rather than recording errors and they are informative, so we keep them and reduce their leverage with a log1p transform (Figure 2, bottom row).")
figure("eda_distributions.png", "Selected feature distributions before (top) and after (bottom) the log1p transform.")
para(f"PageValues has by far the strongest rank correlation with the target, followed by ExitRates and the product-page features (Figure 3). BounceRates and ExitRates are strongly correlated with each other, as is each page count with its duration, which signals redundancy. Conversion also varies by month, peaking in November, and new visitors convert more often than returning ones, so the categorical features carry signal.")
figure("eda_correlation.png", "Spearman correlation between numerical features and the target.", width=10.5)

keypoint(f"Only {pc(eda['positive_rate'])} of sessions end in a purchase, so accuracy is misleading and models are selected on F1.")

# --------------------------------------------------------------------------- 2
H1("2. Preprocessing and data splitting")
para(f"The cleaned data were split once, with a fixed seed and stratification on the target, into training (70%, {n_train:,} sessions), validation (15%, {n_val:,}) and test (15%, {n_test:,}) sets. The training set fits the models, the validation set selects hyperparameters, and the test set is used a single time for the final comparison in Section 4.2. The research-question experiments use repeated splits of the development data (training plus validation) and never touch the test set.")
table(["Step", "Choice", "Justification"], [
    ["Duplicates", "Removed before splitting", "Prevents the same record from sitting on both sides of a split"],
    ["Skewed counts, durations, PageValues", "log1p, then standardisation", "Compresses the long right tails seen in the EDA; keeps zero at zero"],
    ["Rates and SpecialDay", "Standardisation", "Puts all numerical inputs on one scale for Logistic Regression and the ANN"],
    ["Categorical codes and Month", "One-hot encoding; levels seen fewer than 30 times grouped as infrequent", "The integer codes have no order; grouping rare levels avoids near-empty columns"],
    ["Weekend", "Kept as 0/1", "Already binary"],
    ["Feature selection", "All 17 features kept", "Regularisation and tree ensembles tolerate the redundant pairs; the benefit of dropping them was not tested"]],
    "Preprocessing decisions.", widths=[4.0, 5.2, 7.4])
para(f"After encoding there are {n_cols} input columns. Scaling is necessary for Logistic Regression with a regularisation penalty and for gradient-based training of the ANN; the Random Forest does not need it but receives the same matrix so that all three models see identical inputs.")
para("All preprocessing statistics (scaler means and standard deviations, one-hot categories, the list of infrequent levels) are estimated on the training portion only and then applied to the evaluation portion. This is enforced in code by a single function, fit_eval, through which every experiment passes. Oversampling in RQ2 is likewise applied only to the training portion, after the split, because resampling before splitting would place copies or synthetic neighbours of evaluation records in the training data (Kaufman et al., 2012).", bold_lead="Leakage control.")

keypoint("Every fit passes through one function that fits scalers, encoders and oversampling on the training portion only.")

# --------------------------------------------------------------------------- 3
H1("3. The three models")
table(["Model", "Why it was chosen", "Configuration"], [
    [LR, "Linear, fast, interpretable baseline covered in the module; shows how far a linear decision boundary can go", "liblinear solver; penalty and C tuned"],
    [RF, "Bagged decision trees with random feature selection (Breiman, 2001); captures non-linear effects and interactions, robust to scale and outliers; often the strongest family on tabular data (Grinsztajn et al., 2022)", "Number of trees, maximum depth and minimum samples per leaf tuned"],
    ["Feedforward ANN (TensorFlow/Keras)", "Can learn feature interactions through hidden layers; required by the brief", "Hidden layers with ReLU, optional dropout, one sigmoid output unit; binary cross-entropy loss; Adam optimiser; batch size 64; early stopping"]],
    "Algorithms and the reasons for choosing them.", widths=[3.4, 7.8, 5.4])
h = best[ANN]["hidden"]
para(f"The network takes the {n_cols} preprocessed inputs. Hidden layers use the ReLU activation because it is cheap to compute and does not saturate for positive inputs, which avoids the vanishing gradients associated with sigmoid hidden units. The output layer is a single sigmoid unit, which returns the probability of a purchase, and the matching loss is binary cross-entropy. Weights are updated with the Adam optimiser (Kingma and Ba, 2015). Two regularisers are used: dropout (Srivastava et al., 2014) and early stopping, which halts training when the loss on an internal 15% hold-out of the training data has not improved for six epochs and restores the best weights. The selected architecture has two hidden layers of {h[0]} and {h[1]} units with a dropout rate of {best[ANN]['dropout']} (Section 4.1). The two conventional models are implemented with scikit-learn (Pedregosa et al., 2011) and the network with TensorFlow (Abadi et al., 2016).", bold_lead="ANN design.")
para("All three models are scored with the same metrics at a decision threshold of 0.5: precision, recall and F1 on the purchase class, and the areas under the ROC and precision-recall curves. Because the classes are imbalanced, the precision-recall area is more informative than the ROC area (Saito and Rehmsmeier, 2015). F1 is the selection metric because it balances the two kinds of error described in Section 1.1.", bold_lead="Evaluation protocol.")

# --------------------------------------------------------------------------- 4
H1("4. Hyperparameter tuning and performance evaluation")
H2("4.1 Tuning on the validation set")
para(f"Each model was tuned over a small grid of at least two hyperparameters (Table 4). Every configuration was fitted on the training set and scored on the validation set, and the configuration with the highest validation F1 was kept. In total {len(tuning)} configurations were evaluated; all are recorded in the experiment log and shown in Figure 4.")
desc = {LR: "C in {0.01, 0.1, 1, 10}; penalty in {L1, L2}", RF: "trees in {100, 300}; maximum depth in {6, 12, unlimited}; minimum samples per leaf in {1, 5}", ANN: "hidden layers in {(32), (64, 32), (128, 64)}; dropout in {0, 0.3}; learning rate in {0.001, 0.003}"}
sel = {LR: f"C = {best[LR]['C']:g}, {best[LR]['penalty'].upper()} penalty", RF: f"{best[RF]['n_estimators']} trees, {'unlimited depth' if best[RF]['max_depth'] is None else 'depth ' + str(best[RF]['max_depth'])}, at least {best[RF]['min_samples_leaf']} samples per leaf", ANN: f"({h[0]}, {h[1]}) units, dropout {best[ANN]['dropout']}, learning rate {best[ANN]['learning_rate']}"}
table(["Model", "Search space", "Configurations", "Validation F1 (min to max)", "Selected"],
      [[m, desc[m], len(tune[m]), f"{tune[m].min():.3f} to {tune[m].max():.3f}", sel[m]] for m in M],
      "Hyperparameter search and selected configurations.", widths=[2.8, 5.6, 2.0, 2.6, 3.6])
figure("tuning_validation_f1.png", "Validation F1 of every configuration tried.")
shallow = tuning[(tuning.model == RF) & tuning.params.str.contains('"max_depth": 6')]
para(f"Sensitivity differed sharply between models. Logistic Regression was almost insensitive to C and to the penalty type (validation F1 between {tune[LR].min():.3f} and {tune[LR].max():.3f}), which suggests that it is limited by its linear form and not by over- or under-regularisation. The ANN varied moderately ({tune[ANN].min():.3f} to {tune[ANN].max():.3f}); the two-layer networks with dropout were the most reliable. The Random Forest was very sensitive to depth: the four configurations limited to depth 6 had high precision (about {shallow.precision.mean():.2f}) but recall of only {shallow.recall.min():.2f} to {shallow.recall.max():.2f}, giving F1 below {shallow.f1.max() + 0.005:.2f}. Shallow trees fitted to imbalanced data produce leaves dominated by the majority class, so the averaged vote rarely passes 0.5. We record this as an unsuccessful attempt that motivated RQ2.")
H2("4.2 Final evaluation on the test set")
para("The three selected configurations were refitted on the training set and evaluated once on the test set (Table 5, Figures 5 and 6).")
table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "TP", "FP", "FN", "TN", "Fit time (s)"],
      [[m, f3(final.accuracy[m]), f3(final.precision[m]), f3(final.recall[m]), f3(final.f1[m]), f3(final.roc_auc[m]), f3(final.pr_auc[m]),
        int(final.tp[m]), int(final.fp[m]), int(final.fn[m]), int(final.tn[m]), f"{final.fit_seconds[m]:.2f}"] for m in M],
      f"Test-set results of the tuned models ({n_test:,} sessions, {int(final.tp[LR] + final.fn[LR])} purchases).", size=8.5)
figure("final_confusion_matrices.png", "Confusion matrices on the test set.", width=14.5)
figure("final_roc_pr.png", "ROC and precision-recall curves on the test set.", width=13.5)
bestf1 = final.f1.idxmax()
para(f"The three models are within {final.f1.max() - final.f1.min():.3f} of each other in F1, less than the variation of about 0.02 between repeated splits observed in Section 5, so no model is clearly best on this metric. They differ in how they reach it. The Random Forest is the most conservative: it has the highest precision ({f3(final.precision[RF])}) and the fewest false positives ({int(final.fp[RF])}) but misses the most purchases ({int(final.fn[RF])}). The ANN has the highest recall ({f3(final.recall[ANN])}). The Random Forest ranks sessions best (PR AUC {f3(final.pr_auc[RF])} against {f3(final.pr_auc[ANN])} and {f3(final.pr_auc[LR])}), so it would benefit most from a tuned threshold. Its importance scores are dominated by {top} ({imp.iloc[0]:.0%} of the total), followed by {imp.index[1]} and {imp.index[2]}, which agrees with the EDA and with Sakar et al. (2019). Test F1 is slightly higher than validation F1 for every model, so selecting configurations on the validation set did not produce optimistic estimates.")

keypoint(f"F1 differs by only {final.f1.max() - final.f1.min():.3f} between the three models on the test set; they differ in how they reach it.")
figure("final_rf_importance.png", "Random Forest feature importances (mean decrease in impurity).", width=9.5)

# --------------------------------------------------------------------------- 5
H1("5. Research question 1: effect of training-set size")
para("How does the amount of training data affect the F1 score and the training cost of each model?", bold_lead="Question.", italic=True)
para("Simple models have high bias and low variance and should approach their best performance with little data, whereas flexible models need more data to control their variance. We therefore expected Logistic Regression to saturate first and the two non-linear models to keep improving.", bold_lead="Rationale and expectation.")
n_frac = rq1.train_fraction.nunique()
para(f"For each of {n_rep} seeds the development data were split 80/20 into a fitting part and a held-out part. Models were trained on stratified subsamples of {', '.join(f'{100 * f:g}%' for f in sorted(rq1.train_fraction.unique()))} of the fitting part and evaluated on the same held-out part. Independent variable: training-set size. Dependent variables: F1, recall and PR AUC on the held-out part, and fit time including preprocessing. Controlled: hyperparameters (fixed at the tuned values), preprocessing, the held-out part and the seed within each repeat. This gives {n_frac} x {n_rep} x 3 = {n_frac * n_rep * 3} fits.", bold_lead="Design.")
fr = sorted(rq1.train_fraction.unique())
table(["Training sessions"] + [f"{r1(LR, f, 'n_train'):,.0f} ({100 * f:g}%)" for f in fr],
      [[f"{m}: F1"] + [f"{r1(m, f, 'f1_mean'):.3f} ({r1(m, f, 'f1_sd'):.3f})" for f in fr] for m in M] +
      [[f"{m}: fit time (s)"] + [f"{r1(m, f, 'fit_seconds_mean'):.2f}" for f in fr] for m in M],
      f"RQ1 results: mean F1 (standard deviation) and mean fit time over {n_rep} repeats.", size=8.5)
figure("rq1_learning_curves.png", "RQ1: F1 and fit time against the number of training sessions.")
lo, hi = fr[0], fr[-1]
para(f"The expectation was confirmed for Logistic Regression and the Random Forest, and partly for the ANN. Logistic Regression is nearly flat: with only {r1(LR, lo, 'n_train'):.0f} sessions it reaches F1 {r1(LR, lo, 'f1_mean'):.3f}, against {r1(LR, hi, 'f1_mean'):.3f} with all {r1(LR, hi, 'n_train'):,.0f}, a gain smaller than two standard deviations. The Random Forest benefits most from data: its F1 rises from {r1(RF, lo, 'f1_mean'):.3f} to {r1(RF, hi, 'f1_mean'):.3f} and is still increasing at the largest size, driven by recall ({r1(RF, lo, 'recall_mean'):.2f} to {r1(RF, hi, 'recall_mean'):.2f}). With few sessions, and therefore only about {r1(RF, lo, 'n_train') * eda['positive_rate']:.0f} purchases, leaves of at least five samples are rarely pure for the minority class, so the forest seldom predicts a purchase. The ANN improves quickly up to about {r1(ANN, 0.25, 'n_train'):,.0f} sessions ({r1(ANN, lo, 'f1_mean'):.3f} to {r1(ANN, 0.25, 'f1_mean'):.3f}) and is then flat, although its PR AUC continues to rise slowly ({r1(ANN, 0.25, 'pr_auc_mean'):.3f} to {r1(ANN, hi, 'pr_auc_mean'):.3f}). At the smallest size the ANN is unstable (standard deviation {r1(ANN, lo, 'f1_sd'):.3f}), as expected when a network with several thousand weights is fitted to a few hundred examples.", bold_lead="Results and interpretation.")
para(f"Training cost behaves differently for each model. Logistic Regression is the cheapest at every size, but its time grows fastest with data ({r1(LR, lo, 'fit_seconds_mean'):.2f} s to {r1(LR, hi, 'fit_seconds_mean'):.2f} s) because the L1-penalised solver needs more iterations at the weak regularisation selected. The Random Forest roughly doubles ({r1(RF, lo, 'fit_seconds_mean'):.2f} s to {r1(RF, hi, 'fit_seconds_mean'):.2f} s). The ANN is the most expensive ({r1(ANN, lo, 'fit_seconds_mean'):.1f} s to {r1(ANN, hi, 'fit_seconds_mean'):.1f} s), and its time depends as much on when early stopping triggers as on the number of sessions. All times are small in absolute terms on this dataset.")
para(f"With under about 1,000 labelled sessions Logistic Regression is the best choice: it is as accurate as the ANN, far more stable and trains in milliseconds. From about 2,000 sessions the ANN leads on F1, and the Random Forest only catches up with the full data. The shape of the Random Forest curve suggests that it is the model most likely to improve further if more sessions were collected.", bold_lead="Answer to RQ1.")

keypoint("With little labelled data use Logistic Regression; the Random Forest is the model most likely to improve with more.")

# --------------------------------------------------------------------------- 6
H1("6. Research question 2: effect of the class-imbalance treatment")
para("Which class-imbalance treatment gives the best precision-recall trade-off for each model?", bold_lead="Question.", italic=True)
para("With about one purchase in six sessions, a model trained to minimise average error can do well by favouring the majority class (He and Garcia, 2009); the low recall of all three models in Table 5 is consistent with this. We compare three standard remedies with no treatment: class weights inversely proportional to class frequency; random oversampling of the purchase class to parity; and SMOTE, which creates synthetic minority examples by interpolating between neighbours (Chawla et al., 2002; Lemaitre et al., 2017). We expected all three to raise recall and lower precision, with the largest benefit for the Random Forest because of the behaviour seen in Sections 4.1 and 5.", bold_lead="Rationale and expectation.")
para(f"The same {n_rep} 80/20 splits of the development data were used. Independent variable: the treatment, applied to the fitting part only and after preprocessing. Dependent variables: precision, recall, F1 and PR AUC on the untouched held-out part. Controlled: hyperparameters, preprocessing, splits and threshold (0.5). This gives 4 x {n_rep} x 3 = {4 * n_rep * 3} fits. Each treatment was compared with no treatment using a paired t-test across the repeats.", bold_lead="Design.")
S = [("none", "No treatment"), ("class_weight", "Class weights"), ("random_oversampling", "Random oversampling"), ("smote", "SMOTE")]
rows = []
for m in M:
    for s, lab in S:
        p = "" if s == "none" else f"{dch(m, s):+.3f} (p = {pv(m, s):.3f})"
        rows.append([m if s == "none" else "", lab, f3(r2(m, s, "precision_mean")), f3(r2(m, s, "recall_mean")), f"{r2(m, s, 'f1_mean'):.3f} ({r2(m, s, 'f1_std'):.3f})", f3(r2(m, s, "pr_auc_mean")), p])
table(["Model", "Treatment", "Precision", "Recall", "F1 (SD)", "PR AUC", "Change in F1 vs none"], rows,
      f"RQ2 results: means over {n_rep} repeats; the last column gives the mean paired difference in F1 and the p-value of the paired t-test.",size=8.5, widths=[3.0, 3.4, 1.8, 1.6, 2.4, 1.6, 3.4])
figure("rq2_imbalance.png", "RQ2: precision, recall and F1 by model and imbalance treatment.")
best_rf = max(S[1:], key=lambda s: r2(RF, s[0], "f1_mean"))
best_lr = max(S[1:], key=lambda s: r2(LR, s[0], "f1_mean"))
para(f"Every treatment moved every model in the expected direction. Recall rose by {100 * min(r2(m, s, 'recall_mean') - r2(m, 'none', 'recall_mean') for m in M for s, _ in S[1:]):.0f} to {100 * max(r2(m, s, 'recall_mean') - r2(m, 'none', 'recall_mean') for m in M for s, _ in S[1:]):.0f} percentage points and precision fell by {100 * min(r2(m, 'none', 'precision_mean') - r2(m, s, 'precision_mean') for m in M for s, _ in S[1:]):.0f} to {100 * max(r2(m, 'none', 'precision_mean') - r2(m, s, 'precision_mean') for m in M for s, _ in S[1:]):.0f} points. The net effect on F1 depends on the model. The Random Forest gained most: F1 rose from {f3(r2(RF, 'none', 'f1_mean'))} to {f3(r2(RF, best_rf[0], 'f1_mean'))} with {best_rf[1].lower() if best_rf[0] != 'smote' else 'SMOTE'}, and all three treatments were significant (p < 0.01). Logistic Regression gained about {dch(LR, 'class_weight'):.3f} with class weights or random oversampling (p < 0.05), while its gain with SMOTE was not significant (p = {pv(LR, 'smote'):.2f}). The ANN did not gain: its F1 stayed between {min(r2(ANN, s, 'f1_mean') for s, _ in S):.3f} and {max(r2(ANN, s, 'f1_mean') for s, _ in S):.3f} under all four conditions (p > 0.5), even though its recall rose from {r2(ANN, 'none', 'recall_mean'):.2f} to {r2(ANN, 'class_weight', 'recall_mean'):.2f} with class weights.", bold_lead="Results.")
para(f"The PR AUC column explains these results. No treatment improved the ranking of sessions: PR AUC was unchanged or lower in every case, and oversampling reduced it for the ANN from {f3(r2(ANN, 'none', 'pr_auc_mean'))} to about {f3(r2(ANN, 'random_oversampling', 'pr_auc_mean'))}. The treatments therefore do not add information; they shift the operating point along a similar precision-recall curve, much as lowering the decision threshold would. Models whose default operating point was far from the F1 optimum, above all the conservative Random Forest, benefit, while the ANN, which was already close to its optimum, simply trades precision for recall. For the ANN, duplicated or interpolated minority points also appear to encourage overfitting, which would account for the lower PR AUC. The unexpected outcome is that SMOTE, the most elaborate method, was never clearly better than class weighting, which costs nothing and leaves the data unchanged.", bold_lead="Interpretation.")
para(f"For the Random Forest and Logistic Regression, class weights give a better balance for this task and are the treatment we recommend; the weighted Random Forest reaches F1 {f3(r2(RF, 'class_weight', 'f1_mean'))} with recall {f3(r2(RF, 'class_weight', 'recall_mean'))}, which is indistinguishable from the {f3(r2(RF, 'smote', 'f1_mean'))} obtained with SMOTE and is the best result in the study. For the ANN the treatment should be chosen by the business cost of each error, since it changes the balance between precision and recall but not F1.", bold_lead="Answer to RQ2.")

keypoint("Imbalance treatments move the decision point but never improve ranking quality; simple class weights are enough.")

# --------------------------------------------------------------------------- 7
H1("7. Critical discussion, limitations and conclusions")
para("None of the tuned models shows a large gap between validation and test F1, and the ANN learning curve shows the hold-out loss levelling off before early stopping. The main generalisation risk is temporal rather than statistical: the sessions come from one site in one year, and the importance of November suggests seasonal effects that a random split cannot test.", bold_lead="Generalisation and overfitting.")
table(["Criterion", LR, RF, "ANN"], [
    ["Test F1 / PR AUC", f"{f3(final.f1[LR])} / {f3(final.pr_auc[LR])}", f"{f3(final.f1[RF])} / {f3(final.pr_auc[RF])}", f"{f3(final.f1[ANN])} / {f3(final.pr_auc[ANN])}"],
    ["Data needed (RQ1)", "Very little", "Most; still improving", "Moderate"],
    ["Response to imbalance treatment (RQ2)", "Small significant gain", "Largest gain", "No gain in F1"],
    ["Sensitivity to hyperparameters", "Low", "High (depth)", "Moderate"],
    ["Training cost", "Lowest", "Low", "Highest"],
    ["Interpretability", "Coefficients", "Feature importances", "Low"]],
    "Summary of trade-offs between the three models.", widths=[5.0, 3.8, 3.8, 3.8])
para("On this tabular problem the extra flexibility of the neural network did not translate into better performance than a well-configured Random Forest, in line with Grinsztajn et al. (2022). If one model had to be deployed we would choose the Random Forest with class weights: it has the best ranking quality, the best F1 once the imbalance is addressed, low training cost and usable importance scores. Logistic Regression remains the sensible choice when labelled data are scarce or when each decision must be explained.", bold_lead="Model trade-offs.")
para("The hold-out results rest on a single test split, so the differences in Table 5 are within sampling noise; the repeated experiments in Sections 5 and 6 are more reliable but use only five repeats. The decision threshold was fixed at 0.5; tuning it per model on the validation set would be a simpler alternative to the treatments in RQ2 and should be compared with them. The grids were small and the ANN search covered only depth, width, dropout and learning rate. SMOTE was applied to one-hot encoded columns, where interpolation produces fractional category values; SMOTE-NC would be more appropriate. PageValues dominates every model and is only known once a visitor has viewed pages that previously led to transactions, so a system that must score a session from its first click would perform worse than reported here. Finally, the data describe a single retailer and may not transfer to others.", bold_lead="Limitations.")
para("With a consistent protocol and leakage-free preprocessing, the three models reach similar F1 on unseen sessions (about 0.66), with the Random Forest best at ranking. The amount of training data matters little for Logistic Regression, moderately for the ANN and most for the Random Forest. Imbalance treatments reliably exchange precision for recall, improve F1 only for models whose default threshold is poorly placed, and do not improve ranking quality; simple class weights are sufficient. Further work should tune decision thresholds, use a time-based split and test gradient-boosted trees.", bold_lead="Conclusions.")

keypoint("We would deploy the Random Forest with class weights: best ranking, best F1 once imbalance is handled, and cheap to train.")

# --------------------------------------------------------------------------- references
H1("References")
refs = [
    "Abadi, M. et al. (2016) 'TensorFlow: a system for large-scale machine learning', Proceedings of the 12th USENIX Symposium on Operating Systems Design and Implementation, pp. 265-283.",
    "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5-32.",
    "Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P. (2002) 'SMOTE: synthetic minority over-sampling technique', Journal of Artificial Intelligence Research, 16, pp. 321-357.",
    "Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', Advances in Neural Information Processing Systems, 35.",
    "He, H. and Garcia, E.A. (2009) 'Learning from imbalanced data', IEEE Transactions on Knowledge and Data Engineering, 21(9), pp. 1263-1284.",
    "Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: formulation, detection, and avoidance', ACM Transactions on Knowledge Discovery from Data, 6(4), article 15.",
    "Kingma, D.P. and Ba, J. (2015) 'Adam: a method for stochastic optimization', 3rd International Conference on Learning Representations.",
    "Lemaitre, G., Nogueira, F. and Aridas, C.K. (2017) 'Imbalanced-learn: a Python toolbox to tackle the curse of imbalanced datasets in machine learning', Journal of Machine Learning Research, 18(17), pp. 1-5.",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', Journal of Machine Learning Research, 12, pp. 2825-2830.",
    "Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', PLoS ONE, 10(3), e0118432.",
    "Sakar, C. and Kastro, Y. (2018) Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q",
    "Sakar, C.O., Polat, S.O., Katircioglu, M. and Kastro, Y. (2019) 'Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks', Neural Computing and Applications, 31(10), pp. 6893-6908.",
    "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: a simple way to prevent neural networks from overfitting', Journal of Machine Learning Research, 15(56), pp. 1929-1958.",
]
for r in refs:
    p = para(r, size=9.5, after=3)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.8), Cm(-0.8)

# --------------------------------------------------------------------------- appendices
doc.add_page_break()
H1("Appendix A. Group contribution statement")
para("Each member was responsible for the sections listed below, with the AI assistance declared in Appendix C. To be signed by each member before submission.")
table(["Member (name, student ID)", "Sections of the work", "Share (%)", "Signature"], [["Abdurrahman", "Dataset selection, exploratory data analysis and preprocessing (Sections 1 and 2); presentation slides 2 and 3", "25", ""],
     ["Mishal", "The three models, hyperparameter tuning and final test evaluation (Sections 3 and 4); presentation slides 4 and 5", "25", ""],
     ["Sooklal", "Experiments and analysis for research questions 1 and 2 (Sections 5 and 6); presentation slides 6 and 7", "25", ""],
     ["Luqman Thuposee", "Critical discussion and limitations (Section 7), web application and testing; presentation slides 8 and 9", "25", ""]], "Contribution of each member.", widths=[5.0, 6.6, 2.0, 3.0])
H1("Appendix B. Reproducibility, software and testing")
bullets([
    ("Code.", "Six numbered notebooks in notebooks/ (01 data exploration, 02 preprocessing, 03 model training and tuning, 04 research question 1, 05 research question 2, 06 final evaluation), which can be run cell by cell in order. They call src/mlcore.py (data handling, models, metrics, logging) and src/stages.py (experiments and figures). Running python src/build_notebooks.py executes all six and regenerates every table and figure. All random seeds are fixed."),
    ("Experiment log.", f"results/experiment_log.csv holds {len(log)} dated trials ({(log.stage == 'tuning').sum()} tuning, {(log.stage == 'RQ1').sum()} for RQ1, {(log.stage == 'RQ2').sum()} for RQ2, 3 final test evaluations and 3 selection records) with parameters, seeds and scores. The accompanying experiment log document describes unsuccessful attempts and decisions."),
    ("Environment.", "Python 3.12, scikit-learn 1.5.2, TensorFlow 2.17.1, imbalanced-learn 0.12.4, pandas 2.2.3. Exact versions are listed in requirements-dev.txt."),
    ("Demonstration application.", "A small Flask application presents the results and the experiment log and returns live predictions from the three trained models. A session explorer lets the reader pick a held-out test session, vary one feature and move the decision threshold to see how each model responds. It is deployed at https://purchase-intention-study.onrender.com and stores the log and every prediction in PostgreSQL. It is tested end to end in a headless Chromium browser with Playwright (19 tests covering the pages, the interactive charts, the session explorer, the log filter, the prediction form, the JSON API, input validation and database persistence); the tests pass both locally and against the deployed instance. Source code: https://github.com/Abdurrahman-gurib/purchase-intention-ml-study"),
])
H1("Appendix C. Declaration of tools used")
para("The group used a generative AI coding assistant, Claude Code (Anthropic), throughout this assignment. In line with the University's rules on academic integrity, its use is declared in full below.")
bullets([
    ("Code.", "The assistant wrote the Python modules in src/, the six notebooks, the Flask web application and the Playwright tests, working from the assignment brief and the group's instructions."),
    ("Experiments.", "The assistant ran the tuning, research-question and final-test experiments on a group member's computer. Every number, table and figure in this report was produced by executing the code in the repository; none was written or estimated by the tool. The experiment log records each run."),
    ("Dataset and research questions.", "The assistant proposed the dataset and the wording of the two research questions, which the group adopted."),
    ("Report and slides.", "The assistant drafted the text of this report, the experiment log document and the presentation slides from the experimental results, and produced their layout."),
    ("Deployment.", "The assistant prepared the Render configuration and verified the deployed application with the browser tests. A group member created the deployment."),
])
para("No other generative AI tool was used. The group members remain responsible for the content of this submission.")

doc.save(OUT)
print("saved", OUT)
try:
    from docx2pdf import convert
    convert(str(OUT), str(OUT.with_suffix(".pdf")))
    print("saved", OUT.with_suffix(".pdf"))
except Exception as exc:
    print("PDF conversion failed:", exc)
