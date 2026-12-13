"""Create the six numbered notebooks in notebooks/ and execute them in order.

Usage: python src/build_notebooks.py          (builds and runs everything, about 10 minutes)
       python src/build_notebooks.py --no-run (only writes the notebooks, without outputs)

The notebooks can also be opened in VS Code or Jupyter and run cell by cell, in numerical order.
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''
import sys, json, warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display

import mlcore, stages
from mlcore import FEATURES, TARGET, SKEWED, NUMERIC, CATEGORICAL, RESULTS, FIGURES, PROCESSED, SEED

%matplotlib inline
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 180); pd.set_option("display.max_columns", 30)
show = lambda name: display(Image(filename=str(FIGURES / name)))
print("Project folder:", ROOT)
'''


def notebook(name, cells):
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src.strip()) if kind == "md" else nbf.v4.new_code_cell(src.strip()))
    return name, nb


M, C = "md", "code"
BOOKS = [
notebook("01_Data_Exploration.ipynb", [
 (M, """
# 01 - Data exploration (EDA)

**Project:** predicting whether an online shopping session ends in a purchase.
**Dataset:** Online Shoppers Purchasing Intention (Sakar and Kastro, 2018), UCI Machine Learning Repository, https://doi.org/10.24432/C5F88Q

Run the notebooks in order, 01 to 06. This one loads the raw file, describes it and saves a cleaned copy to `data/processed/`.
"""),
 (C, SETUP),
 (M, "## 1. Load the raw file\n\nEach row is one visit (session) to an online shop by a different user. The file in `data/raw/` is the unmodified download."),
 (C, """
raw = pd.read_csv(mlcore.DATA)
print("Shape (rows, columns):", raw.shape)
raw.head()
"""),
 (M, "## 2. Dimensions, data types and missing values"),
 (C, """
pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(), "unique values": raw.nunique()})
"""),
 (M, "There are 17 input features and the target `Revenue`. No value is missing."),
 (M, "## 3. Duplicate rows\n\nExact duplicates are removed now, before any split, so the same record cannot end up in both the training and the test data."),
 (C, """
print("Duplicate rows:", raw.duplicated().sum())
data = mlcore.clean(mlcore.load_data())      # load_data() fixes the types, clean() drops duplicates
print("Shape after removing duplicates:", data.shape)
"""),
 (M, "## 4. The target: class balance"),
 (C, """
counts = data[TARGET].value_counts().sort_index()
print(counts.rename({0: "No purchase", 1: "Purchase"}))
print(f"Purchase rate: {data[TARGET].mean():.2%}")

fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar(["No purchase", "Purchase"], counts.values, color=["#8fa3b8", "#b0263e"])
ax.set_ylabel("Sessions"); ax.set_title("Class balance of the target")
plt.show()
"""),
 (M, "About one session in six ends in a purchase. A model that always predicts *no purchase* would reach about 84% accuracy, so accuracy alone is misleading. We use F1, precision, recall and PR AUC."),
 (M, "## 5. Numerical features: summary and skew"),
 (C, """
summary = data[SKEWED + NUMERIC].describe().T
summary["skew"] = data[SKEWED + NUMERIC].skew()
summary.round(3)
"""),
 (C, """
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for ax, col in zip(axes, ["ProductRelated_Duration", "PageValues", "Administrative_Duration", "ExitRates"]):
    sns.histplot(data[col], bins=50, ax=ax, color="#1f6f8b")
    ax.set_title(col, fontsize=10); ax.set_xlabel("")
plt.tight_layout(); plt.show()
"""),
 (M, "Counts, durations and `PageValues` have long right tails. The same features after a `log1p` transform:"),
 (C, """
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, col in zip(axes, ["ProductRelated_Duration", "PageValues", "Administrative_Duration"]):
    sns.histplot(np.log1p(data[col]), bins=50, ax=ax, color="#c77a00")
    ax.set_title("log1p " + col, fontsize=10); ax.set_xlabel("")
plt.tight_layout(); plt.show()
"""),
 (M, "## 6. Outliers\n\nShare of values lying more than 1.5 interquartile ranges beyond the quartiles."),
 (C, """
num = data[SKEWED + NUMERIC]
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
outside = ((num > q3 + 1.5 * iqr) | (num < q1 - 1.5 * iqr)).mean()
outside.sort_values(ascending=False).round(3).to_frame("share outside 1.5 IQR")
"""),
 (M, "These are long, genuine sessions and they are informative, so we keep them and compress them with `log1p` instead of deleting them."),
 (M, "## 7. Correlations"),
 (C, """
corr = data[SKEWED + NUMERIC + ["Weekend", TARGET]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
ax.set_title("Spearman correlation"); plt.show()
corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_frame("correlation with Revenue")
"""),
 (M, "`PageValues` has by far the strongest association with the target. `BounceRates` and `ExitRates`, and each page count with its duration, are strongly correlated with each other."),
 (M, "## 8. Categorical features"),
 (C, """
order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
by_month = data.groupby("Month")[TARGET].agg(["mean", "size"]).reindex(order)
by_visitor = data.groupby("VisitorType")[TARGET].agg(["mean", "size"])
display(by_month.round(3).T); display(by_visitor.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].bar(by_month.index, by_month["mean"] * 100, color="#1f6f8b"); axes[0].set_title("Conversion rate by month (%)")
axes[1].bar(by_visitor.index, by_visitor["mean"] * 100, color="#c77a00"); axes[1].set_title("Conversion rate by visitor type (%)")
plt.tight_layout(); plt.show()
"""),
 (M, "## 9. Save the cleaned data and the EDA figures\n\nThe cleaned table goes to `data/processed/`. `stages.run_eda()` writes the figures and summary tables used in the report to `results/`."),
 (C, """
PROCESSED.mkdir(parents=True, exist_ok=True)
data.to_csv(PROCESSED / "sessions_clean.csv", index=False)
_, eda = stages.run_eda()
print(json.dumps(eda, indent=2))
"""),
 (M, """
## Summary

* 12,330 sessions, 17 features, no missing values; 125 duplicates removed.
* The target is imbalanced (about 15.6% purchases).
* Several numerical features are heavily right-skewed with many extreme values: use `log1p`.
* `PageValues` is the strongest predictor; month and visitor type also carry signal.

Next: `02_Data_Preprocessing.ipynb`.
"""),
]),

notebook("02_Data_Preprocessing.ipynb", [
 (M, "# 02 - Preprocessing and data splitting\n\nThis notebook splits the cleaned data, builds the preprocessing pipeline and shows that it is fitted on the training set only."),
 (C, SETUP),
 (M, "## 1. Load the cleaned data"),
 (C, """
data = mlcore.clean(mlcore.load_data())
print(data.shape)
data[FEATURES + [TARGET]].head()
"""),
 (M, "## 2. Stratified split: 70% training, 15% validation, 15% test\n\nStratification keeps the purchase rate equal in the three sets. The seed is fixed so every notebook gets exactly the same split."),
 (C, """
X_train, X_val, X_test, y_train, y_val, y_test = mlcore.split(data, seed=SEED)
pd.DataFrame({"sessions": [len(X_train), len(X_val), len(X_test)],
              "purchases": [y_train.sum(), y_val.sum(), y_test.sum()],
              "purchase rate": [y_train.mean(), y_val.mean(), y_test.mean()]},
             index=["training", "validation", "test"]).round(4)
"""),
 (C, """
# No session appears in two sets
assert not (set(X_train.index) & set(X_val.index)) and not (set(X_train.index) & set(X_test.index)) and not (set(X_val.index) & set(X_test.index))
print("The three sets do not overlap.")
"""),
 (M, """
**Role of each set**

* Training: fits the models.
* Validation: selects hyperparameters (notebook 03).
* Test: used once, in notebook 06.
* The research-question experiments (notebooks 04 and 05) use repeated splits of training + validation and never touch the test set.
"""),
 (M, "## 3. The preprocessing pipeline"),
 (C, """
pre = mlcore.make_preprocessor()
pre
"""),
 (M, """
| Columns | Transformation | Reason |
|---|---|---|
| Skewed counts, durations, `PageValues` | `log1p`, then standardisation | Compresses the long right tails seen in the EDA |
| `BounceRates`, `ExitRates`, `SpecialDay` | Standardisation | One scale for Logistic Regression and the ANN |
| `Month`, `VisitorType` and the integer codes | One-hot encoding; levels seen fewer than 30 times grouped | The codes have no order |
| `Weekend` | Kept as 0/1 | Already binary |
"""),
 (M, "## 4. Fit on the training set only, then transform\n\nThe scaler statistics and the category lists come from the training set. Validation and test data are only transformed. This prevents data leakage."),
 (C, """
Xt_train = pre.fit_transform(X_train)     # fit + transform on training data
Xt_val = pre.transform(X_val)             # transform only
Xt_test = pre.transform(X_test)           # transform only
print("Columns before:", X_train.shape[1], "| columns after encoding:", Xt_train.shape[1])
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
print(names)
"""),
 (C, """
# Scaled numerical columns: mean 0 and standard deviation 1 on the training set, close to that on the others
k = len(SKEWED) + len(NUMERIC)
pd.DataFrame({"train mean": Xt_train[:, :k].mean(0), "train std": Xt_train[:, :k].std(0),
              "validation mean": Xt_val[:, :k].mean(0), "test mean": Xt_test[:, :k].mean(0)}, index=names[:k]).round(3)
"""),
 (M, "## 5. Rare categories\n\nLevels seen fewer than 30 times in the training set are grouped into one *infrequent* column, which avoids near-empty one-hot columns."),
 (C, """
for col in CATEGORICAL:
    vc = X_train[col].value_counts()
    print(f"{col:17s} levels: {len(vc):2d} | rare (<30 sessions): {int((vc < 30).sum())}")
"""),
 (M, "## 6. Save the splits"),
 (C, """
PROCESSED.mkdir(parents=True, exist_ok=True)
for name, X, y in (("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)):
    X.assign(**{TARGET: y}).to_csv(PROCESSED / f"{name}.csv", index=False)
sorted(p.name for p in PROCESSED.iterdir())
"""),
 (M, """
## Summary

* 8,543 training, 1,831 validation and 1,831 test sessions, each with the same purchase rate.
* 17 features become 64 columns after encoding.
* All preprocessing is fitted on training data only. In the experiments this is enforced by `mlcore.fit_eval`, which every model fit passes through.

Next: `03_Model_Training.ipynb`.
"""),
]),

notebook("03_Model_Training.ipynb", [
 (M, "# 03 - The three models and hyperparameter tuning\n\nTwo conventional models covered in the module (Logistic Regression, Random Forest) and one feedforward neural network (Keras). All are trained on the training set and tuned on the validation set."),
 (C, SETUP),
 (C, """
data = mlcore.clean(mlcore.load_data())
splits = mlcore.split(data)
X_train, X_val, X_test, y_train, y_val, y_test = splits
print(len(X_train), len(X_val), len(X_test))
"""),
 (M, "## 1. One function for every fit\n\n`mlcore.fit_eval` fits the preprocessing on the training portion, trains the model, and scores it on the evaluation portion. A first Logistic Regression with default settings:"),
 (C, """
m = mlcore.fit_eval("Logistic Regression", {"C": 1.0, "penalty": "l2"}, X_train, y_train, X_val, y_val)
pd.Series(m).round(4)
"""),
 (M, "The metrics are computed for the purchase class at a threshold of 0.5. `tp, fp, fn, tn` are the confusion-matrix counts."),
 (M, "## 2. Random Forest with default depth"),
 (C, """
m = mlcore.fit_eval("Random Forest", {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1}, X_train, y_train, X_val, y_val)
pd.Series(m).round(4)
"""),
 (M, """
## 3. The neural network

* Hidden layers: `Dense` with **ReLU** activation (cheap, does not saturate for positive inputs).
* Regularisation: **dropout** and **early stopping** (patience 6) on an internal 15% hold-out of the training data.
* Output: one **sigmoid** unit giving the probability of a purchase.
* Loss: **binary cross-entropy**. Optimiser: **Adam**. Batch size 64.
"""),
 (C, """
pre = mlcore.make_preprocessor().fit(X_train)
ann = mlcore.KerasBinaryClassifier(hidden=(64, 32), dropout=0.3, learning_rate=1e-3)
ann.fit(pre.transform(X_train), y_train)
ann.model.summary()
"""),
 (C, """
plt.figure(figsize=(5.5, 3.2))
plt.plot(ann.history["loss"], label="training loss")
plt.plot(ann.history["val_loss"], label="early-stopping hold-out loss")
plt.xlabel("Epoch"); plt.ylabel("Binary cross-entropy"); plt.legend(); plt.title("ANN learning curve"); plt.show()
print("Epochs run before early stopping:", len(ann.history["loss"]))
"""),
 (C, """
proba = ann.predict_proba(pre.transform(X_val))[:, 1]
pd.Series(mlcore.metrics_from_proba(y_val.values, proba)).round(4)
"""),
 (M, "## 4. Hyperparameter search spaces\n\nAt least two hyperparameters per model."),
 (C, """
for name, grid in mlcore.GRIDS.items():
    print(f"{name}: {len(grid)} configurations")
    for key in sorted(grid[0]):
        print("   ", key, "in", sorted({str(g[key]) for g in grid}))
"""),
 (M, "## 5. Run the search\n\nEvery configuration is trained on the training set and scored on the validation set. The configuration with the highest validation F1 is selected. Each trial is written to `results/experiment_log.csv`. This cell takes about one to two minutes."),
 (C, """
tuning, best = stages.run_tuning(splits)
print(len(tuning), "configurations evaluated")
"""),
 (C, """
cols = ["model", "params", "precision", "recall", "f1", "pr_auc", "fit_seconds"]
tuning[cols].sort_values(["model", "f1"], ascending=[True, False]).round(4).reset_index(drop=True)
"""),
 (C, """show("tuning_validation_f1.png")"""),
 (M, "## 6. Selected configurations"),
 (C, """
print(json.dumps(best, indent=2, default=str))
tuning.groupby("model").f1.agg(["min", "max"]).round(3)
"""),
 (M, """
## Observations

* **Logistic Regression** is almost insensitive to `C` and to the penalty: it is limited by its linear form.
* **Random Forest** is very sensitive to depth: with `max_depth = 6` precision is high but recall collapses to about 0.2. Shallow trees on imbalanced data rarely vote for the minority class. This failed attempt motivated research question 2.
* **ANN**: the two-layer networks with dropout are the most reliable.

The selected hyperparameters are saved in `results/best_params.json` and reused by the next notebooks.

Next: `04_Research_Question_1.ipynb`.
"""),
]),

notebook("04_Research_Question_1.ipynb", [
 (M, """
# 04 - Research question 1

**How does the amount of training data affect the F1 score and the training cost of each model?**

**Expectation.** Simple models (high bias, low variance) should saturate with little data; flexible models should keep improving.
"""),
 (C, SETUP),
 (C, """
data = mlcore.clean(mlcore.load_data())
splits = mlcore.split(data)
best = mlcore.load_best()                      # hyperparameters selected in notebook 03
dev_X, dev_y = stages.development_set(splits)  # training + validation; the test set is not used here
print("Development sessions:", len(dev_X))
best
"""),
 (M, """
## Experimental design

| | |
|---|---|
| Independent variable | Fraction of the fitting data used for training |
| Dependent variables | F1, recall and PR AUC on held-out sessions; fit time |
| Controlled | Hyperparameters (fixed at the tuned values), preprocessing, held-out part, seed within a repeat |
| Repeats | 5 different 80/20 splits of the development data |
"""),
 (C, """
print("Training fractions:", stages.FRACTIONS)
print("Seeds:", stages.REPEATS)
print("Total fits:", len(stages.FRACTIONS) * len(stages.REPEATS) * 3)
"""),
 (M, "## One condition by hand\n\nTo make the procedure explicit: one seed, 10% of the fitting data, Logistic Regression."),
 (C, """
from sklearn.model_selection import train_test_split
X_fit, X_held, y_fit, y_held = train_test_split(dev_X, dev_y, test_size=0.2, stratify=dev_y, random_state=11)
X_small, _, y_small, _ = train_test_split(X_fit, y_fit, train_size=0.10, stratify=y_fit, random_state=11)
print("Training sessions used:", len(X_small), "| held-out sessions:", len(X_held))
pd.Series(mlcore.fit_eval("Logistic Regression", best["Logistic Regression"], X_small, y_small, X_held, y_held, seed=11)).round(4)
"""),
 (M, "## Run the full experiment\n\n90 fits; about three to four minutes."),
 (C, """
rq1_raw, rq1 = stages.run_rq1(dev_X, dev_y, best)
rq1.round(4)
"""),
 (C, """show("rq1_learning_curves.png")"""),
 (C, """
rq1.pivot(index="model", columns="n_train", values="f1_mean").round(3)
"""),
 (C, """
rq1.pivot(index="model", columns="n_train", values="fit_seconds_mean").round(3)
"""),
 (M, """
## Answer to RQ1

* **Logistic Regression** is nearly flat: with a few hundred sessions it is already close to its best F1.
* **The ANN** improves quickly up to about 2,000 sessions and is then flat; it is unstable at the smallest size.
* **The Random Forest** benefits most from data and is still improving at the largest size.
* **Cost:** Logistic Regression is cheapest, the ANN the most expensive; all are small in absolute terms.

With little labelled data use Logistic Regression. The Random Forest is the model most likely to improve if more sessions are collected.

Next: `05_Research_Question_2.ipynb`.
"""),
]),

notebook("05_Research_Question_2.ipynb", [
 (M, """
# 05 - Research question 2

**Which class-imbalance treatment gives the best precision-recall trade-off for each model?**

Treatments compared with no treatment: class weights, random oversampling and SMOTE.

**Expectation.** All three should raise recall and lower precision, with the largest benefit for the Random Forest.
"""),
 (C, SETUP),
 (C, """
data = mlcore.clean(mlcore.load_data())
splits = mlcore.split(data)
best = mlcore.load_best()
dev_X, dev_y = stages.development_set(splits)
print("Purchase rate in the development data:", round(dev_y.mean(), 4))
"""),
 (M, """
## Experimental design

| | |
|---|---|
| Independent variable | Imbalance treatment, applied to the fitting part only |
| Dependent variables | Precision, recall, F1 and PR AUC on the untouched held-out part |
| Controlled | Hyperparameters, preprocessing, splits, threshold (0.5) |
| Repeats | The same 5 splits as in RQ1 |
| Test | Paired t-test of each treatment against no treatment |
"""),
 (M, "## What oversampling does to the training data\n\nThe treatment is applied after the split and after preprocessing, to the fitting part only. The held-out part keeps its natural class balance."),
 (C, """
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler, SMOTE
X_fit, X_held, y_fit, y_held = train_test_split(dev_X, dev_y, test_size=0.2, stratify=dev_y, random_state=11)
Xt = mlcore.make_preprocessor().fit_transform(X_fit)
rows = {"no treatment": np.bincount(y_fit)}
rows["random oversampling"] = np.bincount(RandomOverSampler(random_state=11).fit_resample(Xt, y_fit)[1])
rows["SMOTE"] = np.bincount(SMOTE(random_state=11).fit_resample(Xt, y_fit)[1])
pd.DataFrame(rows, index=["no purchase", "purchase"]).T
"""),
 (M, "## One comparison by hand\n\nRandom Forest on one split, without treatment and with class weights."),
 (C, """
a = mlcore.fit_eval("Random Forest", best["Random Forest"], X_fit, y_fit, X_held, y_held, strategy="none", seed=11)
b = mlcore.fit_eval("Random Forest", best["Random Forest"], X_fit, y_fit, X_held, y_held, strategy="class_weight", seed=11)
pd.DataFrame({"no treatment": a, "class weights": b}).loc[["precision", "recall", "f1", "pr_auc", "tp", "fp", "fn", "tn"]].round(4)
"""),
 (M, "## Run the full experiment\n\n60 fits; about four to five minutes."),
 (C, """
rq2_raw, rq2, tests = stages.run_rq2(dev_X, dev_y, best)
rq2[["model", "strategy", "precision_mean", "recall_mean", "f1_mean", "f1_std", "pr_auc_mean"]].round(4)
"""),
 (C, """show("rq2_imbalance.png")"""),
 (M, "## Paired t-tests against no treatment"),
 (C, """
tests[tests.metric == "f1"].round(4)
"""),
 (C, """
tests.pivot_table(index=["model", "strategy"], columns="metric", values="mean_change").round(3)
"""),
 (M, """
## Answer to RQ2

* Every treatment raises recall and lowers precision for every model.
* F1 improves significantly for the **Random Forest** (p < 0.01) and for **Logistic Regression** with class weights or random oversampling (p < 0.05). It does not change for the **ANN**.
* **PR AUC never improves.** The treatments move the decision point along a similar precision-recall curve; they do not add information.
* SMOTE, the most elaborate method, was never clearly better than class weights. **Class weights are sufficient.**

Limitation: SMOTE was applied to one-hot encoded columns, where interpolation gives fractional category values; SMOTE-NC would be more appropriate.

Next: `06_Final_Evaluation.ipynb`.
"""),
]),

notebook("06_Final_Evaluation.ipynb", [
 (M, "# 06 - Final evaluation on the test set\n\nThe three selected configurations are refitted on the training set and evaluated **once** on the test set, which has not been used anywhere else. The trained models are saved to `models/` for the web application."),
 (C, SETUP),
 (C, """
data = mlcore.clean(mlcore.load_data())
splits = mlcore.split(data)
X_train, X_val, X_test, y_train, y_val, y_test = splits
best = mlcore.load_best()
print("Test sessions:", len(X_test), "| purchases:", int(y_test.sum()))
best
"""),
 (M, "## 1. Fit and evaluate"),
 (C, """
final = stages.run_final(splits, best)
final[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fit_seconds"]].round(4)
"""),
 (M, "## 2. Confusion matrices"),
 (C, """
display(final[["model", "tp", "fp", "fn", "tn"]])
show("final_confusion_matrices.png")
"""),
 (M, "## 3. ROC and precision-recall curves"),
 (C, """show("final_roc_pr.png")"""),
 (C, """show("final_metric_comparison.png")"""),
 (M, "## 4. What the Random Forest relies on"),
 (C, """
importance = pd.read_csv(RESULTS / "rf_feature_importance.csv", index_col=0)["importance"]
display(importance.head(10).round(4).to_frame())
show("final_rf_importance.png")
"""),
 (M, "## 5. Validation against test\n\nIf selection on the validation set had overfitted it, test scores would be clearly lower than validation scores."),
 (C, """
tuning = pd.read_csv(RESULTS / "tuning_results.csv")
pd.DataFrame({"validation F1 (selected configuration)": tuning.groupby("model").f1.max(),
              "test F1": final.set_index("model").f1}).round(4)
"""),
 (M, "## 6. Saved models"),
 (C, """
sorted((p.name, f"{p.stat().st_size / 1024:.0f} KB") for p in mlcore.MODEL_DIR.iterdir())
"""),
 (M, "## 7. The experiment log\n\nEvery fit made in notebooks 03 to 06 is recorded with its timestamp, parameters, seed and scores."),
 (C, """
log = pd.read_csv(mlcore.LOG_PATH)
print(len(log), "trials, from", log.timestamp.min(), "to", log.timestamp.max())
log.groupby(["stage", "model"]).size().unstack(fill_value=0)
"""),
 (C, """log.tail()"""),
 (M, """
## Conclusions

* The three tuned models reach a similar F1 on unseen sessions; the differences are within the variation seen between repeated splits.
* The Random Forest is the most precise and ranks sessions best (highest PR AUC); the ANN has the highest recall.
* Considering both research questions, the Random Forest with class weights is the configuration we would deploy.
"""),
]),
]

NB.mkdir(exist_ok=True)
run = "--no-run" not in sys.argv
for name, nb in BOOKS:
    if run:
        print("running", name, flush=True)
        NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbf.write(nb, NB / name)
    print("saved", name, flush=True)
