"""Create notebooks/ml_assignment.ipynb and execute it from top to bottom.

Usage: python src/build_notebook.py            (full study, about 15 to 25 minutes on a laptop CPU)
       FAST=1 python src/build_notebook.py     (reduced smoke test)
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "ml_assignment.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Predicting online purchase intention: a comparative and experimental evaluation of three machine learning models

**SIS 6117 Machine Learning, group assignment.**

This notebook runs the complete study in order. The reusable code lives in `src/mlcore.py` (data handling, models, evaluation, logging) and `src/stages.py` (the experiments); the notebook calls those functions and shows the resulting tables and figures.

**Prediction task.** Binary classification: given the behaviour recorded during one visit to an online shop, predict whether the visit ends in a purchase (`Revenue`).

**Models.** Logistic Regression and Random Forest (conventional algorithms covered in the module) and a feedforward artificial neural network built with TensorFlow/Keras.

**Research questions.**

1. RQ1: How does the amount of training data affect the F1 score and the training cost of each model?
2. RQ2: Which class-imbalance treatment (none, class weights, random oversampling, SMOTE) gives the best precision-recall trade-off for each model?
""")
code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import pandas as pd
from IPython.display import Image, display
import sklearn, tensorflow as tf
import mlcore, stages
from mlcore import FEATURES, TARGET, GRIDS, RESULTS, FIGURES

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 30)
print("scikit-learn", sklearn.__version__, "| TensorFlow", tf.__version__, "| random seed", mlcore.SEED)
mlcore.reset_outputs()   # start a fresh experiment log; the previous one is kept with a timestamp
show = lambda name: display(Image(filename=str(FIGURES / name)))
""")

md("""
## A. Problem definition and exploratory data analysis

**Source.** Sakar, C. and Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q (licence CC BY 4.0). The file `data/online_shoppers_intention.csv` is the unmodified download.

Each row is one session of a different user over a one-year period. There are 17 input features: ten numerical (page counts and durations by page category, Google Analytics bounce rate, exit rate and page value, closeness to a special day) and seven categorical (month, operating system, browser, region, traffic type, visitor type, weekend flag).
""")
code("""
raw = mlcore.load_data()
print("shape:", raw.shape)
display(raw.head())
display(pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(), "unique": raw.nunique()}))
""")
code("""
df, eda = stages.run_eda()
print(json.dumps(eda, indent=2))
display(pd.read_csv(RESULTS / "eda_numeric_summary.csv", index_col=0))
""")
code("""show("eda_class_balance.png")""")
md("""
The target is imbalanced: roughly one session in six ends in a purchase. Accuracy alone would therefore be misleading (a model that always predicts "no purchase" would already score about 84%), so precision, recall, F1 and the area under the precision-recall curve are reported throughout, with F1 on the purchase class as the selection metric.
""")
code("""show("eda_distributions.png")""")
code("""
print("Share of values outside 1.5 IQR, per feature:")
display(pd.read_csv(RESULTS / "eda_outliers.csv", index_col=0).T)
show("eda_correlation.png")
""")
code("""show("eda_conversion.png")""")
md("""
**Observations that shape the method.**

* There are no missing values. A small number of exact duplicate rows exist and are removed before splitting, so that an identical session cannot appear in both the training and the test data.
* Page counts, durations and page value are strongly right-skewed with many extreme values. These are genuine long sessions rather than recording errors, so they are kept and compressed with a `log1p` transform instead of being deleted.
* `PageValues` has by far the strongest association with the target. `BounceRates` and `ExitRates` are highly correlated with each other, as are each page count and its duration.
* Conversion varies by month (highest in November) and by visitor type, so the categorical features carry signal and are one-hot encoded.
""")

md("""
## B. Preprocessing and data splitting

* **Split.** Stratified 70% training, 15% validation, 15% test, with a fixed seed. Stratification keeps the purchase rate equal across the three sets.
* **Roles.** The training set fits the models. The validation set selects hyperparameters. The test set is used once, at the end. The research-question experiments use repeated splits of the development data (training plus validation) and never touch the test set.
* **Leakage control.** The scaler means and standard deviations, the one-hot categories and any oversampling are fitted on the training portion only, inside `mlcore.fit_eval`, and then applied to the evaluation portion.
* **Encoding and scaling.** Skewed counts and durations: `log1p` then standardisation. Rates: standardisation. Categorical codes: one-hot encoding, with levels seen fewer than 30 times grouped into one "infrequent" column. Scaling matters for Logistic Regression and the ANN; the Random Forest is insensitive to it but receives the same matrix so that all models see identical inputs.
* **Feature selection.** All 17 features are kept. The correlated pairs are left in because L1/L2 regularisation and the tree ensemble handle redundancy, and removing features on the basis of the full data would itself be a form of leakage.
""")
code("""
splits = mlcore.split(df)
X_train, X_val, X_test, y_train, y_val, y_test = splits
display(pd.DataFrame({"sessions": [len(X_train), len(X_val), len(X_test)],
                      "purchase rate": [y_train.mean(), y_val.mean(), y_test.mean()]},
                     index=["training", "validation", "test"]).round(4))
pre = mlcore.make_preprocessor().fit(X_train)
print("columns after preprocessing:", pre.transform(X_train).shape[1])
""")

md("""
## C. The three models

| Model | Why it was chosen | Settings fixed in advance |
|---|---|---|
| Logistic Regression | Linear, fast and interpretable baseline; coefficients show the direction of each effect | `liblinear` solver |
| Random Forest | Non-linear bagged trees; robust to outliers and feature scale; gives feature importances | 100 or 300 trees, all cores |
| ANN (Keras) | Feedforward network that can learn feature interactions | ReLU hidden layers, optional dropout, sigmoid output, binary cross-entropy loss, Adam optimiser, batch size 64, early stopping (patience 6) on an internal 15% hold-out |

The ANN output layer is a single sigmoid unit because the task is binary; binary cross-entropy is the matching loss. ReLU is used in the hidden layers because it trains quickly and does not saturate for positive inputs. Dropout and early stopping are the regularisers.
""")
code("""
demo = mlcore.KerasBinaryClassifier(hidden=(64, 32), dropout=0.3).fit(pre.transform(X_train), y_train)
demo.model.summary()
""")

md("""
## D. Hyperparameter tuning and evaluation

Each model is tuned over a small grid of at least two hyperparameters. Every configuration is trained on the training set and scored on the validation set; the configuration with the highest validation F1 is selected. All trials are written to `results/experiment_log.csv`.
""")
code("""
for name, grid in GRIDS.items():
    keys = sorted(grid[0])
    print(f"{name}: {len(grid)} configurations over {keys}")
""")
code("""
tuning, best = stages.run_tuning(splits)
cols = ["model", "params", "precision", "recall", "f1", "roc_auc", "pr_auc", "fit_seconds"]
display(tuning[cols].sort_values(["model", "f1"], ascending=[True, False]).round(4).reset_index(drop=True))
print("Selected:", json.dumps(best, indent=2, default=str))
""")
code("""show("tuning_validation_f1.png")""")
md("""### Final evaluation on the test set

The three selected configurations are refitted on the training set and scored once on the test set.""")
code("""
final = stages.run_final(splits, best)
display(final[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn", "fit_seconds"]].round(4))
""")
code("""show("final_confusion_matrices.png"); show("final_roc_pr.png")""")
code("""show("final_metric_comparison.png"); show("final_rf_importance.png"); show("final_ann_learning_curve.png")""")

md("""
## E. Research experiments

Both experiments use the development data (training plus validation). For each of several seeds the development data is split 80/20 into a fitting part and a held-out part. Hyperparameters stay fixed at the tuned values, so the only thing that changes within an experiment is the factor under study.

### RQ1. Effect of training-set size

*Design.* Independent variable: fraction of the fitting part used for training (stratified subsample). Dependent variables: F1 on the held-out part and fit time. Controlled: model hyperparameters, preprocessing, held-out part, seed within each repeat.
""")
code("""
rq1_raw, rq1 = stages.run_rq1(*stages.development_set(splits), best)
display(rq1.round(4))
show("rq1_learning_curves.png")
""")
md("""
### RQ2. Effect of the class-imbalance treatment

*Design.* Independent variable: imbalance treatment applied to the fitting part only (none, class weights, random oversampling, SMOTE). Dependent variables: precision, recall, F1 and PR AUC on the held-out part. Controlled: hyperparameters, preprocessing, splits. Each treatment is compared with "none" using a paired t-test across the repeats.
""")
code("""
rq2_raw, rq2, tests = stages.run_rq2(*stages.development_set(splits), best)
display(rq2.round(4))
show("rq2_imbalance.png")
display(tests.round(4))
""")

md("""
## Experiment log

Every fit above was appended to `results/experiment_log.csv` with its timestamp, stage, model, parameters, treatment, seed and scores.
""")
code("""
log = pd.read_csv(mlcore.LOG_PATH)
print(len(log), "trials logged between", log.timestamp.min(), "and", log.timestamp.max())
display(log.groupby(["stage", "model"]).size().unstack(fill_value=0))
display(log.tail(5))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
OUT.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
nbf.write(nb, OUT)
print("executed and saved", OUT)
