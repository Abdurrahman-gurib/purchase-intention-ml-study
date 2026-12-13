"""The five stages of the study: EDA, tuning, final evaluation, RQ1 and RQ2.

Each stage writes its tables to results/ and its figures to results/figures/.
Set the environment variable FAST=1 for a quick smoke test with reduced grids.
"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

import mlcore
from mlcore import (CATEGORICAL, FEATURES, FIGURES, GRIDS, MODELS, NUMERIC, RESULTS, SEED, SKEWED,
                    STRATEGIES, TARGET, clean, clear_stage, fit_eval, load_data, log_trial, split)

FAST = os.environ.get("FAST") == "1"
REPEATS = [11, 22] if FAST else [11, 22, 33, 44, 55]
FRACTIONS = [0.1, 1.0] if FAST else [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
COLOURS = {"Logistic Regression": "#1f6f8b", "Random Forest": "#c77a00", "ANN": "#7448e0"}
STRATEGY_LABELS = {"none": "No treatment", "class_weight": "Class weights",
                   "random_oversampling": "Random oversampling", "smote": "SMOTE"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    return FIGURES / name


# =========================================================================== A. EDA
def run_eda():
    raw = load_data()
    df = clean(raw)
    summary = {
        "rows_raw": int(len(raw)), "duplicates_removed": int(len(raw) - len(df)), "rows_clean": int(len(df)),
        "input_features": len(FEATURES), "missing_values": int(raw.isna().sum().sum()),
        "positive_sessions": int(df[TARGET].sum()), "positive_rate": float(df[TARGET].mean()),
    }
    (RESULTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    df[SKEWED + NUMERIC].describe().T.round(3).to_csv(RESULTS / "eda_numeric_summary.csv")

    # class balance
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["No purchase", "Purchase"], counts.values, color=["#8fa3b8", "#b0263e"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 120, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Sessions")
    ax.set_title("Class balance of the target")
    _save(fig, "eda_class_balance.png")

    # distributions of the skewed features, raw and after log1p
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
    for ax, col in zip(axes.ravel(), ["ProductRelated_Duration", "PageValues", "Administrative_Duration", "ExitRates"]):
        sns.histplot(df[col], bins=50, ax=ax, color="#1f6f8b")
        ax.set_title(f"{col}\nskew = {df[col].skew():.2f}", fontsize=10)
        ax.set_xlabel("")
    for ax, col in zip(axes.ravel()[4:], ["ProductRelated_Duration", "PageValues", "Administrative_Duration", "ExitRates"]):
        values = np.log1p(df[col]) if col in SKEWED else df[col]
        sns.histplot(values, bins=50, ax=ax, color="#c77a00")
        ax.set_title(("log1p " if col in SKEWED else "") + col + f"\nskew = {values.skew():.2f}", fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Selected feature distributions before (top) and after the log transform (bottom)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "eda_distributions.png")

    # outliers
    q1, q3 = df[SKEWED + NUMERIC].quantile(0.25), df[SKEWED + NUMERIC].quantile(0.75)
    iqr = q3 - q1
    outliers = ((df[SKEWED + NUMERIC] > q3 + 1.5 * iqr) | (df[SKEWED + NUMERIC] < q1 - 1.5 * iqr)).mean()
    outliers.rename("share_outside_1.5_IQR").round(4).to_csv(RESULTS / "eda_outliers.csv")

    # correlation
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    corr = df[SKEWED + NUMERIC + ["Weekend", TARGET]].corr(method="spearman")
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Spearman correlation of numeric features and the target")
    _save(fig, "eda_correlation.png")

    # conversion by month and visitor type
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    by_month = df.groupby("Month")[TARGET].agg(["mean", "size"]).reindex(order)
    axes[0].bar(by_month.index, by_month["mean"] * 100, color="#1f6f8b")
    axes[0].set_ylabel("Sessions ending in a purchase (%)")
    axes[0].set_title("Conversion rate by month")
    by_visitor = df.groupby("VisitorType")[TARGET].agg(["mean", "size"])
    axes[1].bar([f"{i}\n(n = {n:,})" for i, n in zip(by_visitor.index, by_visitor["size"])], by_visitor["mean"] * 100,
                color="#c77a00")
    axes[1].set_title("Conversion rate by visitor type")
    fig.tight_layout()
    _save(fig, "eda_conversion.png")
    return df, summary


# =========================================================================== C/D. tuning
def run_tuning(splits):
    X_train, X_val, _, y_train, y_val, _ = splits
    clear_stage("tuning", "tuning-selected")
    rows = []
    for name in MODELS:
        grid = GRIDS[name][:2] if FAST else GRIDS[name]
        for params in grid:
            m = fit_eval(name, params, X_train, y_train, X_val, y_val)
            log_trial("tuning", name, params, m, note="validation set; selection metric F1")
            rows.append({"model": name, "params": json.dumps(params), **m})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tuning_results.csv", index=False)
    best = {}
    for name in MODELS:
        sub = table[table.model == name].sort_values(["f1", "pr_auc"], ascending=False)
        best[name] = json.loads(sub.iloc[0].params)
        if name == "ANN":
            best[name]["hidden"] = tuple(best[name]["hidden"])
        log_trial("tuning-selected", name, best[name], sub.iloc[0][["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].to_dict(),
                  note=f"best of {len(sub)} configurations by validation F1")
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, name in zip(axes, MODELS):
        sub = table[table.model == name].reset_index(drop=True)
        labels = [", ".join(f"{k[:5]}={v}" for k, v in json.loads(p).items()) for p in sub.params]
        ax.barh(range(len(sub)), sub.f1, color=COLOURS[name])
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0.4, max(0.75, table.f1.max() + 0.03))
        ax.set_xlabel("Validation F1")
        ax.set_title(name)
        ax.tick_params(axis="y", labelleft=True)
    fig.suptitle("Hyperparameter search: validation F1 of every configuration tried", fontweight="bold")
    fig.tight_layout()
    _save(fig, "tuning_validation_f1.png")
    return table, best


# =========================================================================== final evaluation
def run_final(splits, best):
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    clear_stage("final-test")
    rows, curves, objects = [], {}, {}
    for name in MODELS:
        m, pre, model, proba = fit_eval(name, best[name], X_train, y_train, X_test, y_test, return_objects=True)
        log_trial("final-test", name, best[name], m, note="single evaluation on the untouched test set")
        rows.append({"model": name, **m})
        curves[name] = proba
        objects[name] = (pre, model)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "final_test_results.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for ax, (_, r) in zip(axes, table.iterrows()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["No purchase", "Purchase"], yticklabels=["No purchase", "Purchase"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{r.model}\nF1 = {r.f1:.3f}", fontsize=10)
    fig.suptitle("Confusion matrices on the test set", fontweight="bold")
    fig.tight_layout()
    _save(fig, "final_confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y_test, curves[name])
        prec, rec, _ = precision_recall_curve(y_test, curves[name])
        r = table[table.model == name].iloc[0]
        axes[0].plot(fpr, tpr, color=COLOURS[name], label=f"{name} (AUC {r.roc_auc:.3f})")
        axes[1].plot(rec, prec, color=COLOURS[name], label=f"{name} (AP {r.pr_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    axes[1].axhline(y_test.mean(), ls="--", color="grey", lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "final_roc_pr.png")

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    long = table.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"])
    sns.barplot(data=long, x="variable", y="value", hue="model", palette=COLOURS, ax=ax)
    ax.set(xlabel="", ylabel="Score", ylim=(0, 1), title="Test-set performance of the three tuned models")
    ax.legend(title="", fontsize=8, ncol=3, loc="upper center")
    _save(fig, "final_metric_comparison.png")

    # interpretability: what the two conventional models rely on
    pre_rf, rf = objects["Random Forest"]
    names = [n.split("__", 1)[1] for n in pre_rf.get_feature_names_out()]
    importance = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    importance.round(5).to_csv(RESULTS / "rf_feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    importance.head(12)[::-1].plot.barh(ax=ax, color=COLOURS["Random Forest"])
    ax.set(xlabel="Mean decrease in impurity", title="Random Forest: twelve most important features")
    _save(fig, "final_rf_importance.png")

    ann = objects["ANN"][1]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(ann.history["loss"], label="Training loss", color=COLOURS["ANN"])
    ax.plot(ann.history["val_loss"], label="Early-stopping hold-out loss", color="#b0263e")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="ANN learning curve")
    ax.legend(fontsize=8)
    _save(fig, "final_ann_learning_curve.png")

    # artefacts for the web application (scikit-learn + NumPy only at serving time)
    models_dir = mlcore.MODEL_DIR
    models_dir.mkdir(exist_ok=True)
    for name in ("Logistic Regression", "Random Forest"):
        joblib.dump({"pre": objects[name][0], "model": objects[name][1]}, models_dir / f"{name.lower().replace(' ', '_')}.joblib", compress=3)
    joblib.dump({"pre": objects["ANN"][0], "weights": ann.export_weights()}, models_dir / "ann.joblib", compress=3)
    return table


# =========================================================================== E. RQ1
def run_rq1(dev_X, dev_y, best):
    """RQ1: how does the amount of training data change F1 and training cost for each model?"""
    clear_stage("RQ1")
    rows = []
    for seed in REPEATS:
        X_tr, X_ev, y_tr, y_ev = train_test_split(dev_X, dev_y, test_size=0.2, stratify=dev_y, random_state=seed)
        for frac in FRACTIONS:
            if frac < 1.0:
                X_sub, _, y_sub, _ = train_test_split(X_tr, y_tr, train_size=frac, stratify=y_tr, random_state=seed)
            else:
                X_sub, y_sub = X_tr, y_tr
            for name in MODELS:
                m = fit_eval(name, best[name], X_sub, y_sub, X_ev, y_ev, seed=seed)
                log_trial("RQ1", name, best[name], m, seed=seed, extra={"train_fraction": frac},
                          note="hyperparameters fixed; only the training-set size varies")
                rows.append({"model": name, "seed": seed, "train_fraction": frac, **m})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "rq1_training_size.csv", index=False)
    agg = table.groupby(["model", "train_fraction"]).agg(
        n_train=("n_train", "mean"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"), recall_mean=("recall", "mean"),
        pr_auc_mean=("pr_auc", "mean"), fit_seconds_mean=("fit_seconds", "mean")).reset_index()
    agg.to_csv(RESULTS / "rq1_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for name in MODELS:
        sub = agg[agg.model == name]
        axes[0].plot(sub.n_train, sub.f1_mean, marker="o", color=COLOURS[name], label=name)
        axes[0].fill_between(sub.n_train, sub.f1_mean - sub.f1_sd, sub.f1_mean + sub.f1_sd, color=COLOURS[name], alpha=0.15)
        axes[1].plot(sub.n_train, sub.fit_seconds_mean, marker="o", color=COLOURS[name], label=name)
    axes[0].set(xlabel="Training sessions", ylabel="F1 on held-out sessions", xscale="log",
                title=f"RQ1: F1 against training-set size\n(mean and one SD over {len(REPEATS)} repeats)")
    axes[1].set(xlabel="Training sessions", ylabel="Fit time (seconds)", xscale="log", yscale="log",
                title="RQ1: training cost against training-set size")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "rq1_learning_curves.png")
    return table, agg


# =========================================================================== E. RQ2
def run_rq2(dev_X, dev_y, best):
    """RQ2: which class-imbalance treatment gives the best trade-off for each model?"""
    clear_stage("RQ2")
    rows = []
    for seed in REPEATS:
        X_tr, X_ev, y_tr, y_ev = train_test_split(dev_X, dev_y, test_size=0.2, stratify=dev_y, random_state=seed)
        for strategy in STRATEGIES:
            for name in MODELS:
                m = fit_eval(name, best[name], X_tr, y_tr, X_ev, y_ev, strategy=strategy, seed=seed)
                log_trial("RQ2", name, best[name], m, strategy=strategy, seed=seed,
                          note="hyperparameters and data split fixed; only the imbalance treatment varies")
                rows.append({"model": name, "seed": seed, "strategy": strategy, **m})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "rq2_imbalance.csv", index=False)
    agg = table.groupby(["model", "strategy"])[["precision", "recall", "f1", "pr_auc", "roc_auc"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()

    # paired t-test of each treatment against "none", using the same repeats
    tests = []
    for name in MODELS:
        base = table[(table.model == name) & (table.strategy == "none")].sort_values("seed")
        for strategy in STRATEGIES[1:]:
            other = table[(table.model == name) & (table.strategy == strategy)].sort_values("seed")
            for metric in ("f1", "recall", "precision"):
                diff = other[metric].values - base[metric].values
                t, p = stats.ttest_rel(other[metric].values, base[metric].values) if len(diff) > 1 and diff.std() > 0 else (np.nan, np.nan)
                tests.append({"model": name, "strategy": strategy, "metric": metric, "mean_change": diff.mean(), "t": t, "p_value": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS / "rq2_paired_tests.csv", index=False)
    agg.to_csv(RESULTS / "rq2_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    palette = {"none": "#8fa3b8", "class_weight": "#1f6f8b", "random_oversampling": "#c77a00", "smote": "#b0263e"}
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        sns.barplot(data=table, x="model", y=metric, hue="strategy", hue_order=STRATEGIES, palette=palette,
                    errorbar="sd", ax=ax, order=MODELS)
        ax.set(xlabel="", ylabel="Score" if metric == "precision" else "", ylim=(0, 1), title=metric.capitalize())
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
    fig.legend(handles, [STRATEGY_LABELS[l] for l in labels], ncol=4, loc="lower center", frameon=False, fontsize=9)
    fig.suptitle(f"RQ2: effect of the class-imbalance treatment (mean and SD over {len(REPEATS)} repeats)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, "rq2_imbalance.png")
    return table, agg, tests


def development_set(splits):
    X_train, X_val, _, y_train, y_val, _ = splits
    return pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
