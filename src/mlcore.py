"""Core routines for the SIS 6117 group assignment.

Prediction task: will an online shopping session end in a purchase?
Dataset: Online Shoppers Purchasing Intention (UCI Machine Learning Repository, id 468).

All experiments go through `fit_eval`, which fits the preprocessing on the
training portion only, so no statistics from validation or test data leak
into training. Every trial is appended to the experiment log.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "online_shoppers_intention.csv"
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
LOG_PATH = RESULTS / "experiment_log.csv"
SEED = 42

TARGET = "Revenue"
SKEWED = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
          "ProductRelated", "ProductRelated_Duration", "PageValues"]
NUMERIC = ["BounceRates", "ExitRates", "SpecialDay"]
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
BINARY = ["Weekend"]
FEATURES = SKEWED + NUMERIC + CATEGORICAL + BINARY

MODELS = ["Logistic Regression", "Random Forest", "ANN"]
STRATEGIES = ["none", "class_weight", "random_oversampling", "smote"]


# --------------------------------------------------------------------------- data
def load_data() -> pd.DataFrame:
    """Read the raw CSV and apply the cleaning steps that do not depend on any split."""
    df = pd.read_csv(DATA)
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate sessions so the same row cannot sit in two splits."""
    return df.drop_duplicates().reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = SEED):
    """Stratified 70 / 15 / 15 split into training, validation and test sets."""
    X, y = df[FEATURES], df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.15 / 0.85, stratify=y_dev, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor() -> ColumnTransformer:
    """log1p + standardise skewed counts and durations, standardise rates, one-hot encode categories."""
    skewed = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])
    return ColumnTransformer([
        ("skewed", skewed, SKEWED),
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                      sparse_output=False), CATEGORICAL),
        ("binary", "passthrough", BINARY),
    ])


# --------------------------------------------------------------------------- models
class KerasBinaryClassifier:
    """Small feedforward network for binary classification (TensorFlow / Keras).

    Architecture: input -> Dense(relu) [-> Dropout] ... -> Dense(1, sigmoid).
    Loss: binary cross-entropy. Optimiser: Adam. Early stopping monitors the loss
    on an internal 15% hold-out taken from the data passed to `fit`.
    """

    def __init__(self, hidden=(64, 32), dropout=0.3, learning_rate=1e-3, epochs=60,
                 batch_size=64, patience=6, seed=SEED):
        self.hidden, self.dropout, self.learning_rate = tuple(hidden), dropout, learning_rate
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed
        self.model, self.history = None, None

    def fit(self, X, y, class_weight=None):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        X, y = np.asarray(X, dtype="float32"), np.asarray(y, dtype="float32")
        X_fit, X_stop, y_fit, y_stop = train_test_split(X, y, test_size=0.15, stratify=y,
                                                        random_state=self.seed)
        layers = [tf.keras.layers.Input(shape=(X.shape[1],))]
        for units in self.hidden:
            layers.append(tf.keras.layers.Dense(units, activation="relu"))
            if self.dropout > 0:
                layers.append(tf.keras.layers.Dropout(self.dropout))
        layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
        self.model = tf.keras.Sequential(layers)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(self.learning_rate),
                           loss="binary_crossentropy")
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                restore_best_weights=True)
        self.history = self.model.fit(X_fit, y_fit, validation_data=(X_stop, y_stop),
                                      epochs=self.epochs, batch_size=self.batch_size,
                                      class_weight=class_weight, callbacks=[stop], verbose=0).history
        return self

    def predict_proba(self, X):
        p = self.model.predict(np.asarray(X, dtype="float32"), verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def export_weights(self):
        """Weights as plain arrays, so the web app can run the network with NumPy only."""
        return [w for w in self.model.get_weights()]


def build_model(name: str, params: dict, seed: int = SEED, balanced: bool = False):
    if name == "Logistic Regression":
        return LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed,
                                  class_weight="balanced" if balanced else None, **params)
    if name == "Random Forest":
        return RandomForestClassifier(n_jobs=-1, random_state=seed,
                                      class_weight="balanced" if balanced else None, **params)
    if name == "ANN":
        return KerasBinaryClassifier(seed=seed, **params)
    raise ValueError(name)


# --------------------------------------------------------------------------- evaluation
def metrics_from_proba(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def fit_eval(name, params, X_train, y_train, X_eval, y_eval, strategy="none", seed=SEED,
             return_objects=False):
    """Fit one model on the training portion and score it on the evaluation portion.

    `strategy` is the class-imbalance treatment, applied to the training portion only:
    none, class_weight, random_oversampling or smote.
    """
    pre = make_preprocessor()
    start = time.perf_counter()
    Xt = pre.fit_transform(X_train)
    yt = np.asarray(y_train)
    if strategy == "random_oversampling":
        from imblearn.over_sampling import RandomOverSampler
        Xt, yt = RandomOverSampler(random_state=seed).fit_resample(Xt, yt)
    elif strategy == "smote":
        from imblearn.over_sampling import SMOTE
        Xt, yt = SMOTE(random_state=seed).fit_resample(Xt, yt)
    balanced = strategy == "class_weight"
    model = build_model(name, params, seed=seed, balanced=balanced)
    if name == "ANN":
        weights = None
        if balanced:
            pos = yt.mean()
            weights = {0: 0.5 / (1 - pos), 1: 0.5 / pos}
        model.fit(Xt, yt, class_weight=weights)
    else:
        model.fit(Xt, yt)
    fit_seconds = time.perf_counter() - start
    proba = model.predict_proba(pre.transform(X_eval))[:, 1]
    out = metrics_from_proba(np.asarray(y_eval), proba)
    out.update({"fit_seconds": fit_seconds, "n_train": int(len(yt))})
    if return_objects:
        return out, pre, model, proba
    return out


# --------------------------------------------------------------------------- experiment log
LOG_COLUMNS = ["timestamp", "stage", "model", "strategy", "seed", "train_fraction", "n_train", "params",
               "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn",
               "fit_seconds", "note"]


def log_trial(stage, model, params, metrics, note="", strategy="none", seed=SEED, extra=None):
    """Append one dated trial to results/experiment_log.csv and return the row.

    The column set is fixed (LOG_COLUMNS) so the file stays a regular table
    whichever stage wrote the row; values that do not apply are left empty.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    row = dict.fromkeys(LOG_COLUMNS, "")
    row.update({"timestamp": datetime.now().isoformat(timespec="seconds"), "stage": stage, "model": model,
                "strategy": strategy, "seed": seed, "train_fraction": 1.0,
                "params": json.dumps(params, sort_keys=True, default=str), "note": note})
    row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items() if k in row})
    if extra:
        row.update({k: v for k, v in extra.items() if k in row})
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(LOG_PATH, mode="a", index=False, header=not LOG_PATH.exists())
    return row


def clear_stage(*stages):
    """Remove earlier rows of the given stages from the log, so re-running a notebook does not duplicate trials."""
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        log[~log.stage.isin(stages)].to_csv(LOG_PATH, index=False)


def load_best() -> dict:
    """Hyperparameters selected in notebook 03 (results/best_params.json)."""
    best = json.loads((RESULTS / "best_params.json").read_text())
    best["ANN"]["hidden"] = tuple(best["ANN"]["hidden"])
    return best


def reset_outputs():
    FIGURES.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        os.replace(LOG_PATH, RESULTS / f"experiment_log_previous_{datetime.now():%Y%m%d_%H%M%S}.csv")


# --------------------------------------------------------------------------- search spaces
GRIDS = {
    "Logistic Regression": [{"C": c, "penalty": p} for p in ("l1", "l2") for c in (0.01, 0.1, 1.0, 10.0)],
    "Random Forest": [{"n_estimators": n, "max_depth": d, "min_samples_leaf": m}
                      for n in (100, 300) for d in (6, 12, None) for m in (1, 5)],
    "ANN": [{"hidden": h, "dropout": dr, "learning_rate": lr}
            for h in ((32,), (64, 32), (128, 64)) for dr in (0.0, 0.3) for lr in (1e-3, 3e-3)],
}
