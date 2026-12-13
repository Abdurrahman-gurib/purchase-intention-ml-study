"""Web application for the SIS 6117 group assignment.

Shows the study results, the full experiment log and a live prediction form.
The experiment log and every prediction are stored in PostgreSQL (DATABASE_URL);
without that variable the app falls back to a local SQLite file for development.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory, url_for
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
FIGURES = RESULTS / "figures"

SKEWED = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
          "ProductRelated", "ProductRelated_Duration", "PageValues"]
NUMERIC = ["BounceRates", "ExitRates", "SpecialDay"]
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
FEATURES = SKEWED + NUMERIC + CATEGORICAL + ["Weekend"]

FIELDS = [
    # name, label, kind, default, help / options
    ("Administrative", "Administrative pages visited", "int", 2, "Account and settings pages"),
    ("Administrative_Duration", "Time on administrative pages (s)", "float", 40, ""),
    ("Informational", "Informational pages visited", "int", 0, "Contact, about and policy pages"),
    ("Informational_Duration", "Time on informational pages (s)", "float", 0, ""),
    ("ProductRelated", "Product pages visited", "int", 18, ""),
    ("ProductRelated_Duration", "Time on product pages (s)", "float", 600, ""),
    ("BounceRates", "Average bounce rate of pages visited", "float", 0.003, "Between 0 and 0.2"),
    ("ExitRates", "Average exit rate of pages visited", "float", 0.025, "Between 0 and 0.2"),
    ("PageValues", "Average page value", "float", 0, "Google Analytics page value; 0 for most sessions"),
    ("SpecialDay", "Closeness to a special day", "float", 0, "0 to 1"),
    ("Month", "Month", "choice", "Nov", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
    ("VisitorType", "Visitor type", "choice", "Returning_Visitor", ["Returning_Visitor", "New_Visitor", "Other"]),
    ("OperatingSystems", "Operating system code", "choice", "2", [str(i) for i in range(1, 9)]),
    ("Browser", "Browser code", "choice", "2", [str(i) for i in range(1, 14)]),
    ("Region", "Region code", "choice", "1", [str(i) for i in range(1, 10)]),
    ("TrafficType", "Traffic source code", "choice", "2", [str(i) for i in range(1, 21)]),
    ("Weekend", "Weekend session", "choice", "0", ["0", "1"]),
]
PRESETS = {
    "browsing": {"label": "Short browsing session", "values": {"Administrative": 0, "Administrative_Duration": 0, "ProductRelated": 4,
                 "ProductRelated_Duration": 60, "BounceRates": 0.05, "ExitRates": 0.1, "PageValues": 0, "Month": "May"}},
    "engaged": {"label": "Engaged session, no page value", "values": {"Administrative": 4, "Administrative_Duration": 90, "ProductRelated": 45,
                "ProductRelated_Duration": 1800, "BounceRates": 0.002, "ExitRates": 0.015, "PageValues": 0, "Month": "Nov"}},
    "intent": {"label": "High-intent session", "values": {"Administrative": 3, "Administrative_Duration": 70, "ProductRelated": 38,
               "ProductRelated_Duration": 1500, "BounceRates": 0.0, "ExitRates": 0.012, "PageValues": 35, "Month": "Nov",
               "VisitorType": "New_Visitor"}},
}


# --------------------------------------------------------------------------- database
class Base(DeclarativeBase):
    pass


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[str] = mapped_column(String(32))
    stage: Mapped[str] = mapped_column(String(32), index=True)
    model: Mapped[str] = mapped_column(String(40), index=True)
    strategy: Mapped[str] = mapped_column(String(32))
    seed: Mapped[int] = mapped_column(Integer)
    params: Mapped[str] = mapped_column(Text)
    train_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_train: Mapped[int | None] = mapped_column(Integer, nullable=True)
    accuracy: Mapped[float] = mapped_column(Float)
    precision: Mapped[float] = mapped_column(Float)
    recall: Mapped[float] = mapped_column(Float)
    f1: Mapped[float] = mapped_column(Float)
    roc_auc: Mapped[float] = mapped_column(Float)
    pr_auc: Mapped[float] = mapped_column(Float)
    fit_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    inputs: Mapped[str] = mapped_column(Text)
    p_logistic: Mapped[float] = mapped_column(Float)
    p_forest: Mapped[float] = mapped_column(Float)
    p_ann: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(20))


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        return f"sqlite:///{ROOT / 'app' / 'local.db'}"
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


engine = create_engine(database_url(), pool_pre_ping=True)


def seed_experiment_log():
    """Load results/experiment_log.csv into the database once."""
    Base.metadata.create_all(engine)
    path = RESULTS / "experiment_log.csv"
    with Session(engine) as s:
        if s.scalar(select(func.count(ExperimentRun.id))) or not path.exists():
            return
        df = pd.read_csv(path)
        cols = {c.name for c in ExperimentRun.__table__.columns} - {"id"}
        for rec in df.to_dict("records"):
            row = {k: (None if pd.isna(v) else v) for k, v in rec.items() if k in cols}
            row.setdefault("note", "")
            s.add(ExperimentRun(**row))
        s.commit()


# --------------------------------------------------------------------------- models
class Models:
    def __init__(self):
        d = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
        self.lr = joblib.load(d / "logistic_regression.joblib")
        self.rf = joblib.load(d / "random_forest.joblib")
        self.ann = joblib.load(d / "ann.joblib")

    @staticmethod
    def _ann_forward(x, weights):
        """Forward pass of the trained network: ReLU hidden layers, sigmoid output."""
        a = x
        pairs = list(zip(weights[0::2], weights[1::2]))
        for i, (w, b) in enumerate(pairs):
            z = a @ w + b
            a = 1.0 / (1.0 + np.exp(-z)) if i == len(pairs) - 1 else np.maximum(z, 0.0)
        return a.ravel()

    def predict_frame(self, X: pd.DataFrame) -> dict:
        """Probability of purchase for every row of X, from each of the three models."""
        X = X[FEATURES]
        return {"Logistic Regression": self.lr["model"].predict_proba(self.lr["pre"].transform(X))[:, 1],
                "Random Forest": self.rf["model"].predict_proba(self.rf["pre"].transform(X))[:, 1],
                "ANN": self._ann_forward(self.ann["pre"].transform(X).astype("float32"), self.ann["weights"])}

    def predict(self, row: dict) -> dict:
        return {k: float(v[0]) for k, v in self.predict_frame(pd.DataFrame([row])).items()}


# Features that can be varied in the explorer: name -> (label, minimum, maximum, integer?)
VARY = {"PageValues": ("Average page value", 0, 100, False), "ProductRelated": ("Product pages visited", 0, 200, True),
        "ProductRelated_Duration": ("Time on product pages (s)", 0, 6000, False), "ExitRates": ("Average exit rate", 0, 0.2, False),
        "BounceRates": ("Average bounce rate", 0, 0.2, False), "Administrative": ("Administrative pages visited", 0, 20, True)}


def load_test_sessions() -> pd.DataFrame:
    """The held-out test sessions written by notebook 02 (data/processed/test.csv)."""
    path = ROOT / "data" / "processed" / "test.csv"
    if not path.exists():
        return pd.DataFrame(columns=FEATURES + ["Revenue"])
    df = pd.read_csv(path)
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df.reset_index(drop=True)


def parse_inputs(source) -> dict:
    row = {}
    for name, _label, kind, default, _extra in FIELDS:
        raw = source.get(name, default)
        try:
            if kind == "int":
                row[name] = max(0, int(float(raw)))
            elif kind == "float":
                row[name] = max(0.0, float(raw))
            else:
                options = _extra
                value = str(raw)
                if value not in options:
                    raise ValueError(f"{name}: '{value}' is not a valid option")
                row[name] = int(value) if name == "Weekend" else value
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid value for {name}: {raw!r}") from exc
    return row


def read_json(name, default):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else default


def read_csv(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


# --------------------------------------------------------------------------- application
def create_app() -> Flask:
    app = Flask(__name__)
    seed_experiment_log()
    models = Models()

    @app.context_processor
    def inject():
        return {"db_kind": engine.dialect.name}

    @app.get("/")
    def home():
        final = read_csv("final_test_results.csv")
        with Session(engine) as s:
            runs = s.scalar(select(func.count(ExperimentRun.id)))
            preds = s.scalar(select(func.count(Prediction.id)))
        chart = {"models": final.model.tolist(),
                 "metrics": {m: final[m].round(4).tolist() for m in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}}
        return render_template("home.html", eda=read_json("eda_summary.json", {}), final=final.to_dict("records"),
                               best=read_json("best_params.json", {}), chart=chart, runs=runs, preds=preds)

    @app.get("/data")
    def data_page():
        numeric = read_csv("eda_numeric_summary.csv")
        numeric = numeric.rename(columns={numeric.columns[0]: "feature"}) if len(numeric) else numeric
        outliers = read_csv("eda_outliers.csv")
        share = dict(zip(outliers.iloc[:, 0], outliers.iloc[:, 1])) if len(outliers) else {}
        return render_template("data.html", eda=read_json("eda_summary.json", {}), numeric=numeric.to_dict("records"), share=share)

    @app.get("/models")
    def models_page():
        tuning = read_csv("tuning_results.csv")
        final = read_csv("final_test_results.csv")
        importance = read_csv("rf_feature_importance.csv")
        importance.columns = ["feature", "importance"]
        top = importance.head(12)
        groups = []
        for name in final.model.tolist():
            sub = tuning[tuning.model == name].sort_values("f1", ascending=False)
            groups.append({"model": name, "rows": sub.to_dict("records")})
        chart = {"features": top.feature.tolist(), "importance": top.importance.round(4).tolist(),
                 "tuning": {g["model"]: [round(r["f1"], 4) for r in g["rows"]] for g in groups}}
        return render_template("models.html", groups=groups, best=read_json("best_params.json", {}), chart=chart)

    @app.get("/research-questions")
    def research_questions():
        rq1 = read_csv("rq1_summary.csv")
        rq2 = read_csv("rq2_summary.csv")
        tests = read_csv("rq2_paired_tests.csv")
        names = ["Logistic Regression", "Random Forest", "ANN"]
        strategies = ["none", "class_weight", "random_oversampling", "smote"]
        chart = {"models": names, "strategies": strategies,
                 "rq1": {m: [{"x": float(r.n_train), "y": round(float(r.f1_mean), 4), "sd": round(float(r.f1_sd), 4),
                              "t": round(float(r.fit_seconds_mean), 3)} for r in rq1[rq1.model == m].sort_values("n_train").itertuples()] for m in names},
                 "rq2": {metric: {st: [round(float(rq2[(rq2.model == m) & (rq2.strategy == st)][metric + "_mean"].iloc[0]), 4) for m in names]
                                  for st in strategies} for metric in ("precision", "recall", "f1", "pr_auc")}}
        return render_template("rq.html", rq1=rq1.to_dict("records"), rq2=rq2.to_dict("records"), chart=chart,
                               tests=tests[tests.metric == "f1"].to_dict("records") if len(tests) else [])

    @app.get("/experiments")
    def experiments():
        stage, model = request.args.get("stage", ""), request.args.get("model", "")
        page = max(1, request.args.get("page", 1, type=int))
        per_page = 25
        with Session(engine) as s:
            q = select(ExperimentRun)
            if stage:
                q = q.where(ExperimentRun.stage == stage)
            if model:
                q = q.where(ExperimentRun.model == model)
            total = s.scalar(select(func.count()).select_from(q.subquery()))
            rows = s.scalars(q.order_by(ExperimentRun.id).offset((page - 1) * per_page).limit(per_page)).all()
            stages = s.scalars(select(ExperimentRun.stage).distinct().order_by(ExperimentRun.stage)).all()
            names = s.scalars(select(ExperimentRun.model).distinct().order_by(ExperimentRun.model)).all()
        return render_template("experiments.html", rows=rows, total=total, page=page, pages=max(1, -(-total // per_page)),
                               stage=stage, model=model, stages=stages, names=names)

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        values = {name: default for name, _l, _k, default, _e in FIELDS}
        preset = request.args.get("preset")
        if preset in PRESETS:
            values.update(PRESETS[preset]["values"])
        result, error = None, None
        if request.method == "POST":
            values.update(request.form.to_dict())
            try:
                row = parse_inputs(request.form)
                result = store_prediction(models, row)
            except ValueError as exc:
                error = str(exc)
        return render_template("predict.html", fields=FIELDS, values=values, presets=PRESETS, result=result, error=error)

    test_sessions = load_test_sessions()

    @app.get("/explore")
    def explore():
        return render_template("explore.html", vary=VARY, n_test=len(test_sessions),
                               n_pos=int(test_sessions.Revenue.sum()) if len(test_sessions) else 0)

    @app.get("/api/test-sessions")
    def api_test_sessions():
        label = request.args.get("label", 1, type=int)
        ids = test_sessions.index[test_sessions.Revenue == label].tolist()[:200]
        return jsonify({"label": label, "ids": ids, "available": int((test_sessions.Revenue == label).sum())})

    @app.get("/api/explore")
    def api_explore():
        sid = request.args.get("id", type=int)
        feature = request.args.get("feature", "PageValues")
        if sid is None or sid not in test_sessions.index or feature not in VARY:
            return jsonify({"error": "unknown session or feature"}), 400
        row = test_sessions.loc[sid]
        _label, lo, hi, is_int = VARY[feature]
        hi = max(hi, float(row[feature]))
        grid = np.linspace(lo, hi, 41)
        if is_int:
            grid = np.unique(np.round(grid))
        frame = pd.DataFrame([row[FEATURES]] * len(grid)).reset_index(drop=True)
        frame[feature] = grid
        curve = models.predict_frame(frame)
        now = models.predict_frame(pd.DataFrame([row[FEATURES]]))
        return jsonify({"id": sid, "actual": int(row.Revenue), "feature": feature, "value": float(row[feature]),
                        "x": [round(float(v), 4) for v in grid],
                        "curve": {k: [round(float(v), 4) for v in vals] for k, vals in curve.items()},
                        "probabilities": {k: round(float(v[0]), 4) for k, v in now.items()},
                        "inputs": {k: (v.item() if hasattr(v, "item") else v) for k, v in row[FEATURES].items()}})

    @app.get("/predictions")
    def predictions():
        with Session(engine) as s:
            rows = s.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(50)).all()
            total = s.scalar(select(func.count(Prediction.id)))
        return render_template("predictions.html", rows=rows, total=total, loads=json.loads)

    @app.post("/api/predict")
    def api_predict():
        try:
            row = parse_inputs(request.get_json(force=True, silent=True) or {})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(store_prediction(models, row))

    @app.get("/api/health")
    def health():
        with Session(engine) as s:
            runs = s.scalar(select(func.count(ExperimentRun.id)))
            preds = s.scalar(select(func.count(Prediction.id)))
        return jsonify({"status": "ok", "database": engine.dialect.name, "experiment_runs": runs, "predictions": preds})

    @app.get("/figures/<path:name>")
    def figure(name):
        if not (FIGURES / name).exists():
            abort(404)
        return send_from_directory(FIGURES, name, max_age=3600)

    @app.get("/download/experiment-log")
    def download_log():
        return send_from_directory(RESULTS, "experiment_log.csv", as_attachment=True)

    return app


def store_prediction(models: Models, row: dict) -> dict:
    probs = models.predict(row)
    votes = sum(p >= 0.5 for p in probs.values())
    decision = "Purchase" if votes >= 2 else "No purchase"
    with Session(engine) as s:
        rec = Prediction(created_at=datetime.now(timezone.utc), inputs=json.dumps(row), p_logistic=probs["Logistic Regression"],
                         p_forest=probs["Random Forest"], p_ann=probs["ANN"], decision=decision)
        s.add(rec)
        s.commit()
        pid = rec.id
    return {"id": pid, "probabilities": {k: round(v, 4) for k, v in probs.items()}, "votes_for_purchase": int(votes), "decision": decision}


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
