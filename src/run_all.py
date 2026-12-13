"""Run the whole study from the command line: python src/run_all.py

The notebook notebooks/ml_assignment.ipynb runs the same stages and shows the
tables and figures inline. Use FAST=1 for a reduced smoke test.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlcore import RESULTS, reset_outputs, split  # noqa: E402
from stages import development_set, run_eda, run_final, run_rq1, run_rq2, run_tuning  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    reset_outputs()
    df, summary = run_eda()
    print("EDA", json.dumps(summary))
    splits = split(df)
    print("split sizes", [len(s) for s in splits[:3]])
    tuning, best = run_tuning(splits)
    print("best", best)
    final = run_final(splits, best)
    print(final[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fit_seconds"]].round(3).to_string(index=False))
    dev_X, dev_y = development_set(splits)
    _, rq1 = run_rq1(dev_X, dev_y, best)
    print(rq1.round(3).to_string(index=False))
    _, rq2, tests = run_rq2(dev_X, dev_y, best)
    print(rq2.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s; outputs in {RESULTS}")
