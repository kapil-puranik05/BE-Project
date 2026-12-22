"""
FedLineage — straggler detection model.

Trains a classifier on simulated telemetry and compares it with two simple
training-time rules. Whole runs are held out for testing.

Run:  python telemetry_generator.py
      python straggler_model.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score)

from telemetry_generator import OUTPUT_PATH as TELEMETRY_PATH

SEED = 42
MODEL_PATH = os.path.join("models", "straggler_model.joblib")
METRICS_PATH = os.path.join("data", "straggler_metrics.json")
DEMO_PATH = os.path.join("data", "clients.csv")
RULES = {  # baseline name -> the single feature it thresholds
    "rule_vs_cohort": "training_time_vs_cohort",
    "rule_vs_own_past": "training_time_vs_past",
}
LEARNING_CURVE_RUNS = [5, 10, 25, 50, 100, 200]

METRICS = ["cpu_usage", "memory_usage", "network_bandwidth",
           "training_time", "local_loss", "local_accuracy"]


def build_features(df):
    """Telemetry plus its ratio to the round's cohort and the client's own past.

    Only the current and earlier rounds are used, so this works during a live
    run. Without a run_id column, all rows are treated as one run.
    """
    run = df["run_id"] if "run_id" in df else pd.Series("run", index=df.index)
    ordered = df.assign(_run=run).sort_values(["_run", "client_id", "round"])
    X = ordered[METRICS].astype(float)
    for m in METRICS:
        cohort = ordered.groupby(["_run", "round"])[m].transform("median")
        so_far = ordered.groupby(["_run", "client_id"])[m].expanding().median()
        past = so_far.groupby(level=[0, 1]).shift().droplevel([0, 1])
        X[f"{m}_vs_cohort"] = ordered[m] / cohort
        X[f"{m}_vs_past"] = ordered[m] / past  # NaN in a client's first round
    return X.loc[df.index]


def labels(df):
    return (df["status"] == "straggler").astype(int)


def fit_model(X, y):
    return HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=200, max_leaf_nodes=15,
        l2_regularization=1.0, early_stopping=False, random_state=SEED,
    ).fit(X, y)


def best_threshold(y, scores):
    """Score cut-off with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "average_precision": round(average_precision_score(y, scores), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def predict(df, bundle=None):
    """Return df with straggler_probability and predicted_status columns."""
    bundle = bundle or joblib.load(MODEL_PATH)
    proba = bundle["model"].predict_proba(build_features(df)[bundle["features"]])[:, 1]
    status = np.where(proba >= bundle["threshold"], "straggler", "healthy")
    return df.assign(straggler_probability=proba.round(4), predicted_status=status)


def train(df):
    X, y = build_features(df), labels(df)

    # Split by run: rows from one run are correlated and must stay together.
    runs = np.random.default_rng(SEED).permutation(df["run_id"].unique())
    n_train, n_val = int(0.7 * len(runs)), int(0.15 * len(runs))
    train_runs = runs[:n_train]
    tr = df["run_id"].isin(train_runs)
    va = df["run_id"].isin(runs[n_train:n_train + n_val])
    te = ~(tr | va)

    def fit_and_score(mask):
        model = fit_model(X[mask], y[mask])
        threshold = best_threshold(y[va], model.predict_proba(X[va])[:, 1])
        return model, threshold, evaluate(y[te], model.predict_proba(X[te])[:, 1], threshold)

    model, threshold, model_metrics = fit_and_score(tr)

    rule_metrics = {}
    for name, feature in RULES.items():
        score = X[feature].fillna(1.0)  # no history yet: assume normal
        rule_metrics[name] = evaluate(y[te], score[te], best_threshold(y[va], score[va]))

    curve = []
    for n in [n for n in LEARNING_CURVE_RUNS if n < n_train] + [n_train]:
        mask = df["run_id"].isin(train_runs[:n])
        m = model_metrics if n == n_train else fit_and_score(mask)[2]
        curve.append({"train_runs": n, "train_rows": int(mask.sum()),
                      "f1": m["f1"], "average_precision": m["average_precision"]})

    bundle = {"model": model, "threshold": threshold, "features": list(X.columns)}
    metrics = {
        "note": "Measured on simulated telemetry, not on real FL clients.",
        "rows": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
        "test_straggler_rate": round(float(y[te].mean()), 4),
        "model": model_metrics,
        **rule_metrics,
        "learning_curve": curve,
    }
    return bundle, metrics


def main():
    if not os.path.exists(TELEMETRY_PATH):
        raise SystemExit(f"{TELEMETRY_PATH} not found. Run: python telemetry_generator.py")
    bundle, metrics = train(pd.read_csv(TELEMETRY_PATH))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Rows       : {metrics['rows']}")
    print("\nHeld-out runs    precision  recall     F1     AP")
    for name in ("model", *RULES):
        m = metrics[name]
        print(f"{name:<19}{m['precision']:>7.3f}{m['recall']:>8.3f}"
              f"{m['f1']:>7.3f}{m['average_precision']:>7.3f}")
    print("\nEffect of more training data:")
    for p in metrics["learning_curve"]:
        print(f"  {p['train_runs']:>4} runs ({p['train_rows']:>6} rows)  F1 {p['f1']:.3f}  AP {p['average_precision']:.3f}")

    if os.path.exists(DEMO_PATH):
        demo = predict(pd.read_csv(DEMO_PATH), bundle)
        flagged = demo[demo["predicted_status"] == "straggler"]
        print(f"\nFlagged in {DEMO_PATH}:")
        print(flagged[["client_id", "round", "status", "straggler_probability"]]
              .to_string(index=False) if len(flagged) else "  none")
    print(f"\nWrote      : {MODEL_PATH}, {METRICS_PATH}")


if __name__ == "__main__":
    main()
