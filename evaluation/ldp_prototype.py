"""Early check of hypothesis H2: does straggler detection survive local noise?

Compares ways of releasing telemetry under pure epsilon-local differential
privacy, on simulated runs with known stragglers:

  laplace_all   clip six metrics and add Laplace noise, epsilon split equally
  laplace_two   the same with training time and bandwidth only
  local_flag    each client runs the detector on its own clean readings and
                releases one yes/no answer through randomised response

Epsilon is the budget for ONE record (one client, one round). Over T rounds,
basic composition multiplies it by T.

Run:  python -m evaluation.ldp_prototype   (about a minute)
"""

import json
import pathlib

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, precision_score, recall_score

from straggler_model import METRICS, best_threshold, build_features, fit_model, labels
from telemetry_generator import generate

OUTPUT = pathlib.Path("evaluation") / "ldp_prototype_results.json"
EPSILONS = [1, 4, 8, 16, 32, 64]
RUNS = 160
SEEDS = [0, 1, 2, 3, 4]  # each seed uses a different train/test split and noise
TWO = ["training_time", "network_bandwidth"]

# Clipping ranges are fixed in advance. Deriving them from client data would
# itself leak information.
BOUNDS = {"cpu_usage": (0, 100), "memory_usage": (0, 100), "network_bandwidth": (0, 15),
          "training_time": (0, 150), "local_loss": (0, 2), "local_accuracy": (0, 100)}


def laplace_release(df, metrics, epsilon, rng):
    """Noise scale = range / (epsilon / number of metrics)."""
    noisy = df.copy()
    for m in metrics:
        low, high = BOUNDS[m]
        value = df[m].clip(low, high) + rng.laplace(0, (high - low) * len(metrics) / epsilon, len(df))
        # Clamping the noisy value costs no privacy. Staying above zero keeps ratios finite.
        noisy[m] = value.clip(low + 0.01 * (high - low), high)
    return noisy


def randomised_response(bits, epsilon, rng):
    keep = np.exp(epsilon) / (1 + np.exp(epsilon))
    return np.where(rng.random(len(bits)) < keep, bits, ~bits)


def split(df, seed):
    runs = np.random.default_rng(seed).permutation(df["run_id"].unique())
    a, b = int(0.6 * len(runs)), int(0.75 * len(runs))
    return [df["run_id"].isin(part) for part in (runs[:a], runs[a:b], runs[b:])]


def columns_for(X, metrics, own_only=False):
    return [c for c in X if any(c == m or c.startswith(f"{m}_vs_") for m in metrics)
            and not (own_only and c.endswith("_vs_cohort"))]


def detect(df, X, columns, parts):
    """Train on noisy data too: the server never sees clean readings."""
    train, val, test = parts
    y = labels(df)
    model = fit_model(X.loc[train, columns], y[train])
    threshold = best_threshold(y[val], model.predict_proba(X.loc[val, columns])[:, 1])
    scores = model.predict_proba(X.loc[test, columns])[:, 1]
    return scores, scores >= threshold


def result(method, epsilon, seed, y, flags, scores=None):
    return {"method": method, "epsilon": epsilon, "seed": seed,
            "recall": recall_score(y, flags), "precision": precision_score(y, flags, zero_division=0),
            "average_precision": None if scores is None else average_precision_score(y, scores)}


def run_laplace(df, method, metrics, epsilon, seed):
    parts = split(df, seed)
    noisy = laplace_release(df, metrics, epsilon, np.random.default_rng([seed, epsilon, len(metrics)]))
    X = build_features(noisy)
    scores, flags = detect(df, X, columns_for(X, metrics), parts)
    return result(method, epsilon, seed, labels(df)[parts[2]], flags, scores)


def run_clean(df, seed):
    parts = split(df, seed)
    y, X = labels(df)[parts[2]], build_features(df)
    scores, flags = detect(df, X, columns_for(X, METRICS), parts)
    rows = [result("no_noise", None, seed, y, flags, scores)]
    # A client cannot see the other clients, so it uses only its own history.
    scores, flags = detect(df, X, columns_for(X, METRICS, own_only=True), parts)
    rows.append(result("local_flag_no_noise", None, seed, y, flags, scores))
    for epsilon in EPSILONS:
        for repeat in range(10):
            released = randomised_response(flags, epsilon, np.random.default_rng([seed, epsilon, repeat]))
            rows.append(result("local_flag", epsilon, seed, y, released))
    return rows


def summarise(rows):
    summary = []
    for key in dict.fromkeys((r["method"], r["epsilon"]) for r in rows):
        group = [r for r in rows if (r["method"], r["epsilon"]) == key]
        item = {"method": key[0], "epsilon_per_record": key[1], "repeats": len(group)}
        for metric in ("recall", "precision", "average_precision"):
            values = [r[metric] for r in group if r[metric] is not None]
            if values:
                item[metric] = round(float(np.mean(values)), 3)
                item[f"{metric}_range"] = [round(float(min(values)), 3), round(float(max(values)), 3)]
        summary.append(item)
    return summary


def main():
    df = generate(RUNS)
    jobs = [delayed(run_clean)(df, seed) for seed in SEEDS] + [
        delayed(run_laplace)(df, name, metrics, epsilon, seed)
        for name, metrics in (("laplace_all", METRICS), ("laplace_two", TWO))
        for epsilon in EPSILONS for seed in SEEDS]
    rows = []
    for out in Parallel(n_jobs=6)(jobs):
        rows += out if isinstance(out, list) else [out]
    tests = [split(df, seed)[2] for seed in SEEDS]
    report = {"note": "Simulated telemetry. Epsilon is per record, before composition over rounds.",
              "splits": len(SEEDS),
              "test_rows": sum(int(t.sum()) for t in tests),
              "test_stragglers": sum(int(labels(df)[t].sum()) for t in tests),
              "bounds": BOUNDS, "results": summarise(rows)}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Test rows: {report['test_rows']}, stragglers: {report['test_stragglers']}")
    print(f"{'method':<21}{'epsilon':>8}{'recall':>8}{'precision':>11}")
    for r in report["results"]:
        print(f"{r['method']:<21}{r['epsilon_per_record'] or '-':>8}{r['recall']:>8.3f}{r['precision']:>11.3f}")


if __name__ == "__main__":
    main()
