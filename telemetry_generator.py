"""
FedLineage — labelled telemetry generator for straggler detection.

Simulates many independent FL runs with the same columns as data/clients.csv.
Each client has a hidden fault severity (0 = fine, 1 = peak fault) that drives
its noisy telemetry. A row is a straggler when severity >= STRAGGLER_SEVERITY,
so labels are never computed from the telemetry the model sees.

Healthy look-alikes (slow hardware, large batches, busy CPUs, network blips)
are included so that no single metric is enough to separate the classes.

Run:  python telemetry_generator.py --runs 400
"""

import argparse
import os

import numpy as np
import pandas as pd

SEED = 42
OUTPUT_PATH = os.path.join("data", "straggler_telemetry.csv")
STRAGGLER_SEVERITY = 0.5
FAULT_PROBABILITY = 0.25  # chance that a client suffers one fault in a run

# Effect at severity 1: added CPU / memory points, fraction of bandwidth lost,
# training time multiplier increase, added loss.
FAULTS = {
    "cpu_contention":  {"cpu": 30, "mem": 6,  "bw": 0.05, "time": 1.3, "loss": 0.12},
    "memory_pressure": {"cpu": 10, "mem": 26, "bw": 0.05, "time": 1.1, "loss": 0.15},
    "network":         {"cpu": 2,  "mem": 2,  "bw": 0.75, "time": 0.9, "loss": 0.10},
    "combined":        {"cpu": 30, "mem": 25, "bw": 0.80, "time": 1.5, "loss": 0.33},
}


def fault_severity(rng, num_rounds):
    """One fault that ramps up, holds, then recovers."""
    severity = np.zeros(num_rounds)
    start = rng.integers(1, num_rounds)
    peak = rng.uniform(0.35, 1.0)  # some faults never become stragglers
    ramp = np.linspace(0, peak, rng.integers(1, 4) + 1)[1:]
    hold = np.full(rng.integers(0, 4), peak)
    recovery = np.linspace(peak, 0, rng.integers(1, 3) + 1)[1:]
    shape = np.concatenate([ramp, hold, recovery])[: num_rounds - start]
    severity[start:start + len(shape)] = shape
    return severity


def simulate_client(rng, num_rounds, run_time, run_loss):
    progress = np.linspace(0, 1, num_rounds)

    # Persistent hardware / data differences between clients.
    speed = rng.lognormal(0, 0.12)
    if rng.random() < 0.12:
        speed *= rng.uniform(1.4, 1.9)  # slow hardware, but healthy
    cpu = rng.uniform(45, 75) + rng.normal(0, 3, num_rounds)
    mem = rng.uniform(50, 75) + rng.normal(0, 2.5, num_rounds)
    bw = rng.uniform(5, 11) * rng.lognormal(0, 0.06, num_rounds)
    time = run_time * speed * rng.lognormal(0, 0.06, num_rounds)
    loss = run_loss + rng.normal(0, 0.03) - 0.05 * progress + rng.normal(0, 0.015, num_rounds)

    # Healthy one-round events that resemble part of a fault.
    big_batch = rng.random(num_rounds) < 0.04
    time = np.where(big_batch, time * rng.uniform(1.3, 1.9, num_rounds), time)
    busy = rng.random(num_rounds) < 0.04
    cpu = np.where(busy, cpu + rng.uniform(12, 28, num_rounds), cpu)
    blip = rng.random(num_rounds) < 0.04
    bw = np.where(blip, bw * rng.uniform(0.35, 0.7, num_rounds), bw)

    severity = np.zeros(num_rounds)
    fault = "none"
    if rng.random() < FAULT_PROBABILITY:
        fault = str(rng.choice(list(FAULTS)))
        severity = fault_severity(rng, num_rounds)
        # Faults of equal severity do not look identical.
        effect = {k: v * rng.uniform(0.75, 1.25) for k, v in FAULTS[fault].items()}
        cpu = cpu + effect["cpu"] * severity
        mem = mem + effect["mem"] * severity
        bw = bw * (1 - np.minimum(effect["bw"], 0.9) * severity)
        time = time * (1 + effect["time"] * severity)
        loss = loss + effect["loss"] * severity

    accuracy = 100 - 38 * loss + rng.normal(0, 0.8, num_rounds)
    return pd.DataFrame({
        "round": np.arange(1, num_rounds + 1),
        "cpu_usage": np.clip(cpu, 5, 100).round(1),
        "memory_usage": np.clip(mem, 5, 100).round(1),
        "network_bandwidth": np.maximum(bw, 0.5).round(1),
        "training_time": time.round(1),
        "local_loss": np.maximum(loss, 0.05).round(3),
        "local_accuracy": np.clip(accuracy, 0, 99).round(1),
        "status": np.where(severity >= STRAGGLER_SEVERITY, "straggler", "healthy"),
        # Ground truth for analysis only; never used as model input.
        "fault_type": np.where(severity > 0, fault, "none"),
        "fault_severity": severity.round(3),
    })


def generate(num_runs=400, seed=SEED):
    rng = np.random.default_rng(seed)
    frames = []
    for run in range(1, num_runs + 1):
        num_clients = rng.integers(5, 16)
        num_rounds = rng.integers(10, 31)
        run_time = rng.uniform(10, 40)
        run_loss = rng.uniform(0.3, 0.6)
        for c in range(1, num_clients + 1):
            df = simulate_client(rng, num_rounds, run_time, run_loss)
            df.insert(0, "client_id", f"C{c}")
            df.insert(0, "run_id", f"RUN{run:04d}")
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", default=OUTPUT_PATH)
    args = parser.parse_args()

    df = generate(args.runs, args.seed)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Runs       : {args.runs}")
    print(f"Rows       : {len(df)}")
    print(f"Stragglers : {(df['status'] == 'straggler').mean():.1%} of rows")
    print(f"Wrote      : {args.output}")


if __name__ == "__main__":
    main()
