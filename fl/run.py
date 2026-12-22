"""Run a federated training experiment in simulation.

Example:
  python -m fl.run --clients 5 --rounds 10
  python -m fl.run --fault client-3:6,7:slow:4 --fault client-2:4:disconnect
"""

import argparse
import os
import pathlib
import platform
from datetime import datetime

# Flower and Ray report usage statistics by default. Set before importing them.
os.environ["FLWR_TELEMETRY_ENABLED"] = "0"
os.environ["RAY_USAGE_STATS_ENABLED"] = "0"

import flwr
import torch
from flwr.app import MetricRecord
from flwr.serverapp import ServerApp
from flwr.simulation import run_simulation

from fl import data
from fl.client_app import app as client_app
from fl.config import Fault, RunConfig
from fl.model import SmallCNN, evaluate, initial_model
from fl.recorder import RUNS_DIR, RunRecorder
from fl.strategy import LineageFedAvg, enrol_clients, initial_arrays

ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_fault(text):
    """client-3:6,7:slow:4 -> client-3 trains 4 times slower in rounds 6 and 7."""
    try:
        client, rounds, kind, *factor = text.split(":")
        return Fault(client, tuple(int(r) for r in rounds.split(",")), kind, *map(float, factor))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(f"{text}: {error}") from error


def run(config, runs_dir=RUNS_DIR):
    """Train, and return the folder that holds the run's history."""
    if config.dataset == "CIFAR-100":
        data.download()
    cpus = os.cpu_count() or 1
    parallel = min(config.clients_per_round, max(1, cpus // 2))
    threads = max(1, (cpus - 1) // parallel)
    recorder = RunRecorder(config, {"python": platform.python_version(), "flwr": flwr.__version__,
                                    "torch": torch.__version__}, runs_dir)
    test_images, test_labels = data.load(config.dataset, False)
    server_app = ServerApp()

    @server_app.main()
    def main(grid, context):
        clients = enrol_clients(grid, config.num_clients)
        arrays = initial_arrays(initial_model(config.seed))
        strategy = LineageFedAvg(config, recorder, clients, arrays, threads)
        model = SmallCNN()

        def evaluate_global(round_num, current):
            model.load_state_dict(current.to_torch_state_dict())
            loss, accuracy = evaluate(model, test_images, test_labels)
            if round_num:
                strategy.finish_round(loss, accuracy)
            return MetricRecord({"loss": loss, "accuracy-percent": accuracy})

        strategy.start(grid, arrays, num_rounds=config.num_rounds, timeout=config.round_timeout_s,
                       evaluate_fn=evaluate_global)

    # Simulated clients run in Ray worker processes, which must be able to import `fl`.
    paths = [str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    run_simulation(server_app, client_app, num_supernodes=config.num_clients, backend_config={
        "init_args": {"num_cpus": parallel * threads, "include_dashboard": False},
        "client_resources": {"num_cpus": threads, "num_gpus": 0.0}})
    return recorder.path


def main():
    defaults = RunConfig("defaults")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default=datetime.now().strftime("exp-%Y%m%d-%H%M%S"))
    parser.add_argument("--dataset", default=defaults.dataset, choices=["CIFAR-100", "synthetic"])
    parser.add_argument("--clients", type=int, default=defaults.num_clients)
    parser.add_argument("--clients-per-round", type=int, default=defaults.clients_per_round)
    parser.add_argument("--rounds", type=int, default=defaults.num_rounds)
    parser.add_argument("--partition", default=defaults.partition, choices=["iid", "dirichlet"])
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--samples", type=int, help="use only this many training images")
    parser.add_argument("--epochs", type=int, default=defaults.local_epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--fault", type=parse_fault, action="append", default=[],
                        metavar="CLIENT:ROUNDS:KIND[:FACTOR]", help="slow, network or disconnect")
    a = parser.parse_args()
    try:
        config = RunConfig(a.experiment, a.dataset, a.clients, a.rounds, a.clients_per_round, a.partition,
                           a.alpha, a.samples, a.epochs, seed=a.seed, faults=tuple(a.fault))
    except ValueError as error:
        parser.error(str(error))
    print(f"History written to {run(config)}")


if __name__ == "__main__":
    main()
