"""Parts of the federated runtime that need no simulation."""

import argparse

import numpy as np
import pytest
import torch

from fl import data
from fl.config import Fault, RunConfig
from fl.model import initial_model, train, weights_sha256
from fl.run import parse_fault
from fl.strategy import select_clients


@pytest.mark.parametrize("method", ["iid", "dirichlet"])
def test_each_sample_goes_to_exactly_one_client(method):
    labels = np.repeat(np.arange(10), 100)
    parts = data.partition(labels, 5, method, 0.5, seed=1)
    assert sorted(np.concatenate(parts)) == list(range(1000))


def test_partition_is_repeatable_and_respects_the_limit():
    labels = np.repeat(np.arange(10), 100)
    first, second = (data.partition(labels, 4, "dirichlet", 0.5, 3, max_samples=300) for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert sum(map(len, first)) == 300


def test_dirichlet_clients_differ_more_than_iid_clients():
    labels = np.repeat(np.arange(10), 100)

    def spread(method):
        parts = data.partition(labels, 5, method, 0.3, seed=1)
        return np.std([np.bincount(labels[p], minlength=10) / len(p) for p in parts], axis=0).mean()

    assert spread("dirichlet") > 2 * spread("iid")


def test_training_is_repeatable():
    images, labels = data.load("synthetic", True)

    def trained_hash(seed):
        model = initial_model(0)
        train(model, images[:64], labels[:64], 1, 32, 0.01, seed)
        return weights_sha256({k: v.numpy() for k, v in model.state_dict().items()})

    assert trained_hash(1) == trained_hash(1)
    assert trained_hash(1) != trained_hash(2)


def test_hash_covers_names_shapes_and_values():
    base = {"w": np.arange(4, dtype=np.float32)}
    variants = [{"v": base["w"]}, {"w": base["w"].reshape(2, 2)}, {"w": base["w"] + 1},
                {"w": base["w"].astype(np.float64)}]
    assert len({weights_sha256(v) for v in [base, *variants]}) == 5


def test_client_selection_is_repeatable_and_varies():
    config = RunConfig("x", num_clients=6, clients_per_round=3)
    rounds = [select_clients(config, r) for r in range(1, 11)]
    assert rounds == [select_clients(config, r) for r in range(1, 11)]
    assert all(len(set(r)) == 3 for r in rounds) and len({tuple(r) for r in rounds}) > 1


def test_fault_text_is_parsed():
    assert parse_fault("client-3:6,7:slow:4") == Fault("client-3", (6, 7), "slow", 4.0)
    for bad in ("client-3", "client-3:x:slow", "client-3:1:explode", "client-3:1:slow:0.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_fault(bad)


@pytest.mark.parametrize("settings", [
    {"faults": (Fault("client-9", (1,), "slow"),)},
    {"faults": (Fault("client-1", (1,), "slow"), Fault("client-1", (1, 2), "disconnect"))},
    {"clients_per_round": 6}, {"dataset": "MNIST"}, {"partition": "random"},
])
def test_bad_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        RunConfig("x", **settings)
