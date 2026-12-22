"""Flower client: trains on its own partition. Raw data never leaves it."""

import functools
import time

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fl import data
from fl.config import client_ids
from fl.model import SmallCNN, evaluate, train

VALIDATION_SHARE = 0.1

app = ClientApp()


class ClientDisconnected(RuntimeError):
    """Raised by an injected disconnect fault."""


@functools.lru_cache(maxsize=1)
def warm_up():
    """Run one untimed step per worker process.

    PyTorch's first step is several times slower, which would make healthy
    clients look like stragglers.
    """
    train(SmallCNN(), torch.zeros(32, 3, 32, 32, dtype=torch.uint8), torch.zeros(32, dtype=torch.long),
          epochs=2, batch_size=16, learning_rate=0.0, seed=0)


def client_index(context):
    return int(context.node_config["partition-id"])


@app.query()
def enrol(message: Message, context: Context) -> Message:
    """Tell the server this node's client ID, so failures can be attributed."""
    client_id = client_ids(int(context.node_config["num-partitions"]))[client_index(context)]
    return Message(RecordDict({"client": ConfigRecord({"client-id": client_id})}), reply_to=message)


@app.train()
def train_round(message: Message, context: Context) -> Message:
    config = message.content["config"]
    index = client_index(context)
    torch.set_num_threads(int(config["threads"]))

    images, labels = data.load(config["dataset"], True)
    mine = data.partition(labels, int(context.node_config["num-partitions"]), config["partition"],
                          config["alpha"], config["seed"], config["train-samples"] or None)[index]
    # `mine` is sorted by position in the shuffled dataset, so the tail is not one class.
    held_out = max(1, int(len(mine) * VALIDATION_SHARE))
    fit, check = mine[:-held_out], mine[-held_out:]

    model = SmallCNN()
    model.load_state_dict(message.content["arrays"].to_torch_state_dict())

    warm_up()
    fault, factor = config["fault-kind"], config["fault-factor"]
    started = time.perf_counter()
    loss = train(model, images[fit], labels[fit], config["local-epochs"], config["batch-size"],
                 config["learning-rate"], seed=config["seed"] * 1_000_003 + config["server-round"] * 1009 + index)
    if fault == "slow":
        time.sleep((time.perf_counter() - started) * (factor - 1))
    training_time = time.perf_counter() - started
    _, accuracy = evaluate(model, images[check], labels[check])

    if fault == "disconnect":
        raise ClientDisconnected("injected disconnect")

    arrays = ArrayRecord(model.state_dict())
    megabytes = sum(len(a.data) for a in arrays.values()) / 1e6
    started = time.perf_counter()
    time.sleep(megabytes / config["link-mb-s"] * (factor if fault == "network" else 1))
    upload_time = time.perf_counter() - started

    metrics = MetricRecord({"num-examples": len(fit), "loss": loss, "accuracy-percent": accuracy,
                            "training-time-s": training_time, "upload-time-s": upload_time,
                            "upload-mb": megabytes})
    return Message(RecordDict({"arrays": arrays, "metrics": metrics}), reply_to=message)
