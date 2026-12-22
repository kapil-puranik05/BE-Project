"""FedAvg that records the lineage of every global model."""

import random
import time

from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, RecordDict
from flwr.serverapp.strategy import FedAvg

from fl.config import client_ids
from fl.model import weights_sha256
from fl.recorder import aggregation_event, now


def to_numpy(arrays):
    return {name: array.numpy() for name, array in arrays.items()}


def select_clients(config, round_num):
    """Clients for a round, chosen with a fixed seed. Flower's own sampling cannot be repeated."""
    return sorted(random.Random(f"{config.seed}-{round_num}").sample(
        client_ids(config.num_clients), config.clients_per_round))


def enrol_clients(grid, expected, timeout=120):
    """Ask every node for its client ID. Returns {node_id: client_id}."""
    deadline = time.monotonic() + timeout
    while len(nodes := list(grid.get_node_ids())) < expected:
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {len(nodes)} of {expected} clients connected")
        time.sleep(0.5)
    messages = [Message(RecordDict(), dst_node_id=n, message_type=MessageType.QUERY) for n in nodes]
    replies = list(grid.send_and_receive(messages, timeout=timeout))
    clients = {r.metadata.src_node_id: r.content["client"]["client-id"]
               for r in replies if not r.has_error()}
    if sorted(clients.values()) != sorted(client_ids(expected)):
        raise RuntimeError(f"enrolment failed: {sorted(clients.values())}")
    return clients


class LineageFedAvg(FedAvg):
    """Each global model's parents are the previous model and the aggregated updates."""

    def __init__(self, config, recorder, clients, initial_arrays, threads):
        super().__init__(fraction_evaluate=0.0)
        self.config = config
        self.recorder = recorder
        self.clients = clients
        self.threads = threads
        self.applied_faults = []
        self.round_record = None
        self.model = self._save_model(0, initial_arrays)

    def _save_model(self, version, arrays):
        arrays = to_numpy(arrays)
        self.recorder.checkpoint(version, arrays)
        return {"modelId": f"{self.config.experiment_id}/model-{version}", "version": version,
                "sha256": weights_sha256(arrays)}

    def configure_train(self, server_round, arrays, config, grid):
        c = self.config
        chosen = select_clients(c, server_round)
        nodes = {client: node for node, client in self.clients.items()}
        self.round_record = {"round": server_round, "started_at": now(), "selected": chosen,
                             "base_model": self.model["modelId"]}
        messages = []
        for client in chosen:
            fault = c.fault_for(client, server_round)
            if fault:
                self.applied_faults.append({"client_id": client, "round": server_round,
                                            "kind": fault.kind, "factor": fault.factor})
            settings = ConfigRecord({
                "server-round": server_round, "dataset": c.dataset, "partition": c.partition,
                "alpha": c.alpha, "seed": c.seed, "train-samples": c.train_samples or 0,
                "local-epochs": c.local_epochs, "batch-size": c.batch_size,
                "learning-rate": c.learning_rate, "link-mb-s": c.link_mb_s, "threads": self.threads,
                "fault-kind": fault.kind if fault else "none",
                "fault-factor": float(fault.factor) if fault else 1.0,
            })
            messages.append(Message(RecordDict({"arrays": arrays, "config": settings}),
                                    dst_node_id=nodes[client], message_type=MessageType.TRAIN))
        self.recorder.faults(self.applied_faults)
        return messages

    def aggregate_train(self, server_round, replies):
        # A fixed order makes the floating-point sum, and so the model hash, repeatable.
        replies = sorted(replies, key=lambda r: self.clients[r.metadata.src_node_id])
        good = [r for r in replies if not r.has_error()]
        arrays, metrics = super().aggregate_train(server_round, replies)

        reported = {self.clients[r.metadata.src_node_id]: dict(r.content["metrics"]) for r in good}
        failed = {client: "no reply" for client in self.round_record["selected"] if client not in reported}
        for r in replies:
            if r.has_error():
                failed[self.clients[r.metadata.src_node_id]] = f"error {r.error.code}"
        self.round_record.update(clients=reported, failed=failed, model=None)

        if arrays is None:  # nobody replied: the previous model stays in use
            return arrays, metrics

        total = sum(m["num-examples"] for m in reported.values())
        updates = []
        for r in good:
            client = self.clients[r.metadata.src_node_id]
            updates.append({
                "updateId": f"{self.config.experiment_id}/update-{server_round}-{client}",
                "clientId": client, "baseModelId": self.model["modelId"], "updateType": "full_weights",
                "weight": reported[client]["num-examples"] / total,
                "sha256": weights_sha256(to_numpy(r.content["arrays"]))})
        model = self._save_model(server_round, arrays)
        self.recorder.event(aggregation_event(
            self.config.experiment_id, server_round, self.round_record["started_at"],
            self.round_record["selected"], updates, self.model, model, "FedAvg",
            {"localEpochs": self.config.local_epochs, "batchSize": self.config.batch_size,
             "learningRate": self.config.learning_rate}))
        self.model = model
        self.round_record["model"] = model["modelId"]
        return arrays, metrics

    def finish_round(self, loss, accuracy):
        """Called after the new global model has been evaluated."""
        self.recorder.round({**self.round_record, "ended_at": now(), "global_loss": loss,
                             "global_accuracy_percent": accuracy})


def initial_arrays(model):
    return ArrayRecord(model.state_dict())
