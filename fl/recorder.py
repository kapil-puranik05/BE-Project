"""Writes the history of a run to disk.

runs/<experiment_id>/
  config.json        settings and software versions
  events.jsonl       one OpenLineage FL event per aggregation (contracts/fl_event.schema.json)
  rounds.jsonl       per-round metrics, failures and timing
  faults.json        injected faults; ground truth, kept apart from the observations
  checkpoints/       every global model, so an earlier version can be restored
"""

import json
import os
import pathlib
import uuid
from datetime import datetime, timezone

import numpy as np

from contracts.validation import fl_event_problems
from fl.model import weights_sha256

PRODUCER = "https://github.com/kapil-puranik05/BE-Project"
FACET = {"_producer": PRODUCER,
         "_schemaURL": "https://fedlineage.invalid/schemas/1-0-0/fl_event.schema.json"}
RUNS_DIR = pathlib.Path("runs")


def now():
    return datetime.now(timezone.utc).isoformat()


def load_checkpoint(path, expected_sha256):
    """Read a global model and confirm that it is the recorded one."""
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if weights_sha256(arrays) != expected_sha256:
        raise ValueError(f"{path} does not match its recorded hash")
    return arrays


def _dataset(name, facet, content):
    return {"namespace": "fedlineage", "name": name, "facets": {facet: {**FACET, **content}}}


def aggregation_event(experiment_id, round_num, started, selected, updates, previous, model, strategy,
                      hyperparameters):
    """Build the event that links this round's updates and the previous model to the new one."""
    return {
        "eventType": "COMPLETE",
        "eventTime": now(),
        "producer": PRODUCER,
        "schemaURL": "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent",
        "run": {"runId": str(uuid.uuid4()), "facets": {"fedlineage_aggregation": {
            **FACET, "aggregationId": f"{experiment_id}/aggregation-{round_num}",
            "experimentId": experiment_id, "round": round_num, "selectedClients": selected,
            "participants": [u["clientId"] for u in updates], "strategy": strategy,
            "startTime": started, "hyperparameters": hyperparameters}}},
        "job": {"namespace": "fedlineage", "name": f"{experiment_id}/aggregate"},
        "inputs": [_dataset(previous["modelId"], "fedlineage_model", previous)]
                  + [_dataset(u["updateId"], "fedlineage_update", u) for u in updates],
        "outputs": [_dataset(model["modelId"], "fedlineage_model", model)],
    }


class RunRecorder:
    def __init__(self, config, versions, runs_dir=RUNS_DIR):
        self.path = pathlib.Path(runs_dir) / config.experiment_id
        self.path.mkdir(parents=True)  # refuses to overwrite an earlier run
        (self.path / "checkpoints").mkdir()
        settings = config.to_dict()
        settings.pop("faults")  # ground truth stays in faults.json
        self._write("config.json", {**settings, "started_at": now(), "versions": versions})
        self._write("faults.json", [])

    def _write(self, name, content):
        (self.path / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    def _append(self, name, content):
        with open(self.path / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(content) + "\n")

    def checkpoint(self, version, arrays):
        path = self.path / "checkpoints" / f"model-{version}.npz"
        partial = path.with_suffix(".tmp")
        with open(partial, "wb") as f:
            np.savez(f, **arrays)
        os.replace(partial, path)  # a crash never leaves half a checkpoint

    def event(self, event):
        problems = fl_event_problems(event)
        if problems:
            raise ValueError(f"invalid lineage event: {problems}")
        self._append("events.jsonl", event)

    def round(self, record):
        self._append("rounds.jsonl", record)

    def faults(self, applied):
        self._write("faults.json", applied)
