"""A small real Flower run with faults: T03 (disconnection) and T04 (lineage)."""

import json

import pytest

from contracts.validation import fl_event_problems
from fl.config import Fault, RunConfig, client_ids
from fl.recorder import load_checkpoint
from fl.run import run
from fl.strategy import select_clients

BASE = RunConfig("test-run", dataset="synthetic", num_clients=4, clients_per_round=3, num_rounds=4,
                 round_timeout_s=60)
DROPPED = select_clients(BASE, 2)[0]
SLOW = select_clients(BASE, 4)[0]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    faults = (Fault(DROPPED, (2,), "disconnect"),
              *(Fault(c, (3,), "disconnect") for c in client_ids(4)),  # nobody replies in round 3
              Fault(SLOW, (4,), "slow", 10))
    config = RunConfig(**{**BASE.to_dict(), "faults": faults})
    path = run(config, tmp_path_factory.mktemp("runs"))

    def lines(name):
        return [json.loads(line) for line in (path / name).read_text(encoding="utf-8").splitlines()]

    return {"config": config, "path": path, "rounds": lines("rounds.jsonl"), "events": lines("events.jsonl"),
            "faults": json.loads((path / "faults.json").read_text(encoding="utf-8"))}


def facet(event):
    return event["run"]["facets"]["fedlineage_aggregation"]


def parents(event):
    facets = [d["facets"] for d in event["inputs"]]
    previous = [f["fedlineage_model"] for f in facets if "fedlineage_model" in f]
    return previous[0], [f["fedlineage_update"] for f in facets if "fedlineage_update" in f]


def output(event):
    return event["outputs"][0]["facets"]["fedlineage_model"]


def test_training_continues_after_disconnections(result):
    assert [r["round"] for r in result["rounds"]] == [1, 2, 3, 4]
    assert set(result["rounds"][1]["failed"]) == {DROPPED}
    assert len(result["rounds"][1]["clients"]) == 2
    assert result["rounds"][3]["model"] == "test-run/model-4"


def test_parents_are_exactly_the_aggregated_updates(result):
    rounds = {r["round"]: r for r in result["rounds"]}
    for event in result["events"]:
        assert fl_event_problems(event) == []
        observed = rounds[facet(event)["round"]]
        _, updates = parents(event)
        assert {u["clientId"] for u in updates} == set(observed["clients"])
        assert facet(event)["selectedClients"] == select_clients(result["config"], observed["round"])
        total = sum(c["num-examples"] for c in observed["clients"].values())
        for u in updates:
            assert u["weight"] == pytest.approx(observed["clients"][u["clientId"]]["num-examples"] / total)


def test_round_without_replies_creates_no_model(result):
    assert result["rounds"][2]["model"] is None
    assert result["rounds"][2]["global_loss"] == result["rounds"][1]["global_loss"]
    assert [facet(e)["round"] for e in result["events"]] == [1, 2, 4]


def test_models_form_an_unbroken_chain(result):
    chain = [(parents(e)[0]["version"], output(e)["version"]) for e in result["events"]]
    assert chain == [(0, 1), (1, 2), (2, 4)]
    for before, after in zip(result["events"], result["events"][1:]):
        assert parents(after)[0] == output(before)


def test_every_checkpoint_matches_the_lineage(result):
    for event in result["events"]:
        for model in (parents(event)[0], output(event)):
            path = result["path"] / "checkpoints" / f"model-{model['version']}.npz"
            assert load_checkpoint(path, model["sha256"])
            with pytest.raises(ValueError):
                load_checkpoint(path, "0" * 64)


def test_slow_client_is_measured_and_recorded_as_ground_truth(result):
    times = {c: m["training-time-s"] for c, m in result["rounds"][3]["clients"].items()}
    assert max(times, key=times.get) == SLOW
    assert {"client_id": SLOW, "round": 4, "kind": "slow", "factor": 10} in result["faults"]


def test_only_faults_that_happened_are_recorded(result):
    unselected = (set(client_ids(4)) - set(select_clients(result["config"], 3))).pop()
    assert (unselected, 3) not in {(f["client_id"], f["round"]) for f in result["faults"]}
    settings = json.loads((result["path"] / "config.json").read_text(encoding="utf-8"))
    assert "faults" not in settings


def test_existing_run_is_not_overwritten(result):
    with pytest.raises(FileExistsError):
        run(result["config"], result["path"].parent)
