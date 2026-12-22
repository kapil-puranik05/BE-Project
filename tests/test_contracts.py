"""T01: valid records are accepted and invalid ones rejected. T02: no field is lost."""

import copy
import math
import uuid

import pytest

from contracts import generate as generator
from contracts import telemetry_pb2 as pb
from contracts.validation import fl_event_problems, telemetry_problems


def make_record():
    record = pb.TelemetryRecord(
        schema_version="1.0", event_id=str(uuid.uuid4()), experiment_id="exp-1", client_id="c-7f3a",
        round=3, software_version="0.1.0", hyperparameters={"lr": "0.01"},
        system=pb.SystemMetrics(cpu_percent=0.0, memory_percent=61.5, bandwidth_mb_s=8.2),
        training=pb.TrainingMetrics(loss=0.42, accuracy_percent=84.1, training_time_s=17.3),
        training_privacy=pb.PrivacySpend(epsilon=0.5, delta=1e-5),
    )
    record.captured_at.GetCurrentTime()
    return record


FACET = {"_producer": "https://github.com/kapil-puranik05/BE-Project",
         "_schemaURL": "https://fedlineage.invalid/schemas/1-0-0/fl_event.schema.json"}


def make_event():
    def model(version):
        return {"namespace": "fedlineage", "name": f"model-{version}",
                "facets": {"fedlineage_model": {**FACET, "modelId": f"m{version}", "version": version, "sha256": "a" * 64}}}

    def update(client, weight):
        return {"namespace": "fedlineage", "name": f"update-{client}",
                "facets": {"fedlineage_update": {
                    **FACET,
                    "updateId": f"u-{client}-3", "clientId": client, "baseModelId": "m2",
                    "updateType": "full_weights", "weight": weight, "sha256": "b" * 64}}}

    return {
        "eventType": "COMPLETE", "eventTime": "2027-01-05T10:00:00Z",
        "producer": "https://github.com/kapil-puranik05/BE-Project",
        "schemaURL": "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent",
        "run": {"runId": str(uuid.uuid4()), "facets": {"fedlineage_aggregation": {
            **FACET, "aggregationId": "a3", "experimentId": "exp-1", "round": 3, "strategy": "FedAvg",
            "selectedClients": ["A", "B", "C"], "participants": ["A", "C"],
            "startTime": "2027-01-05T09:58:00Z"}}},
        "job": {"namespace": "fedlineage", "name": "aggregate"},
        "inputs": [model(2), update("A", 0.4), update("C", 0.6)],
        "outputs": [model(3)],
    }


def test_generated_code_matches_the_proto(tmp_path):
    assert generator.generate(tmp_path) == 0
    for name in ("telemetry_pb2.py", "telemetry_pb2_grpc.py"):
        fresh = (tmp_path / "contracts" / name).read_text(encoding="utf-8")
        assert fresh == (generator.ROOT / "contracts" / name).read_text(encoding="utf-8")


def test_telemetry_round_trip():
    record = make_record()
    copy_ = pb.TelemetryRecord.FromString(record.SerializeToString())
    assert copy_ == record
    # A measured zero and a missing sensor must stay different.
    assert copy_.system.HasField("cpu_percent")
    assert not copy_.system.HasField("gpu_memory_percent")


def test_valid_telemetry_is_accepted():
    assert telemetry_problems(make_record()) == []


@pytest.mark.parametrize("field, value", [
    ("schema_version", "9.9"), ("event_id", "not-a-uuid"), ("experiment_id", ""),
    ("client_id", ""), ("software_version", ""), ("round", 0), ("ldp_applied", True),
])
def test_invalid_telemetry_field_is_rejected(field, value):
    record = make_record()
    setattr(record, field, value)
    assert telemetry_problems(record)


@pytest.mark.parametrize("group, field, value", [
    ("system", "cpu_percent", 101), ("system", "bandwidth_mb_s", -1),
    ("training", "loss", math.nan), ("training", "training_time_s", math.inf),
    ("training_privacy", "epsilon", -1), ("training_privacy", "delta", 2),
])
def test_invalid_telemetry_value_is_rejected(group, field, value):
    record = make_record()
    setattr(getattr(record, group), field, value)
    assert telemetry_problems(record)


def test_empty_telemetry_is_rejected():
    assert telemetry_problems(pb.TelemetryRecord())


def test_valid_event_is_accepted():
    assert fl_event_problems(make_event()) == []


def test_stale_update_is_accepted():
    event = make_event()
    event["inputs"][1]["facets"]["fedlineage_update"]["baseModelId"] = "m1"
    assert fl_event_problems(event) == []


def _facet(event):
    return event["run"]["facets"]["fedlineage_aggregation"]


def _update(event):
    return event["inputs"][1]["facets"]["fedlineage_update"]


@pytest.mark.parametrize("change, expected", [
    (lambda e: e.pop("job"), "'job' is a required property"),
    (lambda e: e.update(eventType="START"), "'COMPLETE' was expected"),
    (lambda e: e.update(eventTime="yesterday"), "eventTime must be"),
    (lambda e: e["run"].update(runId="1"), "runId must be a UUID"),
    (lambda e: _facet(e).pop("_producer"), "run/facets"),
    (lambda e: _facet(e).update(participants=["A", "B", "C"]), "updates must match participants"),
    (lambda e: _facet(e).update(selectedClients=["A"]), "participants must be among"),
    (lambda e: e["inputs"].pop(0), "exactly one previous global model"),
    (lambda e: e["inputs"].pop(1), "updates must match participants"),
    (lambda e: _update(e).update(weight=0.9), "weights must sum to 1"),
    (lambda e: _update(e).update(sha256="xyz"), "'xyz' does not match"),
    (lambda e: _update(e).update(updateType="lora_adapter"), "'rank' is a required property"),
    (lambda e: e["outputs"][0]["facets"]["fedlineage_model"].update(modelId="m2"), "own parent"),
    (lambda e: e["outputs"].append(copy.deepcopy(e["outputs"][0])), "is too long"),
])
def test_invalid_event_is_rejected(change, expected):
    event = make_event()
    change(event)
    problems = " | ".join(fl_event_problems(event))
    assert expected in problems
