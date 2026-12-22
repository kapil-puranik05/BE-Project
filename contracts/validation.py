"""Checks for the two data contracts. Each function returns a list of problems."""

import json
import math
import pathlib
import uuid
from datetime import datetime

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMA_VERSION = "1.0"
HERE = pathlib.Path(__file__).resolve().parent

PERCENT = (0.0, 100.0)
NON_NEGATIVE = (0.0, math.inf)
METRIC_LIMITS = {
    "system": {"cpu_percent": PERCENT, "memory_percent": PERCENT, "gpu_memory_percent": PERCENT,
               "temperature_c": (-50.0, 150.0), "bandwidth_mb_s": NON_NEGATIVE},
    "training": {"loss": NON_NEGATIVE, "accuracy_percent": PERCENT, "training_time_s": NON_NEGATIVE},
}


def _load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


_OPENLINEAGE = _load("openlineage-2-0-2.json")
_FL_EVENT = Draft202012Validator(
    _load("fl_event.schema.json"),
    registry=Registry().with_resource(_OPENLINEAGE["$id"], Resource.from_contents(_OPENLINEAGE)),
)


def _is_uuid(value):
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _is_timestamp(value):
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except (ValueError, TypeError):
        return False


def _privacy_problems(name, spend):
    if not (math.isfinite(spend.epsilon) and spend.epsilon >= 0):
        return [f"{name}.epsilon must be finite and not negative"]
    if not 0 <= spend.delta <= 1:
        return [f"{name}.delta must be between 0 and 1"]
    return []


def telemetry_problems(record):
    """Problems in a TelemetryRecord message."""
    problems = []
    if record.schema_version != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if not _is_uuid(record.event_id):
        problems.append("event_id must be a UUID")
    for field in ("experiment_id", "client_id", "software_version"):
        if not getattr(record, field):
            problems.append(f"{field} is required")
    if record.round < 1:
        problems.append("round must be 1 or more")
    if not record.HasField("captured_at"):
        problems.append("captured_at is required")

    for group, limits in METRIC_LIMITS.items():
        metrics = getattr(record, group)
        for name, (low, high) in limits.items():
            if metrics.HasField(name):
                value = getattr(metrics, name)
                if not (math.isfinite(value) and low <= value <= high):
                    problems.append(f"{group}.{name} is out of range")

    for name in ("telemetry_privacy", "training_privacy"):
        if record.HasField(name):
            problems += _privacy_problems(name, getattr(record, name))
    if record.ldp_applied and not record.telemetry_privacy.epsilon > 0:
        problems.append("telemetry_privacy is required when ldp_applied is true")
    return problems


def fl_event_problems(event):
    """Problems in an OpenLineage FL event (a dict)."""
    problems = [f"{'/'.join(map(str, e.absolute_path)) or 'event'}: {e.message}"
                for e in _FL_EVENT.iter_errors(event)]
    if problems:
        return problems

    if not _is_uuid(event["run"]["runId"]):
        problems.append("run/runId must be a UUID")
    aggregation = event["run"]["facets"]["fedlineage_aggregation"]
    for name, value in (("eventTime", event["eventTime"]), ("startTime", aggregation["startTime"])):
        if not _is_timestamp(value):
            problems.append(f"{name} must be a timestamp with a time zone")

    facets = [d["facets"] for d in event["inputs"]]
    updates = [f["fedlineage_update"] for f in facets if "fedlineage_update" in f]
    previous = [f["fedlineage_model"] for f in facets if "fedlineage_model" in f]
    model = event["outputs"][0]["facets"]["fedlineage_model"]

    # parents(g_t) = {previous model} plus one update for each client in S_t
    if sorted(u["clientId"] for u in updates) != sorted(aggregation["participants"]):
        problems.append("updates must match participants, one each")
    if len({u["updateId"] for u in updates}) != len(updates):
        problems.append("updateId values must be unique")
    if not set(aggregation["participants"]) <= set(aggregation["selectedClients"]):
        problems.append("participants must be among selectedClients")
    if len(previous) != 1:
        problems.append("exactly one previous global model is required")
    elif previous[0]["modelId"] == model["modelId"]:
        problems.append("a model cannot be its own parent")
    if not math.isclose(sum(u["weight"] for u in updates), 1.0, abs_tol=1e-6):
        problems.append("aggregation weights must sum to 1")
    return problems
