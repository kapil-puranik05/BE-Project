"""Schema checks against running databases.

Skipped unless FEDLINEAGE_TEST_POSTGRES / FEDLINEAGE_TEST_NEO4J are set to 1.
PostgreSQL changes are rolled back; the Neo4j test removes its own nodes.
"""

import os
import uuid

import pytest

from db import migrate

SHA = "a" * 64


@pytest.fixture
def postgres():
    if os.environ.get("FEDLINEAGE_TEST_POSTGRES") != "1":
        pytest.skip("PostgreSQL is not available")
    migrate.load_env()
    with migrate.postgres_connection() as conn:
        migrate.migrate_postgres(conn)
        migrate.migrate_postgres(conn)  # must be safe to repeat
        conn.execute("INSERT INTO client (client_id) VALUES ('t-client')")
        conn.execute("INSERT INTO experiment (experiment_id, name, dataset, strategy)"
                     " VALUES ('t-exp', 'test', 'CIFAR-100', 'FedAvg')")
        yield conn
        conn.rollback()


@pytest.fixture
def neo4j():
    if os.environ.get("FEDLINEAGE_TEST_NEO4J") != "1":
        pytest.skip("Neo4j is not available")
    migrate.load_env()
    with migrate.neo4j_driver() as driver:
        migrate.migrate_neo4j(driver)
        migrate.migrate_neo4j(driver)
        yield driver


def test_repeated_telemetry_is_stored_once(postgres):
    row = (str(uuid.uuid4()), "2027-01-05T10:00:00Z")
    for _ in range(2):
        postgres.execute(
            "INSERT INTO telemetry (event_id, captured_at, schema_version, experiment_id, client_id,"
            " round, software_version, ldp_applied)"
            " VALUES (%s, %s, '1.0', 't-exp', 't-client', 1, '0.1.0', false) ON CONFLICT DO NOTHING", row)
    count = postgres.execute("SELECT count(*) FROM telemetry WHERE event_id = %s", row[:1]).fetchone()[0]
    assert count == 1


def test_privacy_accounts_accumulate_separately(postgres):
    for round_num in (1, 2, 3):
        for account, epsilon in (("training", 0.5), ("telemetry", 2.0)):
            postgres.execute("INSERT INTO privacy_budget VALUES ('t-exp', 't-client', %s, %s, %s, 1e-5)",
                             (round_num, account, epsilon))
    rows = postgres.execute(
        "SELECT account, accumulated_epsilon, accumulated_delta FROM privacy_budget_accumulated"
        " WHERE experiment_id = 't-exp' AND round = 3").fetchall()
    totals = {account: (epsilon, delta) for account, epsilon, delta in rows}
    assert totals["training"] == (pytest.approx(1.5), pytest.approx(3e-5))
    assert totals["telemetry"] == (pytest.approx(6.0), pytest.approx(3e-5))


def test_telemetry_is_a_hypertable_when_timescaledb_is_installed(postgres):
    if not postgres.execute("SELECT 1 FROM pg_extension WHERE extname = 'timescaledb'").fetchone():
        pytest.skip("TimescaleDB is not installed")
    assert postgres.execute("SELECT 1 FROM timescaledb_information.hypertables"
                            " WHERE hypertable_name = 'telemetry'").fetchone()


def test_neo4j_rejects_duplicate_ids(neo4j):
    from neo4j.exceptions import ConstraintError
    model_id = f"test-{uuid.uuid4()}"
    try:
        neo4j.execute_query("CREATE (:GlobalModel {model_id: $id})", id=model_id)
        with pytest.raises(ConstraintError):
            neo4j.execute_query("CREATE (:GlobalModel {model_id: $id})", id=model_id)
    finally:
        neo4j.execute_query("MATCH (n:GlobalModel {model_id: $id}) DELETE n", id=model_id)
