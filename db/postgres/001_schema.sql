-- Metadata database (report D1, D2, D4). Lineage itself is stored in Neo4j.
-- client_id is always a pseudonym.

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb') THEN
        CREATE EXTENSION IF NOT EXISTS timescaledb;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS client (
    client_id         text PRIMARY KEY,
    hardware_profile  jsonb NOT NULL DEFAULT '{}',
    software_version  text,
    attestation_ref   text,
    status            text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'revoked')),
    registered_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS experiment (
    experiment_id  text PRIMARY KEY,
    name           text NOT NULL,
    dataset        text NOT NULL,
    strategy       text NOT NULL,
    config         jsonb NOT NULL DEFAULT '{}',
    started_at     timestamptz NOT NULL DEFAULT now(),
    ended_at       timestamptz
);

CREATE TABLE IF NOT EXISTS round_metric (
    experiment_id  text NOT NULL REFERENCES experiment,
    round          integer NOT NULL CHECK (round >= 0),
    name           text NOT NULL,
    value          double precision NOT NULL,
    PRIMARY KEY (experiment_id, round, name)
);

-- TimescaleDB requires the time column in the primary key. A retry repeats both
-- event_id and captured_at, so it is still recognised as a duplicate.
CREATE TABLE IF NOT EXISTS telemetry (
    event_id            uuid NOT NULL,
    captured_at         timestamptz NOT NULL,
    received_at         timestamptz NOT NULL DEFAULT now(),
    schema_version      text NOT NULL,
    experiment_id       text NOT NULL REFERENCES experiment,
    client_id           text NOT NULL REFERENCES client,
    round               integer NOT NULL CHECK (round >= 1),
    cpu_percent         double precision,
    memory_percent      double precision,
    gpu_memory_percent  double precision,
    temperature_c       double precision,
    bandwidth_mb_s      double precision,
    loss                double precision,
    accuracy_percent    double precision,
    training_time_s     double precision,
    software_version    text NOT NULL,
    hyperparameters     jsonb NOT NULL DEFAULT '{}',
    ldp_applied         boolean NOT NULL,
    PRIMARY KEY (event_id, captured_at)
);
CREATE INDEX IF NOT EXISTS telemetry_lookup ON telemetry (experiment_id, client_id, round);

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        PERFORM create_hypertable('telemetry', 'captured_at', if_not_exists => TRUE);
    END IF;
END $$;

-- Training-time and telemetry budgets are separate accounts and are never added together.
CREATE TABLE IF NOT EXISTS privacy_budget (
    experiment_id  text NOT NULL REFERENCES experiment,
    client_id      text NOT NULL REFERENCES client,
    round          integer NOT NULL CHECK (round >= 1),
    account        text NOT NULL CHECK (account IN ('training', 'telemetry')),
    epsilon        double precision NOT NULL CHECK (epsilon >= 0 AND epsilon < 'Infinity'),
    delta          double precision NOT NULL CHECK (delta BETWEEN 0 AND 1),
    PRIMARY KEY (experiment_id, client_id, round, account)
);

-- Basic sequential composition (report equation A.2).
CREATE OR REPLACE VIEW privacy_budget_accumulated AS
SELECT experiment_id, client_id, round, account, epsilon, delta,
       sum(epsilon) OVER w AS accumulated_epsilon,
       sum(delta)   OVER w AS accumulated_delta
FROM privacy_budget
WINDOW w AS (PARTITION BY experiment_id, client_id, account ORDER BY round);

CREATE TABLE IF NOT EXISTS policy_event (
    event_id       uuid PRIMARY KEY,
    occurred_at    timestamptz NOT NULL DEFAULT now(),
    experiment_id  text REFERENCES experiment,
    client_id      text REFERENCES client,
    round          integer,
    rule           text NOT NULL,
    regulation     text CHECK (regulation IN ('GDPR', 'HIPAA', 'EU AI Act')),
    outcome        text NOT NULL CHECK (outcome IN ('pass', 'halt', 'revoke')),
    evidence       jsonb NOT NULL DEFAULT '{}'
);

-- Index of files in the artifact store. model_id matches GlobalModel in Neo4j.
CREATE TABLE IF NOT EXISTS artifact (
    artifact_id    text PRIMARY KEY,
    experiment_id  text NOT NULL REFERENCES experiment,
    model_id       text,
    kind           text NOT NULL CHECK (kind IN ('checkpoint', 'report', 'log')),
    path           text NOT NULL,
    sha256         text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    created_at     timestamptz NOT NULL DEFAULT now()
);
