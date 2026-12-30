# Work Split: Kapil and Advait

Two tracks that can be built, tested and merged separately. Dates and requirements come from
[DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).

- **Kapil, telemetry and policy:** client -> FedClient -> FedGateway -> PostgreSQL -> privacy, policy, stragglers
- **Advait, lineage and dashboard:** training events -> Neo4j -> API -> React -> root cause, rollback

The tracks meet only in the database. Neither calls the other's code.

## Tasks

| Dates | Kapil | Advait |
|---|---|---|
| 1 - 17 Jan | FedClient daemon, metadata filter, FedGateway with mutual TLS, writing to PostgreSQL. Tests T02, T03, T07 | LineageEngine: load `events.jsonl` into Neo4j. Experiment, metric and artifact records. Ancestry queries. Tests T04, T05, T09 |
| 18 - 31 Jan | Rate limiting, buffering and retries. Wrong-label fault in `fl/`. Measure client overhead (H1) and message latency (R2) | FastAPI, then React: Overview, Client Health, Lineage Tree. Time lineage queries on a generated 50-client graph |
| 1 - 21 Feb | LDPPerturber, privacy budgets, software signing, PolicyEngine, straggler detection on real runs. Test T06, and T07 with noise | RootCauseEngine. React pages for stragglers, budgets, alerts and root cause. Sign-in and roles. Test T08 |
| 22 Feb - 7 Mar | Docker Compose for the whole platform, Flower plugin packaging, 50-client rehearsal | Rollback, run timeline, OpenLineage export, version history, experiment comparison, compliance report export |
| 8 - 21 Mar | Experiments for H1, H2 and R2 | Experiments for H3 and R4 |
| 22 - 31 Mar | Shared: fixes, report, paper, demo | Shared: fixes, report, paper, demo |

## Who owns what

Only the owner edits a file or writes to a table. The other person may read it.

| | Kapil | Advait |
|---|---|---|
| New folders | `fedclient/`, `fedgateway/`, `policy/`, `analysis/` (stragglers) | `core/` (lineage, root cause, rollback), `api/`, `fedstudio/` |
| Files in `fl/` | `client_app.py`, `config.py`, `run.py`, `data.py`, `model.py` | `strategy.py`, `recorder.py` |
| Contracts | `telemetry.proto` and its generated files | `fl_event.schema.json` |
| PostgreSQL tables | `client`, `telemetry`, `privacy_budget`, `policy_event`, `alert` (new) | `experiment`, `round_metric`, `artifact` |
| Neo4j | - | Everything |
| New migrations in `db/` | `010` to `019` | `020` to `029` |

`policy/` and `analysis/` are split out of the plan's `core/` folder so that you never share a folder.

## How each person works without the other

**Kapil** does not need Neo4j, the API or the dashboard. Check results with tests and SQL.

- Telemetry rows need an `experiment` row first. The gateway adds a placeholder with
  `INSERT ... ON CONFLICT DO NOTHING`. Advait's ExperimentManager fills in the details with
  `ON CONFLICT DO UPDATE`, so either can run first. This is the one exception to the table rule.
- FedClient needs the experiment ID, which the server does not send to clients today. Set it as an
  environment variable in `run.py`, the way `PYTHONPATH` is set, instead of editing `strategy.py`.
- The noised straggler flag needs a new optional field in `telemetry.proto` and a new column in `telemetry`.

**Advait** does not need FedClient or FedGateway.

- Lineage comes from `runs/<experiment>/events.jsonl`, which training already writes.
- For Client Health, a development script fills `telemetry` from `rounds.jsonl` (loss, accuracy,
  training time, and bandwidth from upload size and time). CPU and memory stay empty until FedClient exists.
  Use made-up rows for budgets, policy events and alerts, in a development database only.
- `runs/` is not in Git, so commit a small synthetic run as test data.
- To halt a run or drop a revoked client, `strategy.py` reads `policy_event.outcome` and `client.status`.
  Test this with a row added by hand.

**The new table both sides rely on.** Kapil adds it in the first telemetry pull request as
`db/postgres/010_alert.sql`. Advait can create the same table locally until then.

```sql
CREATE TABLE IF NOT EXISTS alert (
    alert_id       uuid PRIMARY KEY,
    created_at     timestamptz NOT NULL DEFAULT now(),
    experiment_id  text NOT NULL REFERENCES experiment,
    client_id      text REFERENCES client,
    round          integer NOT NULL CHECK (round >= 1),
    kind           text NOT NULL CHECK (kind IN ('straggler', 'drift')),
    score          double precision,
    evidence       jsonb NOT NULL DEFAULT '{}'
);
```

## Working rules

1. Use one branch per task, such as `kapil/fedclient` or `advait/lineage-engine`. Merge small pull
   requests to `main` often, and only when the automated tests pass.
2. Shared contracts change only by **adding optional** fields, columns or tables. Never rename or
   remove one without telling the other person first.
3. `requirements.txt`, `docker-compose.yml` and `README.md` are shared. Add only your own lines and
   merge those changes quickly.
4. Never commit to the other person's folders. Open an issue or message them.

## Joint checks

Replace test data with the other track's real data on these dates. If one side is late, the other
continues with test data.

| Date | Check |
|---|---|
| 31 Jan | One real 5-client run appears in FedStudio with real telemetry and correct lineage |
| 21 Feb | An injected fault raises an alert and appears among the ranked causes |
| 7 Mar | Full story: train, inject a fault, detect, trace, roll back, continue |

## Left out for now

The report estimates 19.9 person-months. Two people have about 6 before 31 March, so these items from
section 9 of the plan are not assigned: MLflow, OpenFL, TPM/TEE attestation, automated rollback, replay
beyond a timeline, drift alerts, full regulatory rule sets and Speech Commands.

Even so, two people are unlikely to finish everything above. If Bhargavi and Soham are available,
Soham can take `api/` and `fedstudio/`, and Bhargavi can take `core/` lineage, without changing the
boundaries. Advait then keeps root cause and rollback, and can take `policy/` and `analysis/` from Kapil.
