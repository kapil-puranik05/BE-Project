# FedLineage: Implementation Status

Audit date: 2026-12-22, at commit `a2e5bc6`. Line numbers refer to that commit.

**Step 0 update (same day):** known issues 1-8 below are fixed, automated tests exist, and the data
contracts and database schemas are defined. The component and requirement tables still hold: no
FedClient, FedGateway, Neo4j writer or real federated training has been built.

**Increment 1 update (22 December):** real federated training now runs with Flower, so the "FL training"
row below is out of date. Run `cifar100-5c-10r` trained a small CNN on CIFAR-100 with 5 clients, 4 per
round, for 10 rounds (non-IID, one local epoch, seed 42):

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Global accuracy (%) | 6.3 | 15.9 | 21.1 | 23.6 | 28.6 | 31.1 | 33.3 | 35.7 | 37.5 | 38.6 |

- client-3, slowed 4 times in rounds 6 and 7, took 53 s and 51 s; the others took 12-14 s.
- client-2 disconnected in round 4. The round completed and the lineage does not credit it.
- client-5's upload in round 9 took 2.4 s instead of 0.12 s.
- All 10 lineage events are valid, and every checkpoint matches its recorded hash.

This is one run with one seed, not an evaluation result. The clients are simulated on one computer.

## Summary

The repository is a working **simulation proof-of-concept**. It has a dashboard, an
in-memory lineage graph and a trained straggler classifier, all fed by simulated data.
No federated training takes place. FedClient, FedGateway, Neo4j, FedPolicy and all
privacy mechanisms are not started.

Status terms:

- **Working**: runs and does what it claims.
- **Simulated**: runs, but on predefined or generated values.
- **Partial**: some of the requirement is covered.
- **Missing**: no code exists.

## What was run

Everything was run in a scratch copy with the project's venv (Python 3.13.5).

| Check | Result |
|---|---|
| `simulation.py`, `lineage.py` | Pass; output matches the committed data |
| `telemetry_generator.py --runs 400` | Pass; 80,215 rows |
| `straggler_model.py` | Pass; reproduces the committed metrics |
| Dashboard, all 4 pages and all slider positions | No exceptions (Streamlit `AppTest`; not inspected visually) |
| Automated tests | None exist in the repository |

## Architecture components

| Component | Status | Evidence |
|---|---|---|
| FL training (Flower) | Simulated | Global accuracy and loss are constants, `simulation.py:54-57` |
| FedClient | Missing | Telemetry comes from a random generator, not a device |
| FedGateway (gRPC, Protobuf, TLS) | Missing | The dashboard reads CSV files directly |
| FedGraph lineage | Partial | NetworkX graph rebuilt in memory, `lineage.py:52` |
| Neo4j / metadata database | Missing | Storage is CSV and JSON |
| FedPolicy | Missing | |
| FedStudio | Partial | Streamlit, 4 pages; the design specifies React |
| Straggler detection | Working on simulated data | `straggler_model.py`; not connected to the dashboard |
| Root-cause analysis | Partial | Looks up a pre-labelled status, `lineage.py:135` |
| Drift, replay, rollback | Missing | |

## Requirements R1-R7

| Requirement | Status | Covered | Not covered |
|---|---|---|---|
| R1 Privacy-preserving observability | Missing | | Differential privacy, filtering, encryption |
| R2 Negligible client overhead | Missing | | No client agent exists to measure |
| R3 Lineage under asynchrony | Partial | Graph skips absent clients | Late or stale updates; see issue 1 |
| R4 Expressive provenance | Partial | Client, update, round and model nodes; full ancestry is traversable | Aggregation node, weights, artifact hashes, software versions, persistence |
| R5 Verifiable governance | Missing | | Privacy accounting, attestation, policies |
| R6 Actionable operations | Partial | Straggler model, basic investigation panel | Drift, replay, rollback, real root-cause analysis |
| R7 Interoperability | Missing | | Flower, OpenFL, OpenLineage |

Straggler model on held-out simulated runs: precision 0.843, recall 0.862, F1 0.852.
These figures say nothing yet about real clients. H1, H2 and H3 are all untested.

## Known issues

1. **Wrong lineage under partial participation.** `lineage_payload` (`lineage.py:115`) lists
   every client for every model. With C2 removed from round 4, the graph is correct but
   `lineage.json` still credits C2.
2. **Dip marker is on the wrong round.** `app.py:239` and `app.py:257` mark the lowest accuracy
   and highest loss overall, which is round 1, not the round 7 drop.
3. **The anomaly is hard-coded in the UI.** `app.py:20`, `app.py:159` and the Overview text name
   rounds 6-7 and C3 regardless of the data, while claiming automatic detection.
4. **README scores are out of date.** It gives 0.84 / 0.83 / 0.83 and a learning curve starting at
   0.71; the committed metrics are 0.843 / 0.862 / 0.852 and 0.672.
5. **The lineage view shows one round only.** The previous global model is in the graph but not
   drawn (`lineage.py:168`).
6. **Radar label is wrong.** "TrainTime÷4" is calculated as time / 4 * 10 (`app.py:373`).
7. **Dependencies are unpinned**, and Streamlit warns that `use_container_width` is deprecated.
8. **`Readme` has a broken activation path** (`venv\Scriptsctivate`) and duplicates `README.md`.

## Highest-priority missing component

**A real federated training run with Flower (Phase 2).** Telemetry, lineage, overhead
measurement, straggler recall and privacy trade-offs all need real training events to
observe. Until then, later components can only be tested against invented numbers.

Suggested first increment:

1. Train a small model with 5 Flower clients for 10 rounds, including partial participation
   and one deliberately slowed client.
2. Record measured telemetry per client and round, plus a SHA-256 hash and aggregation
   weight for each update and a hash for each global model.
3. Write the existing CSV columns, so the current dashboard keeps working.
4. Add tests that each model's recorded parents match the clients that were aggregated.

Neo4j and FedGateway follow once these events exist.

### Environment constraints

- Flower 1.47.0 omits its simulation backend (`ray`) on Windows with Python 3.13, but
  includes it for Python 3.12, which is installed on the audited machine. Use a 3.12 venv.
- Docker is not on the PATH there. Neo4j will need Docker, a native install or a hosted instance.

## Decisions

The project report and Review 3 presentation settle the stack: React for FedStudio and
PostgreSQL / TimescaleDB for metadata. The Streamlit app is a prototype until React replaces it.

Still open: the local differential privacy mechanism, its bounds and its separate budget must be
specified before any privacy guarantee is claimed. See [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).
