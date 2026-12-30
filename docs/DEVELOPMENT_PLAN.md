# FedLineage: Development Plan

This plan follows the project report (`BE_Project_Report_d2.pdf`) and the Review 3 presentation.
It keeps their architecture, tech stack, four increments, requirements R1-R7, hypotheses H1-H3
and test IDs T01-T09. The current state of the code is in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## 1. Where the project stands

The report schedules the core tier for November 2026 and the extension tier for December. As of
22 December 2026 the repository holds a simulation, a Streamlit prototype, an in-memory lineage
graph and a straggler model. Increments 1-4 have not been built, so the dates below are a proposed
recovery schedule that keeps the report's March 2027 finish.

| Stage | Proposed dates | Report milestone | Originally |
|---|---|---|---|
| Step 0: Foundation | 22 Dec - 31 Dec | M3 schemas finalised | Oct 2026 |
| Increment 1: Core telemetry and ingestion | 1 Jan - 17 Jan | M4, first half | Nov 2026 |
| Increment 2: Lineage store and query | 18 Jan - 31 Jan | M4 Core tier implemented | Nov 2026 |
| Increment 3: Privacy, governance and analysis | 1 Feb - 21 Feb | M5, first half | Dec 2026 |
| Increment 4: Replay, rollback and integration | 22 Feb - 7 Mar | M5 Integrated prototype | Dec 2026 |
| Evaluation | 8 Mar - 21 Mar | M6 Evaluated prototype | Jan 2027 |
| Refinement and publication | 22 Mar - 31 Mar | M7, M8 | Feb - Mar 2027 |

**The full scope is unlikely to fit.** The report estimates 19.9 person-months in total. Four people
until 31 March provide about 13, before exams and holidays, and most modules are still to be built.
The report's own mitigation applies: finish the core tier first and treat the extension tier as
incremental. Section 9 gives the order in which to cut.

## 2. Fixed tech stack

| Purpose | Technology |
|---|---|
| Client and FL runtime | Python, Flower (OpenFL in the extension tier) |
| Transport | gRPC, Protocol Buffers, TLS with mutual authentication |
| Backend API | FastAPI (REST, WebSockets for live updates) |
| Lineage store | Neo4j Community, Cypher |
| Metadata database | PostgreSQL / TimescaleDB |
| Artifact store | Model checkpoints and reports on a Docker volume |
| Dashboard | React |
| Lineage interchange | OpenLineage with an FL extension schema (JSON Schema) |
| Deployment | Docker Compose |
| Optional | MLflow |

The report leaves the relational database open; the presentation names PostgreSQL / TimescaleDB, so
this plan uses it. Flower also needs a training library, which neither source names: use **PyTorch**.
Use Python 3.12, because Flower's simulation backend is not available on Windows with Python 3.13.

## 3. Architecture and code layout

```text
FedClient -> FedGateway -> Core engine -> Neo4j / PostgreSQL / artifact store -> FedStudio
```

Two data contracts connect the layers: the **Protocol Buffers telemetry message** and the
**OpenLineage FL event**. Names below come from the report's class diagram.

```text
contracts/      telemetry.proto, OpenLineage FL JSON Schema
fedclient/      FedClientDaemon, TelemetrySampler, LDPPerturber, MetadataFilter, AttestationSigner
fedgateway/     Authenticator, SchemaMapper, OpenLineageAdapter
core/           MetadataManager, ExperimentManager, LineageEngine, PolicyEngine,
                RootCauseEngine, ReplayRollbackManager, MetadataQueryEngine
fl/             Flower client and server apps, fault injection
api/            FedStudioAPI (FastAPI)
fedstudio/      React dashboard
evaluation/     50-client harness and metric scripts
tests/          T01-T09
docker-compose.yml
```

The "Federated Learning Coordinator" in the presentation is Flower's server. Do not write a new one.

**Existing code**

| File | What happens to it |
|---|---|
| `simulation.py` | Becomes test data; real Flower runs replace it |
| `lineage.py` | Reference for checking Neo4j results (T05); logic moves to `LineageEngine` |
| `straggler_model.py`, `telemetry_generator.py` | Reused in the analysis engine and retrained on real runs |
| `app.py` (Streamlit) | Stays as the working demo and layout reference until React replaces it |

---

## 4. Step 0: Foundation (22 - 31 Dec)

1. Create the Python 3.12 environment, pin dependencies, and add `pytest` with automatic checks on pull requests.
2. Install Docker, then start Neo4j and PostgreSQL / TimescaleDB with Docker Compose.
3. Fix the demo bugs in the status report, especially clients credited for rounds they skipped.
4. Freeze `telemetry.proto`, the OpenLineage FL schema and the nine entities of report Table 4.1.
   Add three fields to that table: `schema_version`, `event_id` (to ignore repeats, T09) and
   `base_model_id` on UPDATE (to show stale asynchronous updates, R3).
5. Choose the baseline LDP mechanism and test it on the existing telemetry (see Increment 3).

**Done when:** one command starts both databases, valid and invalid records are told apart (T01),
and the guide has approved the schemas.

## 5. Increments

### Increment 1: Core telemetry and ingestion (1 - 17 Jan)

*R1, R2, R3, R7. Presentation milestone 3.*

**Progress (22 Dec):** steps 1 and 2 are done in `fl/`. FedClient (step 3) is next.

1. **Flower runtime:** train a small CNN on CIFAR-100 with 5 clients and FedAvg. Assign IDs to
   every round, update and model, and record each round's participation set S_t.
2. **Fault injection:** slow, disconnect or limit chosen clients, and record what was injected.
   This is the ground truth for straggler recall and H3.
3. **FedClient daemon:** run as a thread beside the trainer. Sample CPU, memory, GPU memory,
   thermals, bandwidth, loss, accuracy, training time, hyperparameters and software version.
   Record unavailable sensors as missing, never as zero.
4. **MetadataFilter:** send only fields on an allowlist.
5. **FedGateway:** gRPC over mutual TLS, client authentication, rate limiting, buffering and
   validation. Store accepted records in PostgreSQL.
6. Leave a pass-through step for `LDPPerturber` and `AttestationSigner`, marking records as
   `ldp_applied = false` until Increment 3.

**Tests:** T02 serialisation, T03 disconnection, T07 filtering.
**Done when:** a real 5-client run reaches PostgreSQL through FedGateway, and stopping one client
does not stop the round.

### Increment 2: Lineage store and query (18 - 31 Jan)

*R3, R4. Completes M4, the core tier.*

1. **Neo4j schema:** create CLIENT, ROUND, UPDATE, AGGREGATION, GLOBAL_MODEL and DEPLOYMENT nodes,
   with unique IDs and indexes.
2. **LineageEngine:** store each aggregation as a node, as the report specifies:

   ```text
   UPDATE -> AGGREGATION -> GLOBAL_MODEL(t)
   GLOBAL_MODEL(t-1) -> AGGREGATION
   ```

   This implements parents(g_t) = {g_(t-1)} ∪ {u_i,t : i ∈ S_t}. Keep aggregation weights,
   and `update_type`, `rank` and `precision` on updates.
3. **MetadataManager and ExperimentManager:** store configurations, hyperparameters, metrics and logs.
4. **Artifact store:** save each global model with its hash. Rollback depends on this.
5. **MetadataQueryEngine and FedStudioAPI:** Cypher ancestry queries through FastAPI. Lineage trees
   are views over the graph, not stored separately.
6. **React FedStudio:** build the shell, Overview, Client Health and Lineage Tree pages.
7. Benchmark lineage queries early with a generated 50-client graph (report risk 4).

**Tests:** T04 reconstruction, T05 query correctness, T09 retry without duplicates.
**Done when:** a React user can select a global model and trace it to the clients of a real run.

### Increment 3: Privacy, governance and analysis (1 - 21 Feb)

*R1, R5, R6.*

1. **LDPPerturber:** clip each metric to a fixed range and add Laplace noise on the client. Use
   per-metric noise settings, and mark records as `ldp_applied = true`. Release the straggler flag
   through randomised response, subject to guide approval (see [PRIVACY.md](PRIVACY.md)).
2. **Privacy budgets:** add (ε, δ) per client and round with basic sequential composition. Keep
   training-time and telemetry budgets as **separate accounts**. Training-time DP must actually be
   enabled in Flower before a training budget is reported.
3. **AttestationSigner:** make it pluggable. Build software signing first and label it as reduced
   assurance. TPM or TEE is extension work.
4. **PolicyEngine:** apply the report's outcomes: *Accept* (valid, attested, rules met), *Enforce*
   (halt or revoke) and *Reject* (invalid or not attested). Log each decision as a POLICY_EVENT with evidence.
5. **Straggler detection:** compare the trained model and simple rules on real runs, before and after noise.
   Slow clients did not reduce accuracy in the first real run, so root-cause analysis and H3 also need
   a fault that damages the model, such as wrong labels on one client. Add it to `fl/` first.
6. **RootCauseEngine:** follow the report's process: select the degraded version, restrict to its
   lineage, join telemetry by client and round, correlate, rank, and propose a rollback target.
   Present candidates, not proven causes.
7. **Drift alerts:** flag sustained change in telemetry and loss.
8. **FedStudio:** add stragglers, privacy budget, alerts and root-cause pages, with sign-in and roles
   for the report's user classes.

**Tests:** T06 stragglers, T07 repeated with noise, T08 API and dashboard.
**Done when:** an injected fault raises an alert and appears among the ranked causes, and exceeding
a budget halts the run or revokes the client.

**Main risk (H2):** with ε = 1 for a CPU reading between 0 and 100, Laplace noise has a scale of 100,
as large as the whole range. The Step 0 test confirmed this on simulated data: noisy metrics hide
stragglers, while a noised yes/no flag from each client keeps recall at 0.85 with ε = 8 per record.
That is weak privacy, so the trade-off must be reported. See [PRIVACY.md](PRIVACY.md).

### Increment 4: Replay, rollback and integration (22 Feb - 7 Mar)

*R6, R7. Completes M5.*

1. **Rollback:** the operator confirms an earlier version, its hash is checked, the action is recorded
   as a DEPLOYMENT with `rollback_of`, and the model is sent to the Flower server. Keep all history.
2. **Replay:** reconstruct a run from participation, hyperparameters, versions and lineage. This is
   metadata-level replay, as the report states, not exact retraining.
3. **OpenLineage FL extension:** export validated events through `OpenLineageAdapter`.
4. **Flower plugin:** package the integration so another Flower app can use it.
5. **FedStudio:** add version history, training timeline, experiment comparison, rollback console and
   compliance report export. Retire Streamlit once these work.
6. **Deployment:** run the whole platform with Docker Compose.
7. Rehearse a 50-client run to find capacity problems before evaluation.

**Done when:** the full story works in FedStudio: train, inject a fault, detect it, trace it, roll back, continue.

---

## 6. Evaluation (8 - 21 Mar)

Run CIFAR-100 and then Speech Commands on 50 simulated clients. Repeat each setting with several
random seeds and report the variation. Set numeric targets after baseline measurements, as the report requires.

| Metric | Method | Tests |
|---|---|---|
| Client CPU and memory overhead | Same training with and without FedClient | H1 |
| Serialisation latency (ms) | Time per telemetry message | R2 |
| Lineage query time | Cypher ancestry queries on 50-client runs | R4 |
| Straggler detection recall | Against injected stragglers, at several noise levels; also report precision | H2 |
| Time or queries to find a fault | FedLineage compared with manual log search | H3 |

Simulated clients share one computer, so also measure H1 with a few clients as separate processes.

**Done when (M6):** scripts regenerate every figure, including results that go against a hypothesis.

## 7. Refinement and publication (22 - 31 Mar)

1. Fix defects, tune slow queries and freeze features.
2. Update the report and presentation with measured results only.
3. Revise the manuscript for ICSFT first, then the IEEE Transactions or hybrid journal.
4. Release the code, OpenLineage FL schema, Flower plugin and simulated telemetry dataset.
5. Rehearse the final demonstration, with a recorded backup.

## 8. Suggested ownership

The current two-person split is in [WORK_SPLIT.md](WORK_SPLIT.md). The table below is the earlier
four-person suggestion, based on the report's module effort and past commits.

| Member | Main modules | Report effort (person-months) |
|---|---|---|
| Kapil | FedClient daemon, FedGateway | 4.8 |
| Bhargavi | Lineage store and core engine | 4.8 |
| Advait | Privacy, policy, root cause, stragglers, rollback | 4.0 |
| Soham | FedStudio and FastAPI | 3.4 |
| Shared | Flower integration, testing, evaluation | 3.0 |

Advait and Soham have the lighter modules, so they lead the shared work. Review each increment with
the guide before starting the next, as the report requires.

## 9. If time runs short

Cut from the top. Decide at the end of Increment 2.

1. MLflow and OpenFL
2. TPM / TEE attestation (keep software signing)
3. Automated rollback triggers (keep operator-confirmed rollback)
4. Replay beyond a metadata timeline
5. Drift alerts
6. Full GDPR, HIPAA and EU AI Act rule sets (keep budget rules and one example per regulation)
7. Speech Commands

**Never cut:** Flower runs, FedClient, FedGateway, Neo4j lineage, LDP telemetry, straggler and
root-cause analysis, the React dashboard, and the 50-client CIFAR-100 evaluation.

## 10. Requirement coverage

| Requirement | Delivered in |
|---|---|
| R1 Privacy-preserving observability | Increments 1, 3 |
| R2 Negligible client overhead | Increment 1, Evaluation |
| R3 Lineage under asynchrony | Increments 1, 2 |
| R4 Expressive provenance | Increment 2 |
| R5 Verifiable governance | Increment 3 |
| R6 Actionable operations | Increments 3, 4 |
| R7 Interoperability | Increments 1, 4 |

R4 also names PEFT updates, non-IID clusters and cross-silo hierarchies. The schema supports adapter
and quantised updates, but demonstrating them needs a LoRA run, which is extension work.
