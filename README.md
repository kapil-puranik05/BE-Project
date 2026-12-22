# FedLineage — Federated MLOps Observability Platform

**Final Year B.E. Project — Review 3 Simulation Proof-of-Concept**

---

## 📌 Project Overview
**FedLineage** is an observability and model lineage platform designed for Federated Learning (FL) workflows. While traditional FL platforms track only final model accuracy, FedLineage captures deep execution metadata — including client CPU/memory/network telemetry, communication overhead, training latency, and directed provenance graphs (`Client → Local Update → Round → Global Model Version`).

This repository contains the complete **Review 3 simulation proof-of-concept**, fulfilling all 3 workloads, plus a straggler detection model:
1. **Simulated FL Backend & Metadata Generation** (`simulation.py`, `data/`)
2. **Streamlit Observability Dashboard & Analytics** (`app.py`)
3. **Model Lineage Graph & Root-Cause Investigation** (`lineage.py`, `data/lineage.json`)
4. **Straggler Detection Model** (`telemetry_generator.py`, `straggler_model.py`)

> **Note:** The dashboard uses simulated data: its accuracy, loss and experiment results are predefined values in `simulation.py`. Real federated training is available separately in `fl/` and is not connected to the dashboard yet. The straggler detector is a real trained classifier, but it learns from simulated telemetry.

---

## 📁 Repository Structure

```text
FedLineage/
│
├── app.py                     # Streamlit multi-page dashboard (UI and Plotly charts)
├── lineage.py                 # NetworkX lineage graph generator & root-cause tracer
├── simulation.py              # FL metadata simulation engine (clients, rounds, experiments)
├── telemetry_generator.py     # Generates labelled telemetry to train the straggler model
├── straggler_model.py         # Trains, evaluates and runs the straggler model
│
├── fl/                        # Real federated training with Flower and PyTorch
├── contracts/                 # Telemetry message (.proto) and OpenLineage FL event schemas
├── db/                        # PostgreSQL and Neo4j schemas, applied by db/migrate.py
├── docker-compose.yml         # PostgreSQL / TimescaleDB and Neo4j
├── evaluation/                # Early privacy test
├── tests/                     # Automated tests
├── docs/                      # Development plan, status and privacy proposal
│
├── data/
│   ├── clients.csv            # 50 rows: 5 clients × 10 rounds telemetry (CPU, RAM, BW, Time, Loss, Acc, Status)
│   ├── rounds.csv             # 10 rows: Global accuracy, loss, communication MB, round duration
│   ├── experiments.csv        # 3 experiments: FedAvg vs FedProx across IID and Non-IID distributions
│   ├── lineage.json           # Complete directed graph relationships & anomaly metadata
│   ├── straggler_metrics.json # Straggler model test results
│   └── straggler_telemetry.csv # Training data (generated, not in Git)
│
├── models/
│   └── straggler_model.joblib # Trained model (generated, not in Git)
│
├── requirements.txt           # Python package dependencies
├── requirements-dev.txt       # Adds test and code generation tools
├── Readme                     # Quick-start commands
└── README.md                  # Documentation and demo guide
```

---

## ⚙️ Installation & Setup

### 1. Clone & Setup Environment
Use **Python 3.12**. Flower's simulation backend is not available on Windows with Python 3.13.
```bash
# Clone the repository
git clone <repo-url>
cd BE-Project

# Create and activate a virtual environment
# Windows:
py -3.12 -m venv .venv
.venv\Scripts\activate
# Linux/macOS:
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies, including test tools
pip install -r requirements-dev.txt
```

### 2. Generate Simulated Metadata
Run the simulation backend to produce all CSV files and lineage JSON:
```bash
python simulation.py
python lineage.py
```

### 3. Train the Straggler Detection Model (optional)
```bash
python telemetry_generator.py --runs 400
python straggler_model.py
```
This writes the training data, the model and its test results. See [Straggler Detection Model](#straggler-detection-model) for details. The dashboard runs without this step.

### 4. Launch the Observability Dashboard
```bash
streamlit run app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

### 5. Run the Tests
```bash
pytest
```
Database tests are skipped unless the databases are running (see below).

### 6. Run Real Federated Training
```bash
python -m fl.run --fault client-3:6,7:slow:4 --fault client-2:4:disconnect
```
This trains a small CNN on CIFAR-100 with 5 simulated clients for 10 rounds. The first run downloads the dataset (about 170 MB). Add `--dataset synthetic` for a quick trial without the download, or `--help` for all options.

Each run is saved in `runs/<experiment>/`:

| File | Contents |
|---|---|
| `events.jsonl` | One lineage event per aggregation: the updates, their weights and hashes, and the previous and new model |
| `rounds.jsonl` | Accuracy, loss, client metrics and failures for each round |
| `faults.json` | Faults injected on purpose, kept apart so detectors can be scored against them |
| `checkpoints/` | Every global model, for rollback |

The dashboard does not show these runs yet; it still uses the simulated data in `data/`.

### 7. Start the Databases (needed from Increment 1)
Install Docker, copy `.env.example` to `.env`, and set your own passwords. Then:
```bash
docker compose up -d --wait
python -m db.migrate
```
To include the database tests, set `FEDLINEAGE_TEST_POSTGRES=1` and `FEDLINEAGE_TEST_NEO4J=1` before running `pytest`.

---

<a id="straggler-detection-model"></a>
## 🤖 Straggler Detection Model

The model predicts whether a client is a straggler in a given round.

* **Training data:** 80,215 rows from 400 simulated runs, each with 5–15 clients and 10–30 rounds. About 2% of rows are stragglers.
* **Faults:** CPU contention, memory pressure, network problems, and all three combined. Healthy clients can also have slow hardware, large batches, busy CPUs or brief network drops, so one high reading is not enough to identify a straggler.
* **Labels:** Each simulated fault has a hidden severity from 0 to 1. A client is a straggler at 0.5 or above. The model never sees the severity.
* **Inputs:** CPU, memory, bandwidth, training time, loss and accuracy. Each is also compared with the other clients in the round and with the client's own earlier rounds.
* **Algorithm:** Gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`).

### Results
The runs are split 70% / 15% / 15% into training, validation and test sets. These are the test results:

| Method | Precision | Recall | F1 |
|---|---|---|---|
| **Straggler model** | 0.84 | 0.86 | **0.85** |
| Rule: training time vs. the client's own past | 0.42 | 0.70 | 0.52 |
| Rule: training time vs. other clients | 0.18 | 0.43 | 0.26 |

Accuracy is not reported because always predicting "healthy" would score about 98%.

More data helps at first: F1 rises from 0.67 with 5 training runs to 0.82 with 25, then slowly to 0.85 with all 280. In the demo data (`data/clients.csv`), the model flags only C3 in Round 7.

### Use the Model
```python
import pandas as pd
from straggler_model import predict

result = predict(pd.read_csv("data/clients.csv"))
print(result[["client_id", "round", "straggler_probability", "predicted_status"]])
```
Pass all clients and all rounds so far, because the model compares them with each other.

### Limitations
* The results measure detection of simulated faults. Performance on real FL clients has not been tested.
* The dashboard does not use the model yet. It shows the `status` column set by `simulation.py`.

---

## 🖥️ Review 3 Final Demo Flow & Script

Use this exact step-by-step script during your Review 3 demonstration:

### Step 1: Opening
* **Action:** Open `http://localhost:8501` to the FedLineage dashboard.
* **Script:**  
  > *"This is our current proof-of-concept implementation of the FedLineage observability layer for Federated Learning."*

### Step 2: Show Overview Page
* **Action:** Point to the 5 top KPI cards (Clients: 5, Rounds: 10, Final Accuracy: 86.4%, Communication: 202.7 MB, Stragglers: 1) and the accuracy/loss/communication charts.
* **Script:**  
  > *"Instead of tracking only model accuracy, we also capture execution metadata such as communication cost, training time, and client participation."*

### Step 3: Go to Client Health Page
* **Action:** Switch to `💻 Client Health` in the sidebar and show Round 7. Point to Client C3 in the table and the red anomaly detection box.
* **Script:**  
  > *"Here we can observe the operational state of individual clients. In our simulated scenario, Client C3 has unusually high resource utilization (CPU 93.5%, RAM 90.5%), low network bandwidth (1.6 MB/s), and significantly higher training latency (44.8s)."*

### Step 4: Go to Model Lineage Page
* **Action:** Switch to `🧬 Model Lineage` in the sidebar. Select Global Model V7. Show the directed provenance graph: `Client -> Local Update -> Round 7 -> Global Model V7` with C3 highlighted in red (⚠).
* **Script:**  
  > *"The key innovation of FedLineage is that we don't just know that Model V7 degraded (dropping to 80.8%). We can reconstruct the provenance chain and trace the model version back through its participating rounds and client updates."*

### Step 5: Show Root-Cause Panel
* **Action:** Scroll down to the `Model V7 Investigation` panel.
* **Script:**  
  > *"The system identifies Client C3 as a potential contributing straggler based on its telemetry. This is currently a simulated proof-of-concept; the full automated root-cause engine will be expanded in future work."*

### Step 6: Show Experiment Comparison Page
* **Action:** Switch to `🧪 Experiment Comparison` in the sidebar. Show the comparison table and the bar/scatter charts comparing FedAvg (IID vs Non-IID) and FedProx.
* **Script:**  
  > *"Finally, the platform allows operators to compare different FL configurations using multiple dimensions — accuracy, training duration, and communication cost — rather than accuracy alone."*

### Step 7: Show the Straggler Model (optional)
* **Action:** Before the demo, run `python telemetry_generator.py` once. Then run `python straggler_model.py` in a terminal and show the results table and the flagged client.
* **Script:**  
  > *"We also trained a straggler detection model on simulated telemetry. On simulated runs it had not seen, it reaches an F1 score of 0.85, compared with 0.52 for the better of two simple training-time rules. In our demo data it flags only Client C3 in Round 7. Testing it on real clients and connecting it to the dashboard are future work."*

---

## 🎯 Review 3 Success Statement
> *"We have implemented a working proof-of-concept of the FedLineage observability layer. We simulate FL execution, collect execution metadata, visualize client health and experiment performance, and reconstruct model lineage to trace a simulated anomaly back to its client and training round."*
