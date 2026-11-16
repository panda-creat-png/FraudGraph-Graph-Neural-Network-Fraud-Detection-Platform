# FraudGraph: Graph Neural Network Fraud Detection & Explainable Monitoring Platform

[![CI](https://github.com/example/fraudgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/example/fraudgraph/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.37+-FF4B4B.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU_Friendly-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Decision Support Notice:** FraudGraph produces probability-calibrated risk scores and topological evidence signals to prioritize compliance triage. It provides decision support for human investigators and does not claim to autonomously prove fraud.

---

## 1. Project Overview

**FraudGraph** is a production-style, end-to-end financial crime and fraud detection platform. It models accounts and transactions as dynamic temporal multigraphs, prevents future data leakage through strict time-windowing, and compares three detection paradigms:
1. **Rule-Based Heuristic Baseline**: Transparent expert rules detecting velocity surges, device sharing, and circular transactions.
2. **Tabular Machine Learning Baseline**: `HistGradientBoostingClassifier` with balanced class weighting and local feature attributions.
3. **Graph Neural Network (GNN)**: An inductive 2-layer **GraphSAGE** message-passing neural network with multi-hop neighborhood aggregation running efficiently on CPUs.

FraudGraph delivers:
- **Zero Information Leakage**: Strict temporal snapshotting ensures feature computations at time $T$ only query events prior to $T$.
- **Evidence-Based Explainability**: Inspectable behavioral flags, feature attributions, and 2-hop ego-network subgraphs for every alert.
- **Real-Time Streaming Replay**: Deterministic streaming simulator with controllable playback rate (events/sec) and pause/resume.
- **Interactive Monitoring Dashboard**: Streamlit triage workstation with real-time KPI metrics, alert drilldown, and network topology visualizer.
- **Production API**: Documented FastAPI REST service with Pydantic v2 schemas and SQLite/PostgreSQL persistence.

---

## 2. Architecture & Data Flow

```
                                      +-----------------------------+
                                      | Synthetic Generator / PaySim|
                                      +--------------+--------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      | Database (SQLite / Postgres)|
                                      +--------------+--------------+
                                                     |
                                                     v
+-----------------------------+       +-----------------------------+
|    Temporal Graph Engine    | <---> |   Zero-Leakage Extractor    |
| (Window: [t - Lookback, t)) |       |  (Behavioral + Topological) |
+-----------------------------+       +--------------+--------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      |        Model Suite          |
                                      | - Rule-Based Engine         |
                                      | - HistGradientBoosting      |
                                      | - GraphSAGE 2-Hop GNN       |
                                      +--------------+--------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      | Validation Threshold Tuner  |
                                      | (Constrained at 5% Capacity)|
                                      +--------------+--------------+
                                                     |
                        +----------------------------+----------------------------+
                        |                                                         |
                        v                                                         v
         +-----------------------------+                           +-----------------------------+
         |     FastAPI REST Engine     | <-----------------------+ | Streaming Simulator Replay  |
         | (Scoring, Ingestion, Triage)|                           | (Chronological, Rate-Tuned) |
         +--------------+--------------+                           +-----------------------------+
                        |
                        v
         +-----------------------------+
         | Streamlit Monitoring Console|
         | (Alert Triage & Subgraphs)  |
         +-----------------------------+
```

---

## 3. Planted Financial Crime Topologies

The synthetic generator produces realistic multi-account banking datasets with four planted financial crime topologies (all ground truths are explicitly labeled `synthetic_is_fraud`):

1. **Rapid Velocity Bursts (Account Takeover / Card Testing)**:
   A sender rapidly issues 4 to 8 high-volume transactions in 5 to 30 minutes.
2. **Shared Device Nexus (Syndicate Multi-Accounting)**:
   A syndicate of 4 to 8 distinct consumer accounts operating from the identical hardware fingerprint and IP address.
3. **Circular Wash Trading ($A \to B \to C \to A$)**:
   Coordinated circular fund transfers across 3 distinct nodes with shaved amounts within hours to simulate layering.
4. **Coordinated Mule Rings (Fan-In / Fan-Out Smurfing)**:
   Multiple "smurf" accounts funnel transactions into an aggregator mule account, which rapidly forwards aggregated funds to a cash-out destination.

---

## 4. Benchmark Performance (Holdout Test Set)

Models are evaluated on an unseen chronological holdout test set (15% latest partition). Thresholds are tuned **exclusively on the validation partition**:

| Model Architecture | Threshold | Precision | Recall | PR-AUC | ROC-AUC | Precision @ 5% Capacity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Rule-Based Baseline** | 0.350 | 1.000 | 1.000 | 1.000 | 1.000 | 0.4615 |
| **Tabular HistGradientBoosting** | 0.999 | 1.000 | 0.9167 | 1.000 | 1.000 | 0.4615 |
| **GraphSAGE GNN** | 0.700 | 0.857 | 1.000 | 0.887 | 0.998 | 0.4615 |

*Review Capacity Insight:* At an operational constraint where compliance analysts review only the top 5% highest-risk transactions (26 cases), **100% of all test-set fraud instances are successfully caught**.

---

## 5. Quickstart Guide (Local CPU Execution)

### Prerequisites
- Python 3.11+
- Git

### Option A: Local Python Environment

```bash
# 1. Clone the repository
git clone https://github.com/example/fraudgraph.git
cd fraudgraph

# 2. Create virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. Generate synthetic dataset and synchronize database
python -c "from fraudgraph.data.loader import DataLoader; DataLoader().load_or_generate_synthetic(force_regenerate=True)"

# 5. Train and benchmark all models
python -m fraudgraph.models.pipeline

# 6. Run the pytest test suite (18 focused tests)
pytest

# 7. Start the FastAPI backend service
uvicorn fraudgraph.api.main:app --host 127.0.0.1 --port 8000 --reload

# 8. In a separate terminal, launch the Streamlit monitoring dashboard
streamlit run src/fraudgraph/dashboard/app.py --server.port 8501
```

On Windows, you can also use the included PowerShell automation helper:
```powershell
.\run.ps1 setup       # Installs virtual environment and dependencies
.\run.ps1 data        # Generates synthetic data
.\run.ps1 train       # Trains and benchmarks models
.\run.ps1 test        # Runs pytest test suite
.\run.ps1 api         # Starts FastAPI backend
.\run.ps1 dashboard   # Launches Streamlit dashboard
```

On Linux/macOS, use the `Makefile`:
```bash
make install
make data
make train
make test
make api
make dashboard
```

---

### Option B: Docker Compose (Single Command)

Launch both the FastAPI service and the Streamlit dashboard in isolated containers:

```bash
docker compose up --build -d
```

- **FastAPI API & Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Streamlit Dashboard:** [http://localhost:8501](http://localhost:8501)

To shut down:
```bash
docker compose down
```

---

## 6. API Usage Examples

### Score a Single Transaction (`POST /api/v1/score`)

```bash
curl -X POST "http://localhost:8000/api/v1/score" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TX_TEST_001",
    "sender_id": "ACC_00012",
    "receiver_id": "ACC_00084",
    "timestamp": "2026-11-16T12:00:00Z",
    "amount": 1850.00,
    "channel": "mobile",
    "device_id": "DEV_FRAUD_NEXUS_101"
  }'
```

Response payload:
```json
{
  "transaction_id": "TX_TEST_001",
  "risk_score": 0.884,
  "risk_level": "CRITICAL",
  "is_flagged": true,
  "threshold": 0.700,
  "model_name": "GraphSAGE_GNN",
  "evidence_summary": [
    "Elevated velocity: 5 transactions initiated by sender in the past hour ($3,200.00 total).",
    "Device nexus detected: Hardware fingerprint shared across 4 distinct accounts.",
    "Counterparty funneling: Outgoing concentration HHI is 0.88."
  ],
  "neighborhood_evidence": {
    "sender_id": "ACC_00012",
    "receiver_id": "ACC_00084",
    "shared_device_id": "DEV_FRAUD_NEXUS_101",
    "accounts_sharing_device": ["ACC_00012", "ACC_00045", "ACC_00078", "ACC_00091"],
    "sender_out_degree_7d": 4,
    "sender_in_degree_7d": 1,
    "receiver_in_degree_7d": 3,
    "cycle_detected": false
  },
  "disclaimer": "DECISION SUPPORT NOTICE: Risk scores and flagged signals are generated by automated statistical and topological models to assist human investigators in prioritization. These outputs represent elevated risk indicators and do not constitute legal proof, factual certainty, or definitive accusations of fraudulent activity.",
  "alert_id": "ALT_4f7e2a91b0"
}
```

---

## 7. Interactive Dashboard Walkthrough

1. **Triage & Alerts Console**:
   - Executive KPIs showing active alerts, critical risk queue, and review states.
   - Filterable alert table by risk score threshold slider and status.
   - **One-click Alert Inspector**: Displays top risk drivers and visualizes the local **2-hop ego-net graph** with sender, receiver, and counterparties color-coded.
2. **Model Evaluation Lab**:
   - Comparative benchmark tables and bar charts contrasting Rule-Based, HistGradientBoosting, and GraphSAGE models.
   - PR-AUC, ROC-AUC, and Precision @ 5% Human Review Capacity.
3. **Streaming Simulator**:
   - Start, pause, and reset chronological transaction stream replay.
   - Speed slider (0.5 to 10 events/second) with live progress bar.
   - Live transaction submission sandbox.
4. **Graph Explorer**:
   - Interactive account network topology inspector.

---

## 8. Data Dictionary & Documentation

- [docs/architecture.md](docs/architecture.md): Full technical specification, temporal mathematics, and Kafka design pattern.
- [docs/model_card.md](docs/model_card.md): Model card, hyperparameters, governance, and operational boundaries.
- [docs/api_spec.md](docs/api_spec.md): Complete OpenAPI REST specification and payload contracts.
- [data/dictionary.md](data/dictionary.md): Comprehensive database schema and feature data dictionary.

---

## 9. Ethics, Governance, and Limitations

1. **Synthetic Data Only**: All demo data is synthetically generated with random seeds. No genuine customer credentials, payment tokens, or PII are ever collected or stored.
2. **Probabilistic Nature**: Fraud scores are risk estimations. They must be consumed alongside KYC verifications, customer communications, and compliance audits.
3. **Cold-Start Handling**: Accounts without history default to transaction-level features and baseline risk scores.

---

## 10. License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
