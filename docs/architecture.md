# FraudGraph Architecture & Technical Specification

## 1. High-Level System Architecture

FraudGraph models financial transaction networks as dynamic, time-stamped directed multigraphs $\mathcal{G}(t) = (\mathcal{V}, \mathcal{E}(t))$, where:
- $\mathcal{V}$ denotes financial accounts (consumer accounts, merchant receivers, business entities).
- $\mathcal{E}(t)$ denotes individual value transfers executed at timestamp $t$, annotated with attributes including amount, channel, device fingerprint, and IP address.

```mermaid
flowchart TD
    subgraph Data Ingestion & Storage
        SYNTH[Synthetic Transaction Generator\nBurst, Ring, Cycle & Nexus Plants]
        PUB[Public Dataset Adapter\nPaySim Schema Mapper]
        DB[(Persistent Relational Storage\nSQLite / PostgreSQL)]
    end

    subgraph Temporal Graph Engine
        SLICER[Temporal Window Slicer\nWindow: [t - W, t)]
        NX[NetworkX Dynamic Multigraph\nZero Leakage Graph Snapshots]
        METRICS[Topological Metric Engine\nHHI, Reciprocity, 3-Cycles, Ego-Density]
    end

    subgraph Feature Engineering
        FEAT[Zero-Leakage Incremental Extractor\nBehavioral + Topological + Structural]
    end

    subgraph Model Suite & Validation
        RULE[Rule-Based Heuristic Baseline]
        TAB[Tabular HistGradientBoosting]
        GNN[GraphSAGE Inductive 2-Hop GNN]
        EVAL[Validation-Only Threshold Tuner\nConstraint: 5% Review Capacity]
    end

    subgraph Serving & Visualization
        API[FastAPI Service\nScore, Batch, Subgraphs, Triage]
        STREAM[Chronological Stream Replay Engine]
        DASH[Streamlit Investigator Dashboard]
    end

    SYNTH --> DB
    PUB --> DB
    DB --> SLICER
    SLICER --> NX
    NX --> METRICS
    METRICS --> FEAT
    FEAT --> RULE & TAB & GNN
    RULE & TAB & GNN --> EVAL
    EVAL --> API
    STREAM --> API
    API --> DASH
```

---

## 2. Temporal Leakage Prevention (Strict Time-Slicing)

In dynamic fraud detection, standard random cross-validation leaks future information into past predictions (e.g. knowing account $B$ is a fraud ring aggregator tomorrow falsely inflates today's prediction).

### Temporal Window Invariance
For any transaction $e_i = (u, v, t_i)$, features $\mathbf{x}_i$ are strictly derived from:
$$\mathcal{G}(t_i) = \{ e_j \in \mathcal{E} \mid t_i - W \le t_j < t_i \}$$
Where:
- $W$ is the lookback horizon (e.g. 7 days).
- Any event where $t_j \ge t_i$ is **strictly filtered out**.
- The time split partition ensures:
  $$\max(t_{\text{train}}) < \min(t_{\text{val}}) \le \max(t_{\text{val}}) < \min(t_{\text{test}})$$

---

## 3. Graph Neural Network Formulation: Inductive GraphSAGE

Rather than transductive node embeddings, FraudGraph implements an inductive GraphSAGE architecture that generalizes to unseen accounts at inference time.

### 1-Hop & 2-Hop Neighbor Aggregation
For each account $u \in \mathcal{V}$ at layer $l \in \{1, 2\}$:
$$\mathbf{h}_{\mathcal{N}(u)}^{(l)} = \text{Mean}_{v \in \mathcal{N}(u)} \left( \mathbf{h}_v^{(l-1)} \right)$$
$$\mathbf{h}_u^{(l)} = \text{LayerNorm}\left( \text{ReLU}\left( \mathbf{W}_{\text{self}}^{(l)} \mathbf{h}_u^{(l-1)} + \mathbf{W}_{\text{neigh}}^{(l)} \mathbf{h}_{\mathcal{N}(u)}^{(l)} + \mathbf{b}^{(l)} \right) \right)$$

### Edge Representation & Risk Head
For a transaction $(u \to v)$ with edge features $\mathbf{e}_{uv}$:
$$\mathbf{z}_{uv} = \left[ \mathbf{h}_u^{(2)} \,\|\, \mathbf{h}_v^{(2)} \,\|\, |\mathbf{h}_u^{(2)} - \mathbf{h}_v^{(2)}| \,\|\, (\mathbf{h}_u^{(2)} \odot \mathbf{h}_v^{(2)}) \,\|\, \mathbf{e}_{uv} \right]$$
$$\hat{y}_{uv} = \sigma\left( \mathbf{W}_2 \, \text{ReLU}(\mathbf{W}_1 \mathbf{z}_{uv} + \mathbf{b}_1) + b_2 \right)$$

### Loss Function with Positive Class Imbalance Weighting
Because fraud occurs in $\approx 5\%$ of transactions, binary cross-entropy applies positive weighting:
$$\mathcal{L} = -\sum_{i} \left[ w_{\text{pos}} y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
Where $w_{\text{pos}} = \frac{N_{\text{neg}}}{N_{\text{pos}}}$.

---

## 4. Enterprise Streaming Extension (Apache Kafka Design Pattern)

In local demonstration mode, the built-in `StreamingSimulator` replays transactions chronologically in-memory. For enterprise distributed deployments, Kafka can be integrated as follows:

```mermaid
flowchart LR
    Ingest[Transaction Gateway] -->|Produce JSON| TopicIn[Kafka Topic:\nraw-transactions]
    TopicIn -->|Stream Consumption| Flink[Apache Flink / Faust App\nRolling Window State]
    Flink -->|Enriched Features| TopicFeat[Kafka Topic:\nenriched-features]
    TopicFeat -->|Real-Time Inference| GNNService[FraudGraph Scoring Pods]
    GNNService -->|High Risk Alerts| TopicAlerts[Kafka Topic:\nfraud-alerts]
    TopicAlerts -->|Case Ingestion| AlertDB[(PostgreSQL\nTriage Queue)]
```
