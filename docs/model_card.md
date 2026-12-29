# FraudGraph Model Card & Governance Specification

## 1. Model Details
- **Model Name:** FraudGraph Detection Suite (RuleEngine, HistGradientBoosting, GraphSAGE GNN)
- **Primary Architecture:** HistGradientBoosting using historical transaction and graph features
- **Version:** 1.0.0
- **License:** MIT License
- **Frameworks:** PyTorch 2.15+ (CPU-optimized), scikit-learn 1.9+, NetworkX 3.7+

---

## 2. Intended Use & Boundaries
- **Intended Domain:** Financial transaction monitoring, anti-money laundering (AML) prioritization, and electronic payment fraud triage.
- **Role:** Decision-support prioritization. Outputs are model risk scores ($[0.0, 1.0]$) mapping to operational risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Out-of-Scope Use:** The model **MUST NOT** be used as autonomous judge or legal conviction mechanism. Flagged transactions represent elevated statistical anomaly and require review by a qualified compliance investigator.

---

## 3. Training & Validation Protocol
- **Dataset:** Synthetic multi-account financial transaction graph with planted financial crime topologies (rapid velocity bursts, multi-account device nexus, 3-cycle circular wash trading, fan-in mule rings).
- **Split Strategy:** Strict chronological time split:
  - **Train:** Earliest 70% of chronological transactions
  - **Validation:** Middle 15% of transactions (used exclusively for hyperparameter and threshold selection)
  - **Test:** Final 15% of transactions (holdout unseen future horizon)
- **Threshold Selection Strategy:** Optimal F1 maximization on the validation partition. Test partition is strictly evaluated against this pre-locked threshold to avoid data snooping.

---

## 4. Benchmark Performance (Holdout Test Set)

| Model Architecture | Threshold | Precision | Recall | PR-AUC | ROC-AUC | Precision @ 5% Capacity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Rule-Based Baseline** | 0.21 | 0.4286 | 1.0000 | 1.0000 | 1.0000 | 0.4615 |
| **HistGradientBoosting (default)** | 0.18 | 0.9231 | 1.0000 | 1.0000 | 1.0000 | 0.4615 |
| **GraphSAGE GNN** | 0.88 | 0.7143 | 0.8333 | 0.8737 | 0.9975 | 0.4615 |

The default is `ACTIVE_MODEL=tabular`. Set `ACTIVE_MODEL=gnn` before starting the API to use the neural network. An explicit request override takes priority. The simulator follows the API default.

With the bundled weights, validation F1 was 0.9286 for boosting and 0.8772 for GraphSAGE. On 520 subsequent synthetic transfers, boosting detected 12 of 12 fraud cases with one false alarm. GraphSAGE detected 10 with four false alarms. GraphSAGE now scores each row independently, matching single-request inference. Both models retained their saved thresholds.

Run `python -m fraudgraph.models.benchmark` with the original cached transactions and weights to reproduce the comparison. Across three additional synthetic streams (seeds 101, 202 and 303), boosting missed 17 of 402 positives and raised 33 false alarms. GraphSAGE missed 35 and raised 55. These streams share the same generator. Real-world performance and calibration remain unverified.

---

## 5. Model Limitations & Mitigations
1. **Cold Start Accounts:** New accounts without historical transactions have empty graph degree metrics.
   - *Mitigation:* Fallback to transaction-level features (amount, channel, device co-occurrence).
2. **Adversarial Evolution:** Sophisticated fraudsters who deliberately slow down velocity or swap devices periodically.
   - *Mitigation:* Multi-hop neighborhood aggregation through GraphSAGE catches indirect relationships through intermediaries.
3. **Imbalanced Topology:** In real financial networks, fraud accounts represent $< 0.1\%$ of volume.
   - *Mitigation:* Dynamic loss weighting (`pos_weight = N_neg / N_pos`) and Precision@Capacity operational thresholding.
