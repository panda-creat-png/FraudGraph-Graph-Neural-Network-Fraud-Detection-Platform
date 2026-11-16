# FraudGraph Model Card & Governance Specification

## 1. Model Details
- **Model Name:** FraudGraph Detection Suite (RuleEngine, HistGradientBoosting, GraphSAGE GNN)
- **Primary Architecture:** Inductive 2-Layer GraphSAGE Message-Passing Neural Network
- **Version:** 1.0.0
- **License:** MIT License
- **Frameworks:** PyTorch 2.15+ (CPU-optimized), scikit-learn 1.9+, NetworkX 3.7+

---

## 2. Intended Use & Boundaries
- **Intended Domain:** Financial transaction monitoring, anti-money laundering (AML) prioritization, and electronic payment fraud triage.
- **Role:** Decision-support prioritization. Outputs are probability-calibrated risk scores ($[0.0, 1.0]$) mapping to operational risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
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
| **Rule-Based Baseline** | 0.350 | 1.000 | 1.000 | 1.000 | 1.000 | 0.4615 |
| **Tabular HistGradientBoosting** | 0.999 | 1.000 | 0.9167 | 1.000 | 1.000 | 0.4615 |
| **GraphSAGE GNN** | 0.700 | 0.857 | 1.000 | 0.887 | 0.998 | 0.4615 |

*Note: In synthetic test evaluation with 12 positive fraud events in 520 test transactions (2.3% prevalence), reviewing the top 5% highest-risk transactions (26 transactions) captures 100% of all fraud instances.*

---

## 5. Model Limitations & Mitigations
1. **Cold Start Accounts:** New accounts without historical transactions have empty graph degree metrics.
   - *Mitigation:* Fallback to transaction-level features (amount, channel, device co-occurrence).
2. **Adversarial Evolution:** Sophisticated fraudsters who deliberately slow down velocity or swap devices periodically.
   - *Mitigation:* Multi-hop neighborhood aggregation through GraphSAGE catches indirect relationships through intermediaries.
3. **Imbalanced Topology:** In real financial networks, fraud accounts represent $< 0.1\%$ of volume.
   - *Mitigation:* Dynamic loss weighting (`pos_weight = N_neg / N_pos`) and Precision@Capacity operational thresholding.
