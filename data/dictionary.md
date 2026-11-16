# FraudGraph Data Dictionary

## 1. Accounts Table (`accounts`)
Represents legal entities, individual bank customers, merchants, or financial counterparties participating in the transaction network.

| Field Name | Type | Nullable | Description | Example Values |
|:---|:---|:---|:---|:---|
| `account_id` | String(64) | No | Primary key identifier for the account. | `ACC_00042`, `ACC_00199` |
| `account_type` | String(32) | No | Behavioral category of the account. | `consumer`, `merchant`, `business` |
| `created_at` | DateTime | No | Account onboarding timestamp (UTC). | `2026-05-10 14:22:00` |
| `initial_risk_score`| Float | No | Baseline risk assessed at KYC onboarding (`0.0` - `1.0`). | `0.0`, `0.15` |
| `is_compromised` | Boolean | No | Known flag if account credentials were previously leaked. | `false`, `true` |

---

## 2. Transactions Table (`transactions`)
Represents directed financial value transfers between accounts over time.

| Field Name | Type | Nullable | Description | Example Values |
|:---|:---|:---|:---|:---|
| `transaction_id` | String(64) | No | Unique transaction identifier. | `TX_e4b109c12a88` |
| `sender_id` | String(64) | No | Originating account ID (`accounts.account_id`). | `ACC_00012` |
| `receiver_id` | String(64) | No | Destination account ID (`accounts.account_id`). | `ACC_00085` |
| `timestamp` | DateTime | No | Execution timestamp in UTC. Used for temporal graph cuts. | `2026-11-12 09:15:30` |
| `amount` | Float | No | Transaction transfer amount in USD currency (> 0). | `42.50`, `1850.00` |
| `currency` | String(3) | No | ISO 4217 currency code. | `USD` |
| `channel` | String(32) | No | Delivery channel. | `mobile`, `web`, `pos`, `atm`, `wire` |
| `device_id` | String(64) | Yes | Device hardware fingerprint identifier. | `DEV_9a8f21c001` |
| `ip_address` | String(64) | Yes | Source IP address. | `192.168.1.45`, `198.51.100.77` |
| `merchant_category`| String(64) | Yes | Merchant Category Code (MCC) classification. | `grocery`, `crypto_exchange`, `wire_transfer` |
| `synthetic_is_fraud`| Integer | No | Ground truth synthetic label (`0` = normal, `1` = suspicious). | `0`, `1` |
| `synthetic_pattern`| String(64) | No | Planted financial crime topology classification. | `normal`, `rapid_velocity`, `shared_device_nexus`, `cycle_wash`, `mule_ring` |

---

## 3. Alerts Table (`alerts`)
Stores model inference results, risk scores, and human-in-the-loop investigation workflows.

| Field Name | Type | Nullable | Description | Example Values |
|:---|:---|:---|:---|:---|
| `alert_id` | String(64) | No | Primary key for the generated triage alert. | `ALT_9f48a12e` |
| `transaction_id` | String(64) | No | Scored transaction reference. | `TX_BURST_1a2b3c` |
| `timestamp` | DateTime | No | Event scoring timestamp (UTC). | `2026-11-12 09:15:32` |
| `risk_score` | Float | No | Calibrated risk probability (`0.00` - `1.00`). | `0.942` |
| `risk_level` | String(16) | No | Categorical tier based on validation-set thresholds. | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` |
| `model_name` | String(64) | No | Detection algorithm generating the score. | `GraphSAGE_GNN`, `HistGradientBoosting`, `RuleEngine` |
| `explanation_summary`| Text | No | Human-readable bulleted evidence summary. | `High velocity: 6 transactions in 12 min; Shared device nexus` |
| `explanation_details`| JSON | Yes | Structured feature importances, neighborhood subgraphs, and rule triggers. | `{ "top_features": {...}, "cycle_detected": true }` |
| `status` | String(32) | No | Triage state in operational compliance queue. | `NEW`, `INVESTIGATING`, `CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `RESOLVED` |
| `notes` | Text | Yes | Investigator case notes. | `Account owner contacted; unauthorized mobile SIM swap confirmed.` |
| `reviewed_at` | DateTime | Yes | Timestamp of investigator disposition. | `2026-11-12 10:45:00` |
