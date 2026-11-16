"""Synthetic transaction generator with planted financial crime topologies.

Produces realistic multi-account financial transaction graphs with planted:
1. Rapid velocity bursts (carding / automated account draining)
2. Shared device/IP nexus (fraud syndicate multi-accounting)
3. Circular wash-trading cycles (layering / cyclic fund movement)
4. Coordinated fan-in / fan-out mule rings (smurfing / aggregation)

All labels are explicitly marked as synthetic to preserve integrity.
"""

import math
import random
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np


class SyntheticDataGenerator:
    """Generates synthetic accounts and transactions with planted suspicious graph patterns."""

    def __init__(
        self,
        num_accounts: int = 250,
        num_transactions: int = 3500,
        fraud_ratio: float = 0.05,
        start_time: Optional[datetime] = None,
        duration_days: int = 7,
        seed: int = 42
    ):
        self.num_accounts = num_accounts
        self.num_transactions = num_transactions
        self.fraud_ratio = fraud_ratio
        self.duration_days = duration_days
        # Use fixed reference base time if start_time is None for exact seed reproducibility
        self.start_time = start_time or datetime(2026, 1, 1, 0, 0, 0)
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _gen_hex(self, prefix: str = "", length: int = 10) -> str:
        hex_str = uuid.UUID(int=self.rng.getrandbits(128)).hex[:length]
        return f"{prefix}{hex_str}" if prefix else hex_str

    def generate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate both accounts and transactions DataFrames."""
        accounts = self._generate_accounts()
        transactions = self._generate_transactions(accounts)
        return accounts, transactions

    def _generate_accounts(self) -> pd.DataFrame:
        """Create baseline account pool with behavioral archetypes."""
        account_list = []
        account_types = ["consumer"] * int(self.num_accounts * 0.85) + \
                        ["merchant"] * int(self.num_accounts * 0.10) + \
                        ["business"] * (self.num_accounts - int(self.num_accounts * 0.85) - int(self.num_accounts * 0.10))

        self.rng.shuffle(account_types)

        for i in range(self.num_accounts):
            acc_id = f"ACC_{i:05d}"
            acc_type = account_types[i]
            # Account creation staggered before or within observation window
            days_prior = self.rng.randint(30, 730) if acc_type != "consumer" else self.rng.randint(5, 365)
            created_at = self.start_time - timedelta(days=days_prior)
            
            # Primary device fingerprint for normal behavior
            primary_device = f"DEV_{uuid.UUID(int=self.rng.getrandbits(128)).hex[:10]}"
            primary_ip = f"192.168.{self.rng.randint(1, 254)}.{self.rng.randint(1, 254)}"

            account_list.append({
                "account_id": acc_id,
                "account_type": acc_type,
                "created_at": created_at,
                "primary_device": primary_device,
                "primary_ip": primary_ip,
                "initial_risk_score": 0.0,
                "is_compromised": False
            })

        return pd.DataFrame(account_list)

    def _generate_transactions(self, accounts_df: pd.DataFrame) -> pd.DataFrame:
        """Generate normal transactions interleaved with planted fraud topologies."""
        accounts = accounts_df.to_dict(orient="records")
        consumer_ids = [a["account_id"] for a in accounts if a["account_type"] == "consumer"]
        merchant_ids = [a["account_id"] for a in accounts if a["account_type"] == "merchant"]
        business_ids = [a["account_id"] for a in accounts if a["account_type"] == "business"]
        all_ids = [a["account_id"] for a in accounts]
        device_map = {a["account_id"]: a["primary_device"] for a in accounts}
        ip_map = {a["account_id"]: a["primary_ip"] for a in accounts}

        total_tx = self.num_transactions
        num_fraud_tx = int(total_tx * self.fraud_ratio)
        num_normal_tx = total_tx - num_fraud_tx

        transactions: List[Dict] = []

        # 1. Generate Normal Background Transactions
        for _ in range(num_normal_tx):
            sender_id = self.rng.choice(consumer_ids)
            # Normal distribution of recipients: 65% merchant, 25% consumer-to-consumer, 10% business
            target_type_roll = self.rng.random()
            if target_type_roll < 0.65 and merchant_ids:
                receiver_id = self.rng.choice(merchant_ids)
            elif target_type_roll < 0.90:
                receiver_id = self.rng.choice(consumer_ids)
            else:
                receiver_id = self.rng.choice(business_ids or consumer_ids)

            if sender_id == receiver_id:
                receiver_id = self.rng.choice([i for i in all_ids if i != sender_id])

            # Random timestamp across duration with diurnal weighting
            day_offset = self.rng.uniform(0, self.duration_days)
            # Diurnal activity peak around midday
            hour_offset = self.rng.betavariate(2.5, 2.0) * 24
            tx_time = self.start_time + timedelta(days=int(day_offset), hours=hour_offset, minutes=self.rng.uniform(0, 59))

            # Log-normal transaction amount (mean ~$45, standard deviation 1.2)
            amount = round(float(self.np_rng.lognormal(mean=3.8, sigma=1.0)), 2)
            amount = max(1.50, min(amount, 4500.0))

            channel = self.rng.choices(
                ["mobile", "web", "pos", "atm", "wire"],
                weights=[0.55, 0.25, 0.15, 0.03, 0.02]
            )[0]

            # 96% use primary device, 4% temporary device
            dev_id = device_map[sender_id] if self.rng.random() < 0.96 else self._gen_hex(prefix="DEV_", length=10)
            ip_addr = ip_map[sender_id]

            mcc = self.rng.choice(["grocery", "electronics", "dining", "utilities", "travel", "retail", "general"])

            transactions.append({
                "transaction_id": self._gen_hex(prefix="TX_", length=12),
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "timestamp": tx_time,
                "amount": amount,
                "currency": "USD",
                "channel": channel,
                "device_id": dev_id,
                "ip_address": ip_addr,
                "merchant_category": mcc,
                "synthetic_is_fraud": 0,
                "synthetic_pattern": "normal"
            })

        # 2. Plant Suspicious Pattern 1: Rapid Velocity Bursts
        burst_tx_count = int(num_fraud_tx * 0.25)
        while burst_tx_count > 0:
            burst_len = min(self.rng.randint(4, 8), burst_tx_count)
            burst_tx_count -= burst_len
            victim_sender = self.rng.choice(consumer_ids)
            burst_start = self.start_time + timedelta(
                days=self.rng.uniform(1, self.duration_days - 1),
                hours=self.rng.uniform(0, 23)
            )
            # Burst transactions in rapid succession (10 to 90 seconds apart)
            curr_time = burst_start
            for b_idx in range(burst_len):
                curr_time += timedelta(seconds=self.rng.uniform(15, 90))
                rec = self.rng.choice([i for i in all_ids if i != victim_sender])
                amt = round(self.rng.uniform(250.0, 1800.0), 2)
                transactions.append({
                    "transaction_id": self._gen_hex(prefix="TX_BURST_", length=10),
                    "sender_id": victim_sender,
                    "receiver_id": rec,
                    "timestamp": curr_time,
                    "amount": amt,
                    "currency": "USD",
                    "channel": "mobile",
                    "device_id": device_map[victim_sender],
                    "ip_address": ip_map[victim_sender],
                    "merchant_category": "electronics",
                    "synthetic_is_fraud": 1,
                    "synthetic_pattern": "rapid_velocity"
                })

        # 3. Plant Suspicious Pattern 2: Shared Device Nexus
        shared_dev_tx_count = int(num_fraud_tx * 0.25)
        syndicate_device = f"DEV_FRAUD_NEXUS_{self.rng.randint(100, 999)}"
        syndicate_ip = "198.51.100.77"
        syndicate_accounts = self.rng.sample(consumer_ids, k=min(6, len(consumer_ids)))
        for _ in range(shared_dev_tx_count):
            s_acc = self.rng.choice(syndicate_accounts)
            r_acc = self.rng.choice([i for i in all_ids if i not in syndicate_accounts])
            tx_time = self.start_time + timedelta(
                days=self.rng.uniform(1, self.duration_days - 0.5),
                hours=self.rng.uniform(0, 23),
                minutes=self.rng.uniform(0, 59)
            )
            transactions.append({
                "transaction_id": self._gen_hex(prefix="TX_SHRDEV_", length=10),
                "sender_id": s_acc,
                "receiver_id": r_acc,
                "timestamp": tx_time,
                "amount": round(self.rng.uniform(300.0, 2500.0), 2),
                "currency": "USD",
                "channel": "web",
                "device_id": syndicate_device,
                "ip_address": syndicate_ip,
                "merchant_category": "crypto_exchange",
                "synthetic_is_fraud": 1,
                "synthetic_pattern": "shared_device_nexus"
            })

        # 4. Plant Suspicious Pattern 3: Circular Wash-Trading Cycles (A -> B -> C -> A)
        cycle_tx_count = int(num_fraud_tx * 0.25)
        num_cycles = max(1, cycle_tx_count // 3)
        for c in range(num_cycles):
            cycle_nodes = self.rng.sample(consumer_ids, k=3)
            cycle_base_time = self.start_time + timedelta(
                days=self.rng.uniform(1, self.duration_days - 1),
                hours=self.rng.uniform(1, 22)
            )
            base_amt = round(self.rng.uniform(1500.0, 3500.0), 2)
            # A -> B
            t1 = cycle_base_time
            transactions.append({
                "transaction_id": f"TX_CYCLE_{c}_1",
                "sender_id": cycle_nodes[0],
                "receiver_id": cycle_nodes[1],
                "timestamp": t1,
                "amount": base_amt,
                "currency": "USD",
                "channel": "wire",
                "device_id": device_map[cycle_nodes[0]],
                "ip_address": ip_map[cycle_nodes[0]],
                "merchant_category": "wire_transfer",
                "synthetic_is_fraud": 1,
                "synthetic_pattern": "cycle_wash"
            })
            # B -> C (15-45 minutes later, slightly shaved amount)
            t2 = t1 + timedelta(minutes=self.rng.uniform(15, 45))
            transactions.append({
                "transaction_id": f"TX_CYCLE_{c}_2",
                "sender_id": cycle_nodes[1],
                "receiver_id": cycle_nodes[2],
                "timestamp": t2,
                "amount": round(base_amt * 0.98, 2),
                "currency": "USD",
                "channel": "wire",
                "device_id": device_map[cycle_nodes[1]],
                "ip_address": ip_map[cycle_nodes[1]],
                "merchant_category": "wire_transfer",
                "synthetic_is_fraud": 1,
                "synthetic_pattern": "cycle_wash"
            })
            # C -> A (20-60 minutes later, closing cycle)
            t3 = t2 + timedelta(minutes=self.rng.uniform(20, 60))
            transactions.append({
                "transaction_id": f"TX_CYCLE_{c}_3",
                "sender_id": cycle_nodes[2],
                "receiver_id": cycle_nodes[0],
                "timestamp": t3,
                "amount": round(base_amt * 0.96, 2),
                "currency": "USD",
                "channel": "wire",
                "device_id": device_map[cycle_nodes[2]],
                "ip_address": ip_map[cycle_nodes[2]],
                "merchant_category": "wire_transfer",
                "synthetic_is_fraud": 1,
                "synthetic_pattern": "cycle_wash"
            })

        # 5. Plant Suspicious Pattern 4: Coordinated Fan-In / Fan-Out Mule Ring
        mule_tx_count = max(4, num_fraud_tx - len([t for t in transactions if t["synthetic_is_fraud"] == 1]))
        mule_account = self.rng.choice(consumer_ids)
        smurf_senders = self.rng.sample([i for i in consumer_ids if i != mule_account], k=min(5, len(consumer_ids) - 1))
        cashout_target = self.rng.choice([i for i in all_ids if i not in smurf_senders and i != mule_account])

        mule_base_time = self.start_time + timedelta(
            days=self.rng.uniform(2, self.duration_days - 1),
            hours=self.rng.uniform(2, 20)
        )
        total_smurfed = 0.0
        for s_idx, smurf in enumerate(smurf_senders):
            s_time = mule_base_time + timedelta(minutes=s_idx * 12 + self.rng.uniform(1, 5))
            amt = round(self.rng.uniform(400.0, 950.0), 2)
            total_smurfed += amt
            transactions.append({
                "transaction_id": self._gen_hex(prefix=f"TX_MULE_IN_{s_idx}_", length=6),
                "sender_id": smurf,
                "receiver_id": mule_account,
                "timestamp": s_time,
                "amount": amt,
                "currency": "USD",
                "channel": "mobile",
                "device_id": device_map[smurf],
                "ip_address": ip_map[smurf],
                "merchant_category": "p2p_transfer",
                "synthetic_is_fraud": 1,
                "synthetic_pattern": "mule_ring"
            })

        # Aggregator cash out to final target within 1 hour of last smurf
        cashout_time = mule_base_time + timedelta(minutes=len(smurf_senders) * 12 + 35)
        transactions.append({
            "transaction_id": self._gen_hex(prefix="TX_MULE_OUT_", length=6),
            "sender_id": mule_account,
            "receiver_id": cashout_target,
            "timestamp": cashout_time,
            "amount": round(total_smurfed * 0.95, 2),
            "currency": "USD",
            "channel": "wire",
            "device_id": device_map[mule_account],
            "ip_address": ip_map[mule_account],
            "merchant_category": "overseas_wire",
            "synthetic_is_fraud": 1,
            "synthetic_pattern": "mule_ring"
        })

        # Convert to DataFrame, sort chronologically, and assign clean index
        tx_df = pd.DataFrame(transactions)
        tx_df["timestamp"] = pd.to_datetime(tx_df["timestamp"])
        tx_df = tx_df.sort_values(by="timestamp").reset_index(drop=True)

        return tx_df
