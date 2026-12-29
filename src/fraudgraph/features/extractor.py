"""Feature extractor for single transaction inference and batch training data preparation."""

import math
from datetime import datetime, timedelta
from itertools import groupby
from typing import Dict, Any, List, Optional
import networkx as nx
import numpy as np
import pandas as pd

from fraudgraph.features.definitions import FEATURE_NAMES
from fraudgraph.graph.metrics import GraphMetricsCalculator


class FeatureExtractor:
    """Extracts behavioral, temporal, and graph topological features for a transaction.

    Strictly guarantees that for a transaction at timestamp T, only events occurring
    strictly before T are queried.
    """

    def __init__(self, metrics_calculator: Optional[GraphMetricsCalculator] = None):
        self.metrics = metrics_calculator or GraphMetricsCalculator()

    def extract_single(
        self,
        tx: Dict[str, Any],
        historical_graph: nx.MultiDiGraph,
        device_accounts: Optional[Dict[str, set]] = None,
        ip_accounts: Optional[Dict[str, set]] = None
    ) -> Dict[str, float]:
        """Extract all model features for a single transaction given the historical graph snapshot."""
        features: Dict[str, float] = {}

        # 1. Transaction Attributes
        amt = float(tx["amount"])
        features["amount"] = amt
        features["log_amount"] = round(float(math.log1p(amt)), 4)

        ts = pd.to_datetime(tx["timestamp"]).to_pydatetime()
        features["hour_of_day"] = float(ts.hour)
        features["is_weekend"] = 1.0 if ts.weekday() >= 5 else 0.0

        channel = str(tx.get("channel", "mobile")).lower()
        features["channel_mobile"] = 1.0 if channel == "mobile" else 0.0
        features["channel_web"] = 1.0 if channel == "web" else 0.0
        features["channel_wire"] = 1.0 if channel == "wire" else 0.0
        features["channel_pos"] = 1.0 if channel == "pos" else 0.0

        sender_id = str(tx["sender_id"])
        receiver_id = str(tx["receiver_id"])
        device_id = str(tx["device_id"]) if pd.notna(tx.get("device_id")) else None
        ip_address = str(tx["ip_address"]) if pd.notna(tx.get("ip_address")) else None

        # 2. Sender Temporal Graph Metrics
        s_count_1h = 0
        s_amt_1h = 0.0
        s_count_24h = 0
        s_amt_24h = 0.0
        s_count_7d = 0
        s_amt_7d = 0.0
        s_receivers_7d = set()
        s_senders_7d = set()

        t_1h_ago = ts - timedelta(hours=1)
        t_24h_ago = ts - timedelta(hours=24)
        t_7d_ago = ts - timedelta(days=7)

        if sender_id in historical_graph:
            # Outgoing edges from sender
            for _, target, data in historical_graph.out_edges(sender_id, data=True):
                edge_t = data.get("timestamp")
                if edge_t and edge_t >= t_7d_ago:
                    edge_amt = float(data.get("amount", 0.0))
                    s_count_7d += 1
                    s_amt_7d += edge_amt
                    s_receivers_7d.add(target)

                    if edge_t >= t_24h_ago:
                        s_count_24h += 1
                        s_amt_24h += edge_amt

                    if edge_t >= t_1h_ago:
                        s_count_1h += 1
                        s_amt_1h += edge_amt

            # Incoming edges to sender in 7d
            for source, _, data in historical_graph.in_edges(sender_id, data=True):
                edge_t = data.get("timestamp")
                if edge_t and edge_t >= t_7d_ago:
                    s_senders_7d.add(source)

        features["sender_tx_count_1h"] = float(s_count_1h)
        features["sender_amount_sum_1h"] = round(s_amt_1h, 2)
        features["sender_tx_count_24h"] = float(s_count_24h)
        features["sender_amount_sum_24h"] = round(s_amt_24h, 2)
        features["sender_tx_count_7d"] = float(s_count_7d)
        features["sender_amount_sum_7d"] = round(s_amt_7d, 2)
        features["sender_out_degree_7d"] = float(len(s_receivers_7d))
        features["sender_in_degree_7d"] = float(len(s_senders_7d))
        features["sender_degree_ratio"] = round(
            float(len(s_senders_7d) + 1) / float(len(s_receivers_7d) + 1), 4
        )

        features["sender_concentration_hhi"] = self.metrics.compute_counterparty_concentration(
            historical_graph, sender_id, direction="out"
        )

        # Device & IP sharing degree
        if device_accounts and device_id and device_id in device_accounts:
            features["sender_device_shared_count"] = float(len(device_accounts[device_id]))
        else:
            features["sender_device_shared_count"] = 1.0

        if ip_accounts and ip_address and ip_address in ip_accounts:
            features["sender_ip_shared_count"] = float(len(ip_accounts[ip_address]))
        else:
            features["sender_ip_shared_count"] = 1.0

        features["sender_ego_density"] = self.metrics.compute_ego_density(
            historical_graph, sender_id
        )

        # 3. Receiver Temporal Graph Metrics
        r_count_24h = 0
        r_amt_24h = 0.0
        r_senders_7d = set()
        r_receivers_7d = set()

        if receiver_id in historical_graph:
            for source, _, data in historical_graph.in_edges(receiver_id, data=True):
                edge_t = data.get("timestamp")
                if edge_t and edge_t >= t_7d_ago:
                    r_senders_7d.add(source)
                    if edge_t >= t_24h_ago:
                        r_count_24h += 1
                        r_amt_24h += float(data.get("amount", 0.0))

            for _, target, data in historical_graph.out_edges(receiver_id, data=True):
                edge_t = data.get("timestamp")
                if edge_t and edge_t >= t_7d_ago:
                    r_receivers_7d.add(target)

        features["receiver_tx_count_24h"] = float(r_count_24h)
        features["receiver_amount_sum_24h"] = round(r_amt_24h, 2)
        features["receiver_in_degree_7d"] = float(len(r_senders_7d))
        features["receiver_out_degree_7d"] = float(len(r_receivers_7d))
        features["receiver_concentration_hhi"] = self.metrics.compute_counterparty_concentration(
            historical_graph, receiver_id, direction="in"
        )

        # 4. Pairwise and Structural Edge Features
        is_new = 1.0
        if sender_id in historical_graph and receiver_id in historical_graph:
            if historical_graph.has_edge(sender_id, receiver_id):
                is_new = 0.0
        features["is_new_counterparty"] = is_new

        cycle_info = self.metrics.detect_short_cycles(historical_graph, sender_id, receiver_id)
        features["has_reciprocal_edge"] = 1.0 if cycle_info["has_2_cycle"] else 0.0
        features["has_3_cycle"] = 1.0 if cycle_info["has_3_cycle"] else 0.0

        avg_sender_amt = (s_amt_7d / s_count_7d) if s_count_7d > 0 else amt
        features["amount_to_avg_ratio_sender"] = round(amt / max(avg_sender_amt, 1.0), 4)

        return features

    def extract_batch_incremental(self, transactions_df: pd.DataFrame) -> pd.DataFrame:
        """Extract features across a chronological transaction dataset incrementally.

        This guarantees zero temporal leakage: each transaction i is scored against
        a graph containing strictly transactions 0 to i-1.
        """
        # Ensure chronological ordering
        df = transactions_df.sort_values(by="timestamp", kind="stable").reset_index(drop=True)

        graph = nx.MultiDiGraph()
        device_accounts: Dict[str, set] = {}
        ip_accounts: Dict[str, set] = {}

        rows = []
        # Transfers with identical timestamps share the same prior history.
        records = df.to_dict("records")
        for _, group in groupby(records, key=lambda tx: tx["timestamp"]):
            batch = list(group)
            for tx in batch:
                rows.append(self.extract_single(tx, graph, device_accounts, ip_accounts))
            for row in batch:
                # 2. Add current transaction to the running historical graph
                s_id = str(row["sender_id"])
                r_id = str(row["receiver_id"])
                t_val = pd.to_datetime(row["timestamp"]).to_pydatetime()
                amt_val = float(row["amount"])
                dev_val = str(row["device_id"]) if pd.notna(row.get("device_id")) else None
                ip_val = str(row["ip_address"]) if pd.notna(row.get("ip_address")) else None

                graph.add_edge(
                    s_id,
                    r_id,
                    key=str(row["transaction_id"]),
                    timestamp=t_val,
                    amount=amt_val,
                    channel=str(row.get("channel", "mobile")),
                    device_id=dev_val,
                    ip_address=ip_val
                )

                if dev_val:
                    if dev_val not in device_accounts:
                        device_accounts[dev_val] = set()
                    device_accounts[dev_val].add(s_id)

                if ip_val:
                    if ip_val not in ip_accounts:
                        ip_accounts[ip_val] = set()
                    ip_accounts[ip_val].add(s_id)

        features_df = pd.DataFrame(rows)[FEATURE_NAMES]
        return features_df
