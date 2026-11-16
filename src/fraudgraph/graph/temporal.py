"""Temporal graph windowing engine to strictly prevent future information leakage."""

from datetime import datetime, timedelta
from typing import Optional, Set, Tuple, List, Dict
import networkx as nx
import pandas as pd


class TemporalGraphWindow:
    """Represents a time-bounded slice of the transaction graph strictly up to reference time T."""

    def __init__(self, reference_time: datetime, lookback_window: timedelta):
        self.reference_time = reference_time
        self.lookback_window = lookback_window
        self.start_time = reference_time - lookback_window
        # MultiDiGraph to preserve multiple transactions between identical node pairs
        self.graph = nx.MultiDiGraph()
        # Device bipartite map: device_id -> set of account_ids
        self.device_accounts: Dict[str, Set[str]] = {}
        # IP bipartite map: ip_address -> set of account_ids
        self.ip_accounts: Dict[str, Set[str]] = {}

    def add_edge_if_valid(
        self,
        sender_id: str,
        receiver_id: str,
        timestamp: datetime,
        amount: float,
        channel: str,
        device_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        tx_id: Optional[str] = None
    ) -> bool:
        """Add edge only if strictly strictly within [start_time, reference_time).

        Edges with timestamp >= reference_time are REJECTED to prevent temporal lookahead leakage.
        """
        # Strict temporal constraint: only strictly prior events
        if timestamp >= self.reference_time or timestamp < self.start_time:
            return False

        self.graph.add_edge(
            sender_id,
            receiver_id,
            key=tx_id or f"{sender_id}_{receiver_id}_{timestamp.timestamp()}",
            timestamp=timestamp,
            amount=amount,
            channel=channel,
            device_id=device_id,
            ip_address=ip_address
        )

        if device_id:
            if device_id not in self.device_accounts:
                self.device_accounts[device_id] = set()
            self.device_accounts[device_id].add(sender_id)

        if ip_address:
            if ip_address not in self.ip_accounts:
                self.ip_accounts[ip_address] = set()
            self.ip_accounts[ip_address].add(sender_id)

        return True

    def get_device_sharing_count(self, device_id: Optional[str]) -> int:
        """Return count of distinct accounts that used this device prior to reference_time."""
        if not device_id or device_id not in self.device_accounts:
            return 1
        return len(self.device_accounts[device_id])

    def get_ip_sharing_count(self, ip_address: Optional[str]) -> int:
        """Return count of distinct accounts that used this IP prior to reference_time."""
        if not ip_address or ip_address not in self.ip_accounts:
            return 1
        return len(self.ip_accounts[ip_address])
