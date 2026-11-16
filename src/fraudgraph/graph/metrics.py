"""Graph topological and behavioral metrics computation."""

from datetime import datetime, timedelta
from typing import Dict, List, Set, Tuple, Optional
import networkx as nx
import numpy as np


class GraphMetricsCalculator:
    """Computes advanced topological metrics on temporal graphs."""

    @staticmethod
    def compute_counterparty_concentration(
        graph: nx.MultiDiGraph,
        node_id: str,
        direction: str = "out"
    ) -> float:
        """Compute Herfindahl-Hirschman Index (HHI) for transaction amounts across counterparties.

        Returns a value in [0.0, 1.0]. High values (near 1.0) indicate that funds are heavily
        concentrated with a single counterparty (smurfing or funneling).
        """
        if node_id not in graph:
            return 0.0

        if direction == "out":
            edges = graph.out_edges(node_id, data=True)
            counterparty_amounts: Dict[str, float] = {}
            for _, target, data in edges:
                amt = data.get("amount", 0.0)
                counterparty_amounts[target] = counterparty_amounts.get(target, 0.0) + amt
        else:
            edges = graph.in_edges(node_id, data=True)
            counterparty_amounts = {}
            for source, _, data in edges:
                amt = data.get("amount", 0.0)
                counterparty_amounts[source] = counterparty_amounts.get(source, 0.0) + amt

        total_amount = sum(counterparty_amounts.values())
        if total_amount <= 0:
            return 0.0

        # Calculate HHI = sum of squared market shares
        hhi = sum((amt / total_amount) ** 2 for amt in counterparty_amounts.values())
        return round(float(hhi), 4)

    @staticmethod
    def detect_short_cycles(
        graph: nx.MultiDiGraph,
        sender_id: str,
        receiver_id: str,
        max_lookback_hours: float = 48.0
    ) -> Dict[str, bool]:
        """Detect whether the edge (sender -> receiver) completes or participates in 2- or 3-cycles."""
        result = {
            "has_2_cycle": False,
            "has_3_cycle": False
        }

        if sender_id not in graph or receiver_id not in graph:
            return result

        # 2-cycle: Check if receiver -> sender already exists in graph
        if graph.has_edge(receiver_id, sender_id):
            result["has_2_cycle"] = True

        # 3-cycle: Check if there exists an intermediate node w such that receiver -> w and w -> sender
        receiver_successors = set(graph.successors(receiver_id))
        sender_predecessors = set(graph.predecessors(sender_id))
        common_bridges = receiver_successors.intersection(sender_predecessors)

        # Exclude sender and receiver themselves
        common_bridges.discard(sender_id)
        common_bridges.discard(receiver_id)

        if len(common_bridges) > 0:
            result["has_3_cycle"] = True

        return result

    @staticmethod
    def compute_ego_density(graph: nx.MultiDiGraph, node_id: str) -> float:
        """Compute the density of the 1-hop ego-network around node_id."""
        if node_id not in graph:
            return 0.0

        neighbors = set(graph.predecessors(node_id)).union(set(graph.successors(node_id)))
        neighbors.add(node_id)
        k = len(neighbors)
        if k < 2:
            return 0.0

        subgraph = graph.subgraph(neighbors)
        num_edges = subgraph.number_of_edges()
        max_possible_directed = k * (k - 1)
        if max_possible_directed == 0:
            return 0.0

        return round(float(min(1.0, num_edges / max_possible_directed)), 4)
