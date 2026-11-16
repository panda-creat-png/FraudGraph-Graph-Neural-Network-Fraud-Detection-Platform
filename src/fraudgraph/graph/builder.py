"""Graph construction and neighborhood subgraph extraction."""

from datetime import datetime, timedelta
from typing import Dict, List, Set, Any, Optional
import networkx as nx
import pandas as pd
from fraudgraph.graph.temporal import TemporalGraphWindow
from fraudgraph.graph.metrics import GraphMetricsCalculator


class GraphBuilder:
    """Constructs dynamic NetworkX graphs from transaction history and extracts ego neighborhoods."""

    def __init__(self, default_lookback_days: int = 7):
        self.default_lookback = timedelta(days=default_lookback_days)
        self.metrics_calc = GraphMetricsCalculator()

    def build_temporal_snapshot(
        self,
        transactions_df: pd.DataFrame,
        reference_time: datetime,
        lookback: Optional[timedelta] = None
    ) -> TemporalGraphWindow:
        """Construct a temporal graph containing only events strictly before reference_time.

        This guarantees that no future information leaks into training or inference.
        """
        window = TemporalGraphWindow(
            reference_time=reference_time,
            lookback_window=lookback or self.default_lookback
        )

        # Filter transactions within window before populating
        start_time = reference_time - (lookback or self.default_lookback)
        mask = (transactions_df["timestamp"] >= start_time) & (transactions_df["timestamp"] < reference_time)
        valid_txs = transactions_df[mask]

        for _, row in valid_txs.iterrows():
            window.add_edge_if_valid(
                sender_id=str(row["sender_id"]),
                receiver_id=str(row["receiver_id"]),
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                amount=float(row["amount"]),
                channel=str(row.get("channel", "mobile")),
                device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
                ip_address=str(row["ip_address"]) if pd.notna(row.get("ip_address")) else None,
                tx_id=str(row["transaction_id"])
            )

        return window

    def extract_neighborhood_subgraph(
        self,
        graph: nx.MultiDiGraph,
        center_node: str,
        hops: int = 2,
        max_nodes: int = 40,
        focus_target: Optional[str] = None
    ) -> Dict[str, Any]:
        """Extract k-hop ego network around center_node (and focus_target if provided) for UI visualization."""
        if center_node not in graph and (focus_target is None or focus_target not in graph):
            # Return minimal empty payload
            nodes = [{"id": center_node, "label": center_node, "role": "sender", "risk": "unknown"}]
            if focus_target:
                nodes.append({"id": focus_target, "label": focus_target, "role": "receiver", "risk": "unknown"})
            edges = [{"source": center_node, "target": focus_target, "amount": 0.0}] if focus_target else []
            return {"nodes": nodes, "edges": edges, "center": center_node}

        seed_nodes = {center_node}
        if focus_target and focus_target in graph:
            seed_nodes.add(focus_target)

        current_level = set(seed_nodes)
        visited = set(seed_nodes)

        for _ in range(hops):
            next_level = set()
            for node in current_level:
                if node in graph:
                    preds = set(graph.predecessors(node))
                    succs = set(graph.successors(node))
                    next_level.update(preds)
                    next_level.update(succs)
            new_nodes = next_level - visited
            # Cap if exceeding max_nodes
            if len(visited) + len(new_nodes) > max_nodes:
                remaining_slots = max(0, max_nodes - len(visited))
                new_nodes = set(list(new_nodes)[:remaining_slots])
            visited.update(new_nodes)
            current_level = new_nodes
            if len(visited) >= max_nodes:
                break

        # Build subgraph
        subgraph = graph.subgraph(visited)

        nodes_payload = []
        for n in subgraph.nodes():
            role = "other"
            if n == center_node:
                role = "sender"
            elif n == focus_target:
                role = "receiver"

            in_deg = subgraph.in_degree(n)
            out_deg = subgraph.out_degree(n)

            nodes_payload.append({
                "id": str(n),
                "label": str(n),
                "role": role,
                "in_degree": in_deg,
                "out_degree": out_deg
            })

        edges_payload = []
        for u, v, k, data in subgraph.edges(keys=True, data=True):
            edges_payload.append({
                "source": str(u),
                "target": str(v),
                "key": str(k),
                "amount": float(data.get("amount", 0.0)),
                "timestamp": str(data.get("timestamp", "")),
                "channel": str(data.get("channel", "mobile"))
            })

        return {
            "nodes": nodes_payload,
            "edges": edges_payload,
            "center": center_node,
            "target": focus_target,
            "node_count": len(nodes_payload),
            "edge_count": len(edges_payload)
        }
