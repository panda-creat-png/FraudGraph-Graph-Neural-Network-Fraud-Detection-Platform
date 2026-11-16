"""Tests for graph construction, cycle detection, HHI, and neighborhood extraction."""

from datetime import datetime, timedelta
import networkx as nx
import pytest

from fraudgraph.graph.temporal import TemporalGraphWindow
from fraudgraph.graph.metrics import GraphMetricsCalculator
from fraudgraph.graph.builder import GraphBuilder


def test_temporal_graph_window_rejection():
    """Verify edges outside [start_time, reference_time) are strictly rejected."""
    ref_time = datetime(2026, 6, 1, 12, 0, 0)
    lookback = timedelta(hours=24)
    window = TemporalGraphWindow(reference_time=ref_time, lookback_window=lookback)

    # Valid prior edge
    valid = window.add_edge_if_valid(
        sender_id="A", receiver_id="B",
        timestamp=datetime(2026, 6, 1, 10, 0, 0),
        amount=100.0, channel="mobile"
    )
    assert valid is True
    assert window.graph.has_edge("A", "B")

    # Future edge (at or after reference_time) must be rejected
    future = window.add_edge_if_valid(
        sender_id="A", receiver_id="B",
        timestamp=datetime(2026, 6, 1, 12, 0, 1),
        amount=50.0, channel="mobile"
    )
    assert future is False

    # Old edge (before lookback window) must be rejected
    ancient = window.add_edge_if_valid(
        sender_id="A", receiver_id="B",
        timestamp=datetime(2026, 5, 20, 0, 0, 0),
        amount=50.0, channel="mobile"
    )
    assert ancient is False


def test_short_cycle_detection():
    """Verify accurate detection of 2-cycles and 3-cycles."""
    calc = GraphMetricsCalculator()
    G = nx.MultiDiGraph()

    # Create 2-cycle: A -> B and B -> A
    G.add_edge("B", "A", amount=50.0)
    res_2c = calc.detect_short_cycles(G, sender_id="A", receiver_id="B")
    assert res_2c["has_2_cycle"] is True
    assert res_2c["has_3_cycle"] is False

    # Create 3-cycle: A -> B, B -> C, C -> A
    G2 = nx.MultiDiGraph()
    G2.add_edge("B", "C", amount=100.0)
    G2.add_edge("C", "A", amount=95.0)

    # When testing edge A -> B
    res_3c = calc.detect_short_cycles(G2, sender_id="A", receiver_id="B")
    assert res_3c["has_3_cycle"] is True


def test_counterparty_concentration_hhi():
    """Verify Herfindahl-Hirschman index computation."""
    calc = GraphMetricsCalculator()
    G = nx.MultiDiGraph()

    # Case 1: 100% of funds to a single counterparty (HHI = 1.0)
    G.add_edge("Sender1", "ReceiverA", amount=1000.0)
    hhi_single = calc.compute_counterparty_concentration(G, "Sender1", direction="out")
    assert hhi_single == 1.0

    # Case 2: Funds split 50/50 across 2 counterparties (HHI = 0.5^2 + 0.5^2 = 0.5)
    G.add_edge("Sender2", "ReceiverA", amount=500.0)
    G.add_edge("Sender2", "ReceiverB", amount=500.0)
    hhi_split = calc.compute_counterparty_concentration(G, "Sender2", direction="out")
    assert pytest.approx(hhi_split, 0.01) == 0.50


def test_subgraph_neighborhood_extraction():
    """Verify extraction of 2-hop ego-net with sender and receiver focus."""
    builder = GraphBuilder()
    G = nx.MultiDiGraph()

    # Network: A -> B -> C -> D
    G.add_edge("A", "B", amount=100.0, timestamp=datetime.utcnow(), channel="mobile")
    G.add_edge("B", "C", amount=90.0, timestamp=datetime.utcnow(), channel="web")
    G.add_edge("C", "D", amount=80.0, timestamp=datetime.utcnow(), channel="wire")

    sub = builder.extract_neighborhood_subgraph(G, center_node="A", hops=2, focus_target="B")
    assert sub["center"] == "A"
    node_ids = {n["id"] for n in sub["nodes"]}
    assert "A" in node_ids
    assert "B" in node_ids
    assert "C" in node_ids
