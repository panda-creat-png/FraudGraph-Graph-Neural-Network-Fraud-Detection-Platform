"""Headless Streamlit AppTest suite for the redesigned multipage FraudGraph UI."""

from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest


DASHBOARD_APP = str(Path(__file__).resolve().parent.parent / "src" / "fraudgraph" / "dashboard" / "app.py")


def _mock_api_request(endpoint: str, method: str = "GET", params=None, json_body=None, timeout: float = 8.0):
    if endpoint == "/api/v1/health":
        return {"status": "healthy", "active_model": "gnn", "database_connected": True}
    if endpoint == "/api/v1/analytics/overview":
        return {
            "total_accounts": 250,
            "total_transactions": 3459,
            "total_alerts": 2,
            "open_alerts": 2,
            "critical_alerts": 1,
            "confirmed_fraud_alerts": 0,
            "flagged_volume": 2400.0,
            "avg_risk_score": 0.78,
            "graph_nodes": 250,
            "graph_edges": 3459,
            "trends": [
                {"bucket": "2026-01-01 00:00", "tx_count": 120, "tx_volume": 12000.0, "alert_count": 1},
                {"bucket": "2026-01-01 06:00", "tx_count": 180, "tx_volume": 18500.0, "alert_count": 1},
            ],
            "risk_distribution": [
                {"range_label": "0.0-0.2", "count": 0},
                {"range_label": "0.2-0.4", "count": 0},
                {"range_label": "0.4-0.6", "count": 0},
                {"range_label": "0.6-0.8", "count": 1},
                {"range_label": "0.8-1.0", "count": 1},
            ],
            "status_breakdown": {"NEW": 2, "INVESTIGATING": 0, "CONFIRMED_FRAUD": 0, "FALSE_POSITIVE": 0, "RESOLVED": 0},
            "risk_level_breakdown": {"CRITICAL": 1, "HIGH": 1, "MEDIUM": 0, "LOW": 0},
            "top_risk_accounts": [
                {"account_id": "ACC_00001", "alert_count": 2, "max_risk_score": 0.91, "total_flagged_amount": 2400.0}
            ],
        }
    if endpoint == "/api/v1/alerts":
        return {
            "total_count": 1,
            "page": 1,
            "limit": 200,
            "alerts": [
                {
                    "alert_id": "ALT_TEST_01",
                    "transaction_id": "TX_TEST_01",
                    "timestamp": "2026-01-01T12:00:00",
                    "sender_id": "ACC_00001",
                    "receiver_id": "ACC_00002",
                    "amount": 1500.0,
                    "risk_score": 0.91,
                    "risk_level": "CRITICAL",
                    "model_name": "GraphSAGE_GNN",
                    "explanation_summary": "Rapid velocity burst",
                    "status": "NEW",
                    "notes": None,
                }
            ],
        }
    if endpoint.startswith("/api/v1/alerts/") and endpoint.endswith("/neighborhood"):
        return {
            "alert_id": "ALT_TEST_01",
            "transaction_id": "TX_TEST_01",
            "risk_score": 0.91,
            "risk_level": "CRITICAL",
            "explanation": {
                "evidence_summary": ["Rapid velocity burst detected"],
                "top_contributing_features": [{"feature": "sender_tx_count_1h", "value": 6.0, "contribution": 0.45}],
                "neighborhood_evidence": {
                    "sender_out_degree_7d": 5,
                    "sender_in_degree_7d": 1,
                    "receiver_in_degree_7d": 2,
                    "shared_device_id": "DEV_NEXUS",
                    "cycle_detected": True,
                },
            },
            "subgraph": {
                "center": "ACC_00001",
                "target": "ACC_00002",
                "nodes": [
                    {"id": "ACC_00001", "label": "ACC_00001", "role": "sender", "in_degree": 1, "out_degree": 5},
                    {"id": "ACC_00002", "label": "ACC_00002", "role": "receiver", "in_degree": 2, "out_degree": 0},
                ],
                "edges": [
                    {"source": "ACC_00001", "target": "ACC_00002", "amount": 1500.0, "channel": "mobile", "timestamp": "2026-01-01 12:00:00"}
                ],
            },
        }
    if endpoint == "/api/v1/accounts":
        return {
            "total_count": 1,
            "accounts": [
                {"account_id": "ACC_00001", "account_type": "consumer", "in_degree": 1, "out_degree": 5, "alert_count": 1, "max_risk_score": 0.91}
            ],
        }
    if endpoint.startswith("/api/v1/accounts/") and endpoint.endswith("/neighborhood"):
        return {
            "account_id": "ACC_00001",
            "account_type": "consumer",
            "in_degree": 1,
            "out_degree": 5,
            "alert_count": 1,
            "shared_devices_count": 2,
            "subgraph": {
                "center": "ACC_00001",
                "nodes": [{"id": "ACC_00001", "label": "ACC_00001", "role": "sender", "in_degree": 1, "out_degree": 5}],
                "edges": [],
            },
        }
    if endpoint == "/api/v1/stream/status":
        return {
            "is_running": False,
            "current_index": 0,
            "total_events": 100,
            "playback_speed": 2.0,
            "total_alerts_emitted": 0,
            "last_event_time": None,
        }
    if endpoint == "/api/v1/models":
        return {
            "active_model": "gnn",
            "models": [
                {
                    "name": "GraphSAGE_GNN",
                    "type": "gnn",
                    "threshold": 0.88,
                    "is_active": True,
                    "metrics": {
                        "threshold": 0.88,
                        "precision": 0.65,
                        "recall": 0.92,
                        "f1": 0.76,
                        "pr_auc": 0.90,
                        "roc_auc": 0.99,
                        "fpr": 0.01,
                        "precision_at_capacity": 0.46,
                        "recall_at_capacity": 1.0,
                        "tp": 11,
                        "fp": 6,
                        "tn": 502,
                        "fn": 1,
                    },
                }
            ],
        }
    return None


def test_dashboard_overview_and_pages_render_without_exceptions():
    """Verify the multipage Streamlit app boots and renders all pages cleanly."""
    with patch("fraudgraph.dashboard.utils.api_client.api_request", side_effect=_mock_api_request):
        at = AppTest.from_file(DASHBOARD_APP, default_timeout=15).run()
        assert not at.exception
        assert len(at.metric) >= 4
        assert len(at.warning) >= 1  # Decision support notice

        for url_path in ["triage", "graph-explorer", "streaming", "models"]:
            at.switch_page(f"app_pages/{url_path.replace('-', '_')}.py").run()
            assert not at.exception, f"Exception on page {url_path}: {at.exception}"


def test_simulator_defaults_to_preview_and_supports_replay():
    with patch("fraudgraph.dashboard.utils.api_client.api_request", side_effect=_mock_api_request) as api:
        at = AppTest.from_file(DASHBOARD_APP, default_timeout=15).run()
        at.switch_page("app_pages/streaming.py").run()
        submit = next(b for b in at.button if b.label == "Score transaction")
        submit.click().run()
        assert not at.exception
        assert api.call_args.args[0] == "/api/v1/score/preview"
        at.segmented_control[0].set_value("Replay stream").run()
        assert not at.exception
        assert any(b.label == "Start replay" for b in at.button)
