"""Tests for FastAPI endpoints, request validation, and alert retrieval."""

from datetime import datetime
import pytest
from fastapi.testclient import TestClient

from fraudgraph.api.main import app

client = TestClient(app)


def test_health_check_endpoint():
    """Verify health endpoint returns status, app name, and model info."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["app"] == "FraudGraph"
    assert "active_model" in data


def test_models_endpoint():
    """Verify models listing endpoint returns model metadata and thresholds."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "active_model" in data
    assert "models" in data
    assert len(data["models"]) >= 1


def test_score_single_transaction_endpoint():
    """Verify single transaction scoring endpoint and response contract."""
    payload = {
        "transaction_id": "TX_API_TEST_001",
        "sender_id": "ACC_TEST_SENDER",
        "receiver_id": "ACC_TEST_RECEIVER",
        "timestamp": datetime.utcnow().isoformat(),
        "amount": 750.0,
        "currency": "USD",
        "channel": "mobile"
    }

    response = client.post("/api/v1/score", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["transaction_id"] == "TX_API_TEST_001"
    assert "risk_score" in data
    assert 0.0 <= data["risk_score"] <= 1.0
    assert "risk_level" in data
    assert "evidence_summary" in data
    assert "neighborhood_evidence" in data
    assert "disclaimer" in data


def test_score_batch_endpoint():
    """Verify batch scoring endpoint."""
    payload = {
        "transactions": [
            {
                "transaction_id": "TX_BATCH_1",
                "sender_id": "ACC_A",
                "receiver_id": "ACC_B",
                "timestamp": datetime.utcnow().isoformat(),
                "amount": 100.0,
                "currency": "USD",
                "channel": "mobile"
            },
            {
                "transaction_id": "TX_BATCH_2",
                "sender_id": "ACC_B",
                "receiver_id": "ACC_C",
                "timestamp": datetime.utcnow().isoformat(),
                "amount": 95.0,
                "currency": "USD",
                "channel": "mobile"
            }
        ]
    }

    response = client.post("/api/v1/score/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 2
    assert len(data["scores"]) == 2


def test_alerts_listing_endpoint():
    """Verify alerts query and pagination."""
    response = client.get("/api/v1/alerts?limit=10&offset=0")
    assert response.status_code == 200
    data = response.json()
    assert "total_count" in data
    assert "alerts" in data


def test_stream_status_endpoint():
    """Verify streaming status query."""
    response = client.get("/api/v1/stream/status")
    assert response.status_code == 200
    data = response.json()
    assert "is_running" in data
    assert "current_index" in data


def test_analytics_overview_endpoint():
    """Verify analytics overview returns trends, risk distribution, and graph stats."""
    response = client.get("/api/v1/analytics/overview")
    assert response.status_code == 200
    data = response.json()
    assert data["total_alerts"] == client.get("/api/v1/alerts").json()["total_count"]
    assert "total_transactions" in data
    assert "trends" in data
    assert "risk_distribution" in data
    assert len(data["risk_distribution"]) == 5


def test_accounts_and_neighborhood_endpoints():
    """Verify account listing and live graph neighborhood endpoints."""
    resp = client.get("/api/v1/accounts?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert "accounts" in data
    if data["accounts"]:
        acc_id = data["accounts"][0]["account_id"]
        nb = client.get(f"/api/v1/accounts/{acc_id}/neighborhood?hops=2")
        assert nb.status_code == 200
        nb_data = nb.json()
        assert nb_data["account_id"] == acc_id
        assert "subgraph" in nb_data


def test_alert_status_update_endpoint():
    """Verify alert status validation and triage update endpoint."""
    bad = client.patch("/api/v1/alerts/ALT_NONEXISTENT", json={"status": "INVALID_STATUS"})
    assert bad.status_code == 400

    alerts_resp = client.get("/api/v1/alerts?limit=1")
    assert alerts_resp.status_code == 200
    alerts = alerts_resp.json().get("alerts", [])
    if alerts:
        aid = alerts[0]["alert_id"]
        orig_status = alerts[0]["status"]
        upd = client.patch(f"/api/v1/alerts/{aid}", json={"status": "INVESTIGATING", "notes": "Test note"})
        assert upd.status_code == 200
        assert upd.json()["status"] == "INVESTIGATING"
        # Restore original status
        client.patch(f"/api/v1/alerts/{aid}", json={"status": orig_status})


def test_preview_is_read_only():
    from fraudgraph.api.service import fraud_service

    before = fraud_service.live_graph.number_of_edges()
    count = client.get("/api/v1/alerts").json()["total_count"]
    result = client.post("/api/v1/score/preview", json={
        "transaction_id": "TX_PREVIEW", "sender_id": "ACC_00001",
        "receiver_id": "ACC_00015", "timestamp": datetime.now().isoformat(),
        "amount": 99000, "model_override": "rule_based",
    })
    assert result.status_code == 200
    assert result.json()["alert_id"] is None
    assert fraud_service.live_graph.number_of_edges() == before
    assert client.get("/api/v1/alerts").json()["total_count"] == count


def test_alert_search_filters_before_pagination():
    response = client.get("/api/v1/alerts", params={
        "search": "missing_id_9240", "tiers": ["CRITICAL", "HIGH"], "limit": 1,
    })
    assert response.status_code == 200
    assert response.json()["total_count"] == 0


def test_default_preview_uses_active_model_and_historical_state():
    from fraudgraph.api.service import fraud_service
    from fraudgraph.config import settings

    assert fraud_service.active_model_name == settings.ACTIVE_MODEL
    response = client.post("/api/v1/score/preview", json={
        "transaction_id": "TX_BACKDATED", "sender_id": "ACC_00001",
        "receiver_id": "ACC_00002", "timestamp": "1999-01-01T00:00:00Z",
        "amount": 50,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == fraud_service.models[settings.ACTIVE_MODEL].model_name
    assert data["neighborhood_evidence"]["sender_out_degree_7d"] == 0
