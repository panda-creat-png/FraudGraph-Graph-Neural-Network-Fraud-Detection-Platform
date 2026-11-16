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
