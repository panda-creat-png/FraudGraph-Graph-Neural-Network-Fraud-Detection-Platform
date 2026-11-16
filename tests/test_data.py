"""Tests for data generation, schemas, and loader interfaces."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from fraudgraph.data.generator import SyntheticDataGenerator
from fraudgraph.data.schemas import AccountSchema, TransactionInput


def test_synthetic_data_generator_output():
    """Verify generator produces valid schemas, planted patterns, and reproducible seeds."""
    gen = SyntheticDataGenerator(
        num_accounts=50,
        num_transactions=300,
        fraud_ratio=0.08,
        seed=123
    )
    accounts, transactions = gen.generate()

    assert len(accounts) == 50
    assert len(transactions) == 300

    # Required columns
    assert "account_id" in accounts.columns
    assert "transaction_id" in transactions.columns
    assert "sender_id" in transactions.columns
    assert "receiver_id" in transactions.columns
    assert "synthetic_is_fraud" in transactions.columns
    assert "synthetic_pattern" in transactions.columns

    # Verify planted fraud patterns exist
    fraud_txs = transactions[transactions["synthetic_is_fraud"] == 1]
    assert len(fraud_txs) > 0

    patterns = set(fraud_txs["synthetic_pattern"].unique())
    assert "rapid_velocity" in patterns
    assert "shared_device_nexus" in patterns
    assert "cycle_wash" in patterns

    # Verify amounts are strictly positive
    assert (transactions["amount"] > 0).all()

    # Reproducibility check with same seed
    gen2 = SyntheticDataGenerator(num_accounts=50, num_transactions=300, fraud_ratio=0.08, seed=123)
    _, tx2 = gen2.generate()
    pd.testing.assert_frame_equal(transactions, tx2)


def test_transaction_input_pydantic_validation():
    """Test Pydantic validation on incoming transaction data."""
    valid_payload = {
        "transaction_id": "TX_TEST_001",
        "sender_id": "ACC_001",
        "receiver_id": "ACC_002",
        "timestamp": datetime.utcnow(),
        "amount": 150.75,
        "channel": "mobile"
    }
    tx_model = TransactionInput(**valid_payload)
    assert tx_model.amount == 150.75
    assert tx_model.channel == "mobile"

    # Negative amount should fail validation
    with pytest.raises(Exception):
        TransactionInput(**{**valid_payload, "amount": -10.0})
