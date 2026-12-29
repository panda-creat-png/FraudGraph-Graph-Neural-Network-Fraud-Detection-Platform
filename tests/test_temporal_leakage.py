"""Tests strictly proving prevention of temporal lookahead leakage."""

from datetime import datetime, timedelta
import pandas as pd
import pytest

from fraudgraph.features.extractor import FeatureExtractor


def test_zero_temporal_leakage_invariance():
    """Verify that future events NEVER alter historical feature extractions.

    Condition:
    Given transaction T0 at time t0 and transaction T1 at time t1 (where t1 > t0),
    modifying or deleting T1 MUST have zero effect on the features extracted for T0.
    """
    extractor = FeatureExtractor()

    base_time = datetime(2026, 7, 10, 10, 0, 0)

    # Initial sequence of transactions
    tx_history = pd.DataFrame([
        {
            "transaction_id": "TX_0",
            "sender_id": "ACC_A",
            "receiver_id": "ACC_B",
            "timestamp": base_time,
            "amount": 100.0,
            "channel": "mobile",
            "device_id": "DEV_1",
            "ip_address": "192.168.1.1",
            "synthetic_is_fraud": 0
        },
        {
            "transaction_id": "TX_TARGET",
            "sender_id": "ACC_A",
            "receiver_id": "ACC_C",
            "timestamp": base_time + timedelta(hours=2),
            "amount": 250.0,
            "channel": "mobile",
            "device_id": "DEV_1",
            "ip_address": "192.168.1.1",
            "synthetic_is_fraud": 0
        },
        {
            "transaction_id": "TX_FUTURE_NORMAL",
            "sender_id": "ACC_A",
            "receiver_id": "ACC_D",
            "timestamp": base_time + timedelta(hours=4),
            "amount": 50.0,
            "channel": "mobile",
            "device_id": "DEV_1",
            "ip_address": "192.168.1.1",
            "synthetic_is_fraud": 0
        }
    ])

    # Extract baseline features
    feats_baseline = extractor.extract_batch_incremental(tx_history)
    target_feats_baseline = feats_baseline.iloc[1].to_dict()

    # Now simulate an extreme future event at t0 + 4 hours:
    # A massive $500,000 fraud burst and circular trade occurring AFTER TX_TARGET
    tx_history_with_future_fraud = tx_history.copy()
    tx_history_with_future_fraud.loc[2, "amount"] = 500000.0
    tx_history_with_future_fraud.loc[2, "receiver_id"] = "ACC_A"  # circular reverse flow
    tx_history_with_future_fraud.loc[2, "device_id"] = "DEV_FRAUD_MASSIVE"

    feats_with_future = extractor.extract_batch_incremental(tx_history_with_future_fraud)
    target_feats_post_future_change = feats_with_future.iloc[1].to_dict()

    # Target features (at t = 2 hours) MUST be strictly identical
    for feature_name in target_feats_baseline:
        v1 = target_feats_baseline[feature_name]
        v2 = target_feats_post_future_change[feature_name]
        assert v1 == pytest.approx(v2, abs=1e-5), (
            f"TEMPORAL LEAKAGE DETECTED on {feature_name}: {v1} != {v2}"
        )


def test_simultaneous_transfers_share_history():
    tx = dict(sender_id="A", receiver_id="B", amount=20, timestamp=datetime(2026, 1, 1))
    df = pd.DataFrame([dict(tx, transaction_id=str(i)) for i in range(2)])
    features = FeatureExtractor().extract_batch_incremental(df)
    assert features.sender_tx_count_1h.tolist() == [0, 0]
