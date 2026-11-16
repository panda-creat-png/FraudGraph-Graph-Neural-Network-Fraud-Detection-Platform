"""Tests for explanation payload structure, legal disclaimers, and causal boundary separation."""

import pandas as pd
import pytest

from fraudgraph.explainability.explainer import FraudExplainer
from fraudgraph.models.rule_based import RuleBasedBaseline


def test_fraud_explainer_schema_and_disclaimer():
    """Verify explainer returns decision support disclaimer and inspectable evidence."""
    explainer = FraudExplainer()
    model = RuleBasedBaseline()

    # Feature row with multiple triggers
    sample_row = pd.Series({
        "transaction_id": "TX_EXP_TEST",
        "sender_id": "ACC_SUSPECT",
        "receiver_id": "ACC_MULE",
        "amount": 2500.0,
        "sender_tx_count_1h": 6,
        "sender_amount_sum_1h": 4500.0,
        "sender_device_shared_count": 4,
        "has_3_cycle": 1,
        "amount_to_avg_ratio_sender": 4.5,
        "sender_concentration_hhi": 0.90,
        "sender_tx_count_24h": 6,
        "sender_out_degree_7d": 4,
        "sender_in_degree_7d": 1,
        "receiver_in_degree_7d": 5
    })

    explanation = explainer.explain(
        tx_row=sample_row,
        model=model,
        graph=None,
        device_accounts={"DEV_TEST": {"ACC_SUSPECT", "ACC_2", "ACC_3", "ACC_4"}}
    )

    # Required fields
    assert "risk_score" in explanation
    assert "risk_level" in explanation
    assert "evidence_summary" in explanation
    assert "disclaimer" in explanation
    assert "neighborhood_evidence" in explanation

    # Verify prominent decision-support disclaimer
    assert "DECISION SUPPORT NOTICE" in explanation["disclaimer"]
    assert "do not constitute legal proof" in explanation["disclaimer"]

    # Evidence signals must reflect inspectable facts
    ev_text = " ".join(explanation["evidence_summary"])
    assert "velocity" in ev_text.lower()
    assert "device nexus" in ev_text.lower()
    assert "circular" in ev_text.lower()
