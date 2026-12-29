"""Tests for model baselines, GNN architecture, and validation-only threshold tuning."""

import numpy as np
import pandas as pd
import pytest

from fraudgraph.features.definitions import FEATURE_NAMES
from fraudgraph.models.rule_based import RuleBasedBaseline
from fraudgraph.models.tabular import TabularBaselineModel
from fraudgraph.models.gnn import GraphSAGEModel
from fraudgraph.models.evaluate import ModelEvaluator


@pytest.fixture
def mock_dataset():
    """Create reproducible mock feature DataFrame with positive and negative classes."""
    np.random.seed(42)
    n = 100
    data = {f: np.random.uniform(0.0, 2.0, n) for f in FEATURE_NAMES}
    data["sender_id"] = [f"ACC_{i % 10}" for i in range(n)]
    data["receiver_id"] = [f"ACC_{(i + 1) % 10}" for i in range(n)]
    data["amount"] = np.random.uniform(10.0, 1000.0, n)
    df = pd.DataFrame(data)

    # 10% positive fraud labels
    y = np.zeros(n, dtype=int)
    y[:10] = 1
    return df, y


def test_rule_based_baseline(mock_dataset):
    df, y = mock_dataset
    model = RuleBasedBaseline()
    model.fit(X_train=df, y_train=y, X_val=df, y_val=y)

    probs = model.predict_proba(df)
    assert len(probs) == len(df)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # Explain row
    expl = model.explain_row(df.iloc[0])
    assert "risk_score" in expl
    assert "triggered_rules" in expl


def test_tabular_baseline(mock_dataset):
    df, y = mock_dataset
    model = TabularBaselineModel(model_type="hist_gradient_boosting")
    model.fit(X_train=df, y_train=y, X_val=df, y_val=y)

    probs = model.predict_proba(df)
    assert len(probs) == len(df)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # Explain row
    expl = model.explain_row(df.iloc[0])
    assert "top_drivers" in expl


def test_graphsage_gnn(mock_dataset):
    df, y = mock_dataset
    gnn = GraphSAGEModel(hidden_dim=16, epochs=5)
    gnn.fit(X_train=df, y_train=y, X_val=df, y_val=y)

    probs = gnn.predict_proba(df)
    assert len(probs) == len(df)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    expl = gnn.explain_transaction_graph(df.iloc[0])
    assert "graph_evidence" in expl


def test_model_evaluator_and_validation_threshold_selection():
    """Verify threshold is selected on validation and metrics compute correctly."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.15, 0.05, 0.85, 0.90, 0.25, 0.30, 0.70, 0.1])

    # Select threshold on validation set
    threshold = ModelEvaluator.select_threshold_on_validation(
        y_val_true=y_true,
        y_val_prob=y_prob,
        strategy="f1"
    )
    assert 0.3 <= threshold <= 0.8

    # Evaluate with that threshold
    metrics = ModelEvaluator.evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        review_capacity_percent=0.30
    )
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision_at_capacity"] == 1.0


def test_graphsage_scores_are_independent_of_batch(mock_dataset):
    df, y = mock_dataset
    model = GraphSAGEModel(hidden_dim=8, epochs=2).fit(df, y)
    sample = df.iloc[[1, 11, 21, 31]].copy()
    sample.loc[31, "receiver_id"] = sample.loc[31, "sender_id"]
    single = [model.predict_proba(sample.iloc[i:i+1])[0] for i in range(len(sample))]
    np.testing.assert_allclose(model.predict_proba(sample), single, atol=1e-6)
