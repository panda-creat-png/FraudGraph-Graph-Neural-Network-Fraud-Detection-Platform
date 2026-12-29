"""Inference engine, model registry, and graph state coordinator for the API service."""

import os
import uuid
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import networkx as nx
import pandas as pd
from sqlalchemy.orm import Session

from fraudgraph.config import settings
from fraudgraph.db.models import Account, Transaction, Alert, ModelRun
from fraudgraph.db.session import SessionLocal, init_db
from fraudgraph.graph.builder import GraphBuilder
from fraudgraph.features.extractor import FeatureExtractor
from fraudgraph.features.definitions import FEATURE_NAMES
from fraudgraph.models.rule_based import RuleBasedBaseline
from fraudgraph.models.tabular import TabularBaselineModel
from fraudgraph.models.gnn import GraphSAGEModel
from fraudgraph.explainability.explainer import FraudExplainer
from fraudgraph.streaming.simulator import stream_simulator

logger = logging.getLogger(__name__)


class FraudService:
    """Core runtime service coordinating models, live graph state, explainability, and alerts."""

    def __init__(self):
        self.models_dir = Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed" / "models"
        self.metrics_file = Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed" / "metrics_summary.json"
        
        self.graph_builder = GraphBuilder()
        self.feature_extractor = FeatureExtractor()
        self.explainer = FraudExplainer()
        
        self.models: Dict[str, Any] = {}
        self.active_model_name = settings.ACTIVE_MODEL
        
        # In-memory dynamic transaction graph & identifier indices
        self.live_graph = nx.MultiDiGraph()
        self.latest_timestamp = datetime.min
        self.device_accounts: Dict[str, set] = {}
        self.ip_accounts: Dict[str, set] = {}

        self._initialize_service()

    def _initialize_service(self):
        """Load trained models from disk and warm up live graph from DB."""
        init_db()
        self._load_models()
        self._warmup_graph_from_db()

        # Connect streaming simulator callback
        stream_simulator.scoring_callback = lambda tx: self.score_transaction(tx, persist_alert=True)

        # Preload streaming dataset from DB transactions if available
        db = SessionLocal()
        try:
            txs = db.query(Transaction).order_by(Transaction.timestamp.asc()).all()
            if txs:
                stream_df = pd.DataFrame([{
                    "transaction_id": t.transaction_id,
                    "sender_id": t.sender_id,
                    "receiver_id": t.receiver_id,
                    "timestamp": t.timestamp,
                    "amount": t.amount,
                    "currency": t.currency,
                    "channel": t.channel,
                    "device_id": t.device_id,
                    "ip_address": t.ip_address,
                    "merchant_category": t.merchant_category,
                    "synthetic_is_fraud": t.synthetic_is_fraud,
                    "synthetic_pattern": t.synthetic_pattern
                } for t in txs])
                stream_simulator.set_events(stream_df)
        finally:
            db.close()

    def _load_models(self):
        """Instantiate and load weights for baseline, tabular, and GNN models."""
        # 1. Rule Baseline
        rule_path = self.models_dir / "rule_based.json"
        self.models["rule_based"] = RuleBasedBaseline()
        if rule_path.exists():
            self.models["rule_based"].load(str(rule_path))
        else:
            self.models["rule_based"].threshold = 0.40

        # 2. Tabular Baseline
        tab_path = self.models_dir / "tabular.joblib"
        self.models["tabular"] = TabularBaselineModel()
        if tab_path.exists():
            self.models["tabular"].load(str(tab_path))
        else:
            self.models["tabular"].threshold = 0.50

        # 3. GNN Model
        gnn_path = self.models_dir / "gnn"
        self.models["gnn"] = GraphSAGEModel()
        if (gnn_path.parent / "gnn.meta.json").exists():
            self.models["gnn"].load(str(gnn_path))
        else:
            self.models["gnn"].threshold = 0.45

        # A missing artifact must never route requests to an unfitted estimator.
        available = {"rule_based"}
        if self.models["tabular"].is_fitted:
            available.add("tabular")
        if self.models["gnn"].is_fitted and self.models["gnn"].model is not None:
            available.add("gnn")
        self.models = {k: model for k, model in self.models.items() if k in available}
        self.active_model_name = next(
            name for name in (settings.ACTIVE_MODEL, "tabular", "gnn", "rule_based")
            if name in available
        )

        logger.info("Loaded models: %s. Active: %s", list(self.models.keys()), self.active_model_name)

    def _warmup_graph_from_db(self):
        """Populate live graph with existing transactions to ensure warm state."""
        db = SessionLocal()
        try:
            tx_records = db.query(Transaction).order_by(Transaction.timestamp.asc()).all()
            for tx in tx_records:
                self._add_to_graph_state(
                    sender_id=tx.sender_id,
                    receiver_id=tx.receiver_id,
                    tx_id=tx.transaction_id,
                    timestamp=tx.timestamp,
                    amount=tx.amount,
                    channel=tx.channel,
                    device_id=tx.device_id,
                    ip_address=tx.ip_address
                )
            logger.info("Warmup complete: live graph has %d nodes, %d edges",
                        self.live_graph.number_of_nodes(), self.live_graph.number_of_edges())
        finally:
            db.close()

    def _add_to_graph_state(
        self,
        sender_id: str,
        receiver_id: str,
        tx_id: str,
        timestamp: datetime,
        amount: float,
        channel: str,
        device_id: Optional[str] = None,
        ip_address: Optional[str] = None
    ):
        """Update in-memory live graph and bipartite lookups."""
        timestamp = self._utc_naive(timestamp)
        self.latest_timestamp = max(timestamp, self.latest_timestamp)
        self.live_graph.add_edge(
            sender_id,
            receiver_id,
            key=tx_id,
            timestamp=timestamp,
            amount=amount,
            channel=channel,
            device_id=device_id,
            ip_address=ip_address
        )
        if device_id:
            if device_id not in self.device_accounts:
                self.device_accounts[device_id] = set()
            self.device_accounts[device_id].add(sender_id)

        if ip_address:
            if ip_address not in self.ip_accounts:
                self.ip_accounts[ip_address] = set()
            self.ip_accounts[ip_address].add(sender_id)

    @staticmethod
    def _utc_naive(value):
        return pd.to_datetime(value, utc=True).tz_localize(None).to_pydatetime()

    def _history_before(self, timestamp):
        """Replay and delayed requests must exclude future transfers and identity links."""
        if timestamp > self.latest_timestamp:
            return self.live_graph, self.device_accounts, self.ip_accounts
        graph = nx.MultiDiGraph()
        devices, ips = {}, {}
        for source, target, key, edge in self.live_graph.edges(keys=True, data=True):
            if edge["timestamp"] >= timestamp:
                continue
            graph.add_edge(source, target, key=key, **edge)
            if edge.get("device_id"):
                devices.setdefault(edge["device_id"], set()).add(source)
            if edge.get("ip_address"):
                ips.setdefault(edge["ip_address"], set()).add(source)
        return graph, devices, ips

    def score_transaction(
        self,
        tx: Dict[str, Any],
        model_override: Optional[str] = None,
        persist_alert: bool = True,
        db: Optional[Session] = None,
        preview: bool = False,
    ) -> Dict[str, Any]:
        """Score a transaction against the historical graph strictly prior to its timestamp."""
        # Select active model
        m_name = (model_override or self.active_model_name).lower()
        model = self.models.get(m_name, self.models[self.active_model_name])

        tx = {**tx, "timestamp": self._utc_naive(tx["timestamp"])}
        graph, devices, ips = self._history_before(tx["timestamp"])
        # 1. Extract features strictly before adding transaction to graph
        features = self.feature_extractor.extract_single(
            tx=tx,
            historical_graph=graph,
            device_accounts=devices,
            ip_accounts=ips
        )

        # Merge transaction metadata into feature row
        merged_row = pd.Series({**tx, **features})

        # 2. Produce explanation and prediction
        explanation = self.explainer.explain(
            tx_row=merged_row,
            model=model,
            graph=graph,
            device_accounts=devices
        )

        if preview:
            return {**explanation, "alert_id": None}

        # 3. Create Alert if Flagged and persist
        alert_id = None
        if explanation["is_flagged"] and persist_alert:
            alert_id = f"ALT_{uuid.uuid4().hex[:10]}"
            should_close = False
            if db is None:
                db = SessionLocal()
                should_close = True

            try:
                alert = Alert(
                    alert_id=alert_id,
                    transaction_id=str(tx["transaction_id"]),
                    timestamp=pd.to_datetime(tx["timestamp"]).to_pydatetime(),
                    risk_score=float(explanation["risk_score"]),
                    risk_level=explanation["risk_level"],
                    model_name=model.model_name,
                    explanation_summary="; ".join(explanation["evidence_summary"][:3]),
                    explanation_details=explanation,
                    status="NEW"
                )
                db.add(alert)
                db.commit()
            except Exception as e:
                db.rollback()
                logger.error("Failed to persist alert %s: %s", alert_id, e)
            finally:
                if should_close:
                    db.close()

        # 4. Now update live graph with this new transaction
        self._add_to_graph_state(
            sender_id=str(tx["sender_id"]),
            receiver_id=str(tx["receiver_id"]),
            tx_id=str(tx["transaction_id"]),
            timestamp=pd.to_datetime(tx["timestamp"]).to_pydatetime(),
            amount=float(tx["amount"]),
            channel=str(tx.get("channel", "mobile")),
            device_id=str(tx["device_id"]) if pd.notna(tx.get("device_id")) else None,
            ip_address=str(tx["ip_address"]) if pd.notna(tx.get("ip_address")) else None
        )

        explanation["alert_id"] = alert_id
        return explanation

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Read benchmark evaluation metrics across models."""
        if self.metrics_file.exists():
            with open(self.metrics_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}


# Global service instance
fraud_service = FraudService()
