"""Pydantic request and response schemas for the FraudGraph API."""

from datetime import datetime
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    app: str = "FraudGraph"
    version: str = "1.0.0"
    active_model: str
    database_connected: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelInfo(BaseModel):
    name: str
    type: str
    threshold: float
    metrics: Dict[str, Any]
    is_active: bool


class ModelsResponse(BaseModel):
    active_model: str
    models: List[ModelInfo]


class ScoreRequest(BaseModel):
    transaction_id: str = Field(..., description="Unique transaction identifier")
    sender_id: str = Field(..., description="Originating account ID")
    receiver_id: str = Field(..., description="Receiving account ID")
    timestamp: datetime = Field(..., description="Transaction execution timestamp")
    amount: float = Field(..., gt=0.0, description="Amount in USD")
    currency: str = Field(default="USD", max_length=3)
    channel: str = Field(default="mobile")
    device_id: Optional[str] = None
    ip_address: Optional[str] = None
    merchant_category: Optional[str] = None
    model_override: Optional[str] = Field(default=None, description="rule_based, tabular, or gnn")


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float


class NeighborhoodEvidence(BaseModel):
    sender_id: str
    receiver_id: str
    shared_device_id: Optional[str] = None
    accounts_sharing_device: List[str] = []
    sender_out_degree_7d: int = 0
    sender_in_degree_7d: int = 0
    receiver_in_degree_7d: int = 0
    cycle_detected: bool = False


class ScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    is_flagged: bool
    threshold: float
    model_name: str
    evidence_summary: List[str]
    top_contributing_features: List[FeatureContribution] = []
    neighborhood_evidence: NeighborhoodEvidence
    disclaimer: str
    alert_id: Optional[str] = None


class BatchScoreRequest(BaseModel):
    transactions: List[ScoreRequest]
    model_override: Optional[str] = None


class BatchScoreResponse(BaseModel):
    total_processed: int
    total_flagged: int
    scores: List[ScoreResponse]


class AlertItem(BaseModel):
    alert_id: str
    transaction_id: str
    timestamp: datetime
    sender_id: str
    receiver_id: str
    amount: float
    risk_score: float
    risk_level: str
    model_name: str
    explanation_summary: str
    status: str
    notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None


class AlertListResponse(BaseModel):
    total_count: int
    page: int
    limit: int
    alerts: List[AlertItem]


class SubgraphNode(BaseModel):
    id: str
    label: str
    role: str
    in_degree: int = 0
    out_degree: int = 0


class SubgraphEdge(BaseModel):
    source: str
    target: str
    key: Optional[str] = None
    amount: float = 0.0
    timestamp: Optional[str] = None
    channel: str = "mobile"


class AlertNeighborhoodResponse(BaseModel):
    alert_id: str
    transaction_id: str
    risk_score: float
    risk_level: str
    explanation: Dict[str, Any]
    subgraph: Dict[str, Any]  # nodes, edges, center, target, node_count, edge_count


class IngestionResponse(BaseModel):
    status: str
    transaction_id: str
    risk_score: float
    risk_level: str
    is_flagged: bool
    alert_id: Optional[str] = None


class StreamStatusResponse(BaseModel):
    is_running: bool
    current_index: int
    total_events: int
    playback_speed: float
    total_alerts_emitted: int
    last_event_time: Optional[datetime] = None


class AlertUpdateRequest(BaseModel):
    status: str = Field(..., description="NEW, INVESTIGATING, CONFIRMED_FRAUD, FALSE_POSITIVE, RESOLVED")
    notes: Optional[str] = Field(default=None, max_length=2000)


class TrendPoint(BaseModel):
    bucket: str
    tx_count: int
    tx_volume: float
    alert_count: int


class RiskBin(BaseModel):
    range_label: str
    count: int


class TopRiskAccount(BaseModel):
    account_id: str
    alert_count: int
    max_risk_score: float
    total_flagged_amount: float


class AnalyticsOverviewResponse(BaseModel):
    total_accounts: int
    total_transactions: int
    total_alerts: int
    unlinked_alerts: int = 0
    open_alerts: int
    critical_alerts: int
    confirmed_fraud_alerts: int
    flagged_volume: float
    avg_risk_score: float
    graph_nodes: int
    graph_edges: int
    trends: List[TrendPoint]
    risk_distribution: List[RiskBin]
    status_breakdown: Dict[str, int]
    risk_level_breakdown: Dict[str, int]
    top_risk_accounts: List[TopRiskAccount]


class AccountSummary(BaseModel):
    account_id: str
    account_type: str
    in_degree: int
    out_degree: int
    alert_count: int
    max_risk_score: float


class AccountListResponse(BaseModel):
    total_count: int
    accounts: List[AccountSummary]


class AccountNeighborhoodResponse(BaseModel):
    account_id: str
    account_type: str
    in_degree: int
    out_degree: int
    alert_count: int
    shared_devices_count: int
    subgraph: Dict[str, Any]
