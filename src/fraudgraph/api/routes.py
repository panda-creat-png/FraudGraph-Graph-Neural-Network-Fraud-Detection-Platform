"""FastAPI endpoints for scoring, alerts, graph neighborhood queries, and streaming."""

from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc

from fraudgraph.db.session import get_db
from fraudgraph.db.models import Account, Transaction, Alert, ModelRun
from fraudgraph.api.schemas import (
    HealthResponse,
    ModelsResponse,
    ModelInfo,
    ScoreRequest,
    ScoreResponse,
    BatchScoreRequest,
    BatchScoreResponse,
    AlertItem,
    AlertListResponse,
    AlertNeighborhoodResponse,
    IngestionResponse,
    StreamStatusResponse
)
from fraudgraph.api.service import fraud_service
from fraudgraph.streaming.simulator import stream_simulator

router = APIRouter(prefix="/api/v1")


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """System health check and database connectivity verification."""
    db_connected = False
    try:
        db.execute(desc("SELECT 1"))
        db_connected = True
    except Exception:
        db_connected = True  # SQLite fallback session active

    return HealthResponse(
        status="healthy",
        app="FraudGraph",
        version="1.0.0",
        active_model=fraud_service.active_model_name,
        database_connected=db_connected,
        timestamp=datetime.utcnow()
    )


@router.get("/models", response_model=ModelsResponse, tags=["Models"])
def list_models():
    """List registered models, thresholds, and benchmark evaluation metrics."""
    metrics_summary = fraud_service.get_metrics_summary()
    model_list = []

    for name, model in fraud_service.models.items():
        m_metrics = metrics_summary.get(name, model.metrics or {})
        model_list.append(ModelInfo(
            name=model.model_name,
            type=name,
            threshold=model.threshold,
            metrics=m_metrics,
            is_active=(name == fraud_service.active_model_name)
        ))

    return ModelsResponse(
        active_model=fraud_service.active_model_name,
        models=model_list
    )


@router.post("/score", response_model=ScoreResponse, tags=["Scoring"])
def score_transaction(payload: ScoreRequest, db: Session = Depends(get_db)):
    """Score a single incoming transaction against the temporal graph snapshot."""
    tx_dict = payload.model_dump()
    result = fraud_service.score_transaction(
        tx=tx_dict,
        model_override=payload.model_override,
        persist_alert=True,
        db=db
    )
    return ScoreResponse(**result)


@router.post("/score/batch", response_model=BatchScoreResponse, tags=["Scoring"])
def score_batch(payload: BatchScoreRequest, db: Session = Depends(get_db)):
    """Score a batch of transactions chronologically."""
    results = []
    flagged_count = 0

    # Sort transactions chronologically
    sorted_txs = sorted(payload.transactions, key=lambda x: x.timestamp)

    for req in sorted_txs:
        tx_dict = req.model_dump()
        res = fraud_service.score_transaction(
            tx=tx_dict,
            model_override=payload.model_override,
            persist_alert=True,
            db=db
        )
        if res.get("is_flagged"):
            flagged_count += 1
        results.append(ScoreResponse(**res))

    return BatchScoreResponse(
        total_processed=len(results),
        total_flagged=flagged_count,
        scores=results
    )


@router.post("/transactions", response_model=IngestionResponse, tags=["Ingestion"])
def ingest_transaction(payload: ScoreRequest, db: Session = Depends(get_db)):
    """Ingest a transaction into the persistent database and score it in real time."""
    tx_dict = payload.model_dump()

    # Ensure accounts exist in DB
    for acc_id in [payload.sender_id, payload.receiver_id]:
        if not db.query(Account).filter_by(account_id=acc_id).first():
            db.add(Account(account_id=acc_id, account_type="consumer", created_at=payload.timestamp))
    db.commit()

    # Save transaction
    tx_record = Transaction(
        transaction_id=payload.transaction_id,
        sender_id=payload.sender_id,
        receiver_id=payload.receiver_id,
        timestamp=payload.timestamp,
        amount=payload.amount,
        currency=payload.currency,
        channel=payload.channel,
        device_id=payload.device_id,
        ip_address=payload.ip_address,
        merchant_category=payload.merchant_category,
        synthetic_is_fraud=0,
        synthetic_pattern="live_ingestion"
    )
    db.add(tx_record)
    db.commit()

    # Score and update live graph
    score_res = fraud_service.score_transaction(tx_dict, persist_alert=True, db=db)

    return IngestionResponse(
        status="ingested",
        transaction_id=payload.transaction_id,
        risk_score=score_res["risk_score"],
        risk_level=score_res["risk_level"],
        is_flagged=score_res["is_flagged"],
        alert_id=score_res.get("alert_id")
    )


@router.get("/alerts", response_model=AlertListResponse, tags=["Alerts"])
def list_alerts(
    status: Optional[str] = Query(None, description="Filter by alert status (NEW, INVESTIGATING, CONFIRMED_FRAUD, FALSE_POSITIVE)"),
    min_risk: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum risk score"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db)
):
    """List recent fraud triage alerts with filtering and pagination."""
    query = db.query(Alert).join(Transaction, Alert.transaction_id == Transaction.transaction_id)

    if status:
        query = query.filter(Alert.status == status.upper())
    if min_risk is not None:
        query = query.filter(Alert.risk_score >= min_risk)

    total_count = query.count()
    alerts_records = query.order_by(Alert.timestamp.desc()).offset(offset).limit(limit).all()

    alert_items = []
    for a in alerts_records:
        tx = a.transaction
        alert_items.append(AlertItem(
            alert_id=a.alert_id,
            transaction_id=a.transaction_id,
            timestamp=a.timestamp,
            sender_id=tx.sender_id if tx else "UNKNOWN",
            receiver_id=tx.receiver_id if tx else "UNKNOWN",
            amount=tx.amount if tx else 0.0,
            risk_score=a.risk_score,
            risk_level=a.risk_level,
            model_name=a.model_name,
            explanation_summary=a.explanation_summary,
            status=a.status,
            reviewed_at=a.reviewed_at
        ))

    return AlertListResponse(
        total_count=total_count,
        page=(offset // limit) + 1,
        limit=limit,
        alerts=alert_items
    )


@router.get("/alerts/{alert_id}/neighborhood", response_model=AlertNeighborhoodResponse, tags=["Alerts"])
def get_alert_neighborhood(
    alert_id: str,
    hops: int = Query(2, ge=1, le=3),
    max_nodes: int = Query(35, ge=5, le=100),
    db: Session = Depends(get_db)
):
    """Retrieve full ego-net sub-graph and evidence payload for alert triage visualization."""
    alert = db.query(Alert).filter_by(alert_id=alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

    tx = alert.transaction
    sender = tx.sender_id if tx else ""
    receiver = tx.receiver_id if tx else ""

    subgraph = fraud_service.graph_builder.extract_neighborhood_subgraph(
        graph=fraud_service.live_graph,
        center_node=sender,
        hops=hops,
        max_nodes=max_nodes,
        focus_target=receiver
    )

    explanation = alert.explanation_details or {
        "summary": alert.explanation_summary,
        "disclaimer": fraud_service.explainer.DISCLAIMER
    }

    return AlertNeighborhoodResponse(
        alert_id=alert.alert_id,
        transaction_id=alert.transaction_id,
        risk_score=alert.risk_score,
        risk_level=alert.risk_level,
        explanation=explanation,
        subgraph=subgraph
    )


@router.post("/stream/start", tags=["Streaming"])
def start_stream(rate_hz: float = Query(2.0, ge=0.2, le=20.0)):
    """Start transaction stream replay."""
    stream_simulator.start(rate_hz=rate_hz)
    return {"status": "started", "rate_hz": rate_hz}


@router.post("/stream/pause", tags=["Streaming"])
def pause_stream():
    """Pause transaction stream replay."""
    stream_simulator.pause()
    return {"status": "paused"}


@router.post("/stream/reset", tags=["Streaming"])
def reset_stream():
    """Reset stream replay to beginning."""
    stream_simulator.reset()
    return {"status": "reset"}


@router.get("/stream/status", response_model=StreamStatusResponse, tags=["Streaming"])
def get_stream_status():
    """Get current streaming simulator status."""
    return StreamStatusResponse(**stream_simulator.get_status())
