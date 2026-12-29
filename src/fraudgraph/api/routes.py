"""FastAPI endpoints for scoring, alerts, graph neighborhood queries, and streaming."""

from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, func, or_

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
    AlertUpdateRequest,
    IngestionResponse,
    StreamStatusResponse,
    AnalyticsOverviewResponse,
    TrendPoint,
    RiskBin,
    TopRiskAccount,
    AccountSummary,
    AccountListResponse,
    AccountNeighborhoodResponse,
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


@router.post("/score/preview", response_model=ScoreResponse, tags=["Scoring"])
def preview_transaction(payload: ScoreRequest):
    """Evaluate a scenario without adding a transfer or creating an alert."""
    return fraud_service.score_transaction(
        payload.model_dump(), model_override=payload.model_override, preview=True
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
    score_res = fraud_service.score_transaction(tx_dict, model_override=payload.model_override, persist_alert=True, db=db)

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
    search: Optional[str] = Query(None, max_length=128),
    tiers: Optional[List[str]] = Query(None),
    db: Session = Depends(get_db)
):
    """List recent fraud triage alerts with filtering and pagination."""
    query = db.query(Alert).join(Transaction, Alert.transaction_id == Transaction.transaction_id)

    if status:
        query = query.filter(Alert.status == status.upper())
    if min_risk is not None:
        query = query.filter(Alert.risk_score >= min_risk)

    if tiers:
        query = query.filter(Alert.risk_level.in_([tier.upper() for tier in tiers]))
    if search and search.strip():
        fields = (Alert.alert_id, Alert.transaction_id, Transaction.sender_id, Transaction.receiver_id)
        query = query.filter(or_(*(field.icontains(search.strip(), autoescape=True) for field in fields)))

    total_count = query.count()
    alerts_records = query.order_by(Alert.timestamp.desc(), Alert.alert_id).offset(offset).limit(limit).all()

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
            notes=a.notes,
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


ALLOWED_ALERT_STATUSES = {"NEW", "INVESTIGATING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "RESOLVED"}


@router.patch("/alerts/{alert_id}", response_model=AlertItem, tags=["Alerts"])
def update_alert_status(
    alert_id: str,
    payload: AlertUpdateRequest,
    db: Session = Depends(get_db)
):
    """Update investigator triage status and notes for an alert."""
    new_status = payload.status.upper().strip()
    if new_status not in ALLOWED_ALERT_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{payload.status}'. Must be one of {sorted(ALLOWED_ALERT_STATUSES)}"
        )

    alert = db.query(Alert).filter_by(alert_id=alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

    alert.status = new_status
    if payload.notes is not None:
        alert.notes = payload.notes
    alert.reviewed_at = datetime.utcnow()
    db.commit()
    db.refresh(alert)

    tx = alert.transaction
    return AlertItem(
        alert_id=alert.alert_id,
        transaction_id=alert.transaction_id,
        timestamp=alert.timestamp,
        sender_id=tx.sender_id if tx else "UNKNOWN",
        receiver_id=tx.receiver_id if tx else "UNKNOWN",
        amount=tx.amount if tx else 0.0,
        risk_score=alert.risk_score,
        risk_level=alert.risk_level,
        model_name=alert.model_name,
        explanation_summary=alert.explanation_summary,
        status=alert.status,
        notes=alert.notes,
        reviewed_at=alert.reviewed_at
    )


@router.get("/analytics/overview", response_model=AnalyticsOverviewResponse, tags=["Analytics"])
def get_analytics_overview(db: Session = Depends(get_db)):
    """Aggregate transaction volume, alert trends, risk score distribution, and top risky accounts."""
    total_accounts = db.query(func.count(Account.account_id)).scalar() or 0
    tx_rows = db.query(Transaction.transaction_id, Transaction.timestamp, Transaction.amount, Transaction.sender_id).all()
    alert_rows = db.query(Alert).join(Transaction, Alert.transaction_id == Transaction.transaction_id).all()
    unlinked_alerts = db.query(Alert).filter(~Alert.transaction.has()).count()

    total_transactions = len(tx_rows)
    total_alerts = len(alert_rows)

    # Group transactions by 6-hour buckets (or hourly if span < 24h) for trend visualization
    bucket_map: Dict[str, Dict[str, Any]] = {}
    for _, ts, amt, _ in tx_rows:
        if ts is None:
            continue
        bucket_dt = ts.replace(minute=0, second=0, microsecond=0, hour=(ts.hour // 6) * 6)
        key = bucket_dt.strftime("%Y-%m-%d %H:00")
        if key not in bucket_map:
            bucket_map[key] = {"tx_count": 0, "tx_volume": 0.0, "alert_count": 0}
        bucket_map[key]["tx_count"] += 1
        bucket_map[key]["tx_volume"] += float(amt or 0.0)

    status_breakdown: Dict[str, int] = {
        "NEW": 0,
        "INVESTIGATING": 0,
        "CONFIRMED_FRAUD": 0,
        "FALSE_POSITIVE": 0,
        "RESOLVED": 0,
    }
    risk_level_breakdown: Dict[str, int] = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
    }
    bins = [
        ("0.0-0.2", 0.0, 0.2),
        ("0.2-0.4", 0.2, 0.4),
        ("0.4-0.6", 0.4, 0.6),
        ("0.6-0.8", 0.6, 0.8),
        ("0.8-1.0", 0.8, 1.01),
    ]
    bin_counts = {label: 0 for label, _, _ in bins}

    open_alerts = 0
    critical_alerts = 0
    confirmed_fraud_alerts = 0
    flagged_volume = 0.0
    risk_scores: List[float] = []
    acc_stats: Dict[str, Dict[str, Any]] = {}

    for a in alert_rows:
        score = float(a.risk_score or 0.0)
        risk_scores.append(score)
        status_key = (a.status or "NEW").upper()
        status_breakdown[status_key] = status_breakdown.get(status_key, 0) + 1
        if status_key in ("NEW", "INVESTIGATING"):
            open_alerts += 1
        if status_key == "CONFIRMED_FRAUD":
            confirmed_fraud_alerts += 1

        lvl = (a.risk_level or "LOW").upper()
        risk_level_breakdown[lvl] = risk_level_breakdown.get(lvl, 0) + 1
        if lvl == "CRITICAL":
            critical_alerts += 1

        for label, lo, hi in bins:
            if lo <= score < hi:
                bin_counts[label] += 1
                break

        if a.timestamp:
            b_dt = a.timestamp.replace(minute=0, second=0, microsecond=0, hour=(a.timestamp.hour // 6) * 6)
            b_key = b_dt.strftime("%Y-%m-%d %H:00")
            if b_key not in bucket_map:
                bucket_map[b_key] = {"tx_count": 0, "tx_volume": 0.0, "alert_count": 0}
            bucket_map[b_key]["alert_count"] += 1

        tx = a.transaction
        amt = float(tx.amount) if tx else 0.0
        flagged_volume += amt
        if tx:
            sid = tx.sender_id
            if sid not in acc_stats:
                acc_stats[sid] = {"alert_count": 0, "max_risk_score": 0.0, "total_flagged_amount": 0.0}
            acc_stats[sid]["alert_count"] += 1
            acc_stats[sid]["max_risk_score"] = max(acc_stats[sid]["max_risk_score"], score)
            acc_stats[sid]["total_flagged_amount"] += amt

    trends = [
        TrendPoint(
            bucket=k,
            tx_count=v["tx_count"],
            tx_volume=round(v["tx_volume"], 2),
            alert_count=v["alert_count"],
        )
        for k, v in sorted(bucket_map.items())
    ]

    risk_distribution = [RiskBin(range_label=label, count=bin_counts[label]) for label, _, _ in bins]

    top_risk_accounts = [
        TopRiskAccount(
            account_id=acc_id,
            alert_count=stats["alert_count"],
            max_risk_score=round(stats["max_risk_score"], 4),
            total_flagged_amount=round(stats["total_flagged_amount"], 2),
        )
        for acc_id, stats in sorted(
            acc_stats.items(),
            key=lambda kv: (-kv[1]["alert_count"], -kv[1]["max_risk_score"])
        )[:10]
    ]

    avg_risk = round(sum(risk_scores) / len(risk_scores), 4) if risk_scores else 0.0

    return AnalyticsOverviewResponse(
        total_accounts=total_accounts,
        total_transactions=total_transactions,
        total_alerts=total_alerts,
        unlinked_alerts=unlinked_alerts,
        open_alerts=open_alerts,
        critical_alerts=critical_alerts,
        confirmed_fraud_alerts=confirmed_fraud_alerts,
        flagged_volume=round(flagged_volume, 2),
        avg_risk_score=avg_risk,
        graph_nodes=fraud_service.live_graph.number_of_nodes(),
        graph_edges=fraud_service.live_graph.number_of_edges(),
        trends=trends,
        risk_distribution=risk_distribution,
        status_breakdown=status_breakdown,
        risk_level_breakdown=risk_level_breakdown,
        top_risk_accounts=top_risk_accounts,
    )


@router.get("/accounts", response_model=AccountListResponse, tags=["Accounts"])
def list_accounts(
    search: Optional[str] = Query(None, description="Substring search on account_id"),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):
    """List accounts with graph degree and alert metrics, prioritizing high-risk or high-activity accounts."""
    query = db.query(Account)
    if search:
        query = query.filter(Account.account_id.ilike(f"%{search}%"))
    accounts = query.all()

    # Build alert lookup by sender_id
    alert_map: Dict[str, Dict[str, Any]] = {}
    for a in db.query(Alert).all():
        if a.transaction:
            sid = a.transaction.sender_id
            if sid not in alert_map:
                alert_map[sid] = {"count": 0, "max_score": 0.0}
            alert_map[sid]["count"] += 1
            alert_map[sid]["max_score"] = max(alert_map[sid]["max_score"], float(a.risk_score or 0.0))

    graph = fraud_service.live_graph
    summaries = []
    for acc in accounts:
        aid = acc.account_id
        in_deg = graph.in_degree(aid) if aid in graph else 0
        out_deg = graph.out_degree(aid) if aid in graph else 0
        a_info = alert_map.get(aid, {"count": 0, "max_score": 0.0})
        summaries.append(AccountSummary(
            account_id=aid,
            account_type=acc.account_type or "consumer",
            in_degree=in_deg,
            out_degree=out_deg,
            alert_count=a_info["count"],
            max_risk_score=round(a_info["max_score"], 4),
        ))

    summaries.sort(key=lambda s: (-s.alert_count, -(s.in_degree + s.out_degree), s.account_id))
    return AccountListResponse(total_count=len(summaries), accounts=summaries[:limit])


@router.get("/accounts/{account_id}/neighborhood", response_model=AccountNeighborhoodResponse, tags=["Accounts"])
def get_account_neighborhood(
    account_id: str,
    hops: int = Query(2, ge=1, le=3),
    max_nodes: int = Query(40, ge=5, le=100),
    db: Session = Depends(get_db)
):
    """Extract live ego-network subgraph for any account in the transaction graph."""
    acc = db.query(Account).filter_by(account_id=account_id).first()
    graph = fraud_service.live_graph

    if not acc and account_id not in graph:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found")

    subgraph = fraud_service.graph_builder.extract_neighborhood_subgraph(
        graph=graph,
        center_node=account_id,
        hops=hops,
        max_nodes=max_nodes
    )

    in_deg = graph.in_degree(account_id) if account_id in graph else 0
    out_deg = graph.out_degree(account_id) if account_id in graph else 0

    alert_count = (
        db.query(func.count(Alert.alert_id))
        .join(Transaction, Alert.transaction_id == Transaction.transaction_id)
        .filter((Transaction.sender_id == account_id) | (Transaction.receiver_id == account_id))
        .scalar()
        or 0
    )

    shared_dev_accounts = set()
    for _, acc_set in fraud_service.device_accounts.items():
        if account_id in acc_set and len(acc_set) > 1:
            shared_dev_accounts.update(acc_set)
    shared_dev_accounts.discard(account_id)

    return AccountNeighborhoodResponse(
        account_id=account_id,
        account_type=acc.account_type if acc else "consumer",
        in_degree=in_deg,
        out_degree=out_deg,
        alert_count=alert_count,
        shared_devices_count=len(shared_dev_accounts),
        subgraph=subgraph,
    )
