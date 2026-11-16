"""SQLAlchemy database models for FraudGraph."""

import datetime
from sqlalchemy import (
    Column,
    String,
    Float,
    Integer,
    DateTime,
    Boolean,
    Text,
    ForeignKey,
    JSON,
    Index
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Account(Base):
    __tablename__ = "accounts"

    account_id = Column(String(64), primary_key=True, index=True)
    account_type = Column(String(32), default="consumer")  # consumer, merchant, business
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    initial_risk_score = Column(Float, default=0.0)
    is_compromised = Column(Boolean, default=False)

    # Relationships
    sent_transactions = relationship(
        "Transaction",
        foreign_keys="Transaction.sender_id",
        back_populates="sender",
        lazy="dynamic"
    )
    received_transactions = relationship(
        "Transaction",
        foreign_keys="Transaction.receiver_id",
        back_populates="receiver",
        lazy="dynamic"
    )


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id = Column(String(64), primary_key=True, index=True)
    sender_id = Column(String(64), ForeignKey("accounts.account_id"), nullable=False, index=True)
    receiver_id = Column(String(64), ForeignKey("accounts.account_id"), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    amount = Column(Float, nullable=False)
    currency = Column(String(3), default="USD")
    channel = Column(String(32), default="mobile")  # mobile, web, pos, atm, wire
    device_id = Column(String(64), index=True, nullable=True)
    ip_address = Column(String(64), nullable=True)
    merchant_category = Column(String(64), nullable=True)

    # Synthetic label & ground truth pattern (explicitly labeled as synthetic)
    synthetic_is_fraud = Column(Integer, default=0, index=True)
    synthetic_pattern = Column(String(64), default="normal")

    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Relationships
    sender = relationship("Account", foreign_keys=[sender_id], back_populates="sent_transactions")
    receiver = relationship("Account", foreign_keys=[receiver_id], back_populates="received_transactions")
    alerts = relationship("Alert", back_populates="transaction", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_tx_timestamp_sender", "timestamp", "sender_id"),
        Index("idx_tx_timestamp_receiver", "timestamp", "receiver_id"),
    )


class Alert(Base):
    __tablename__ = "alerts"

    alert_id = Column(String(64), primary_key=True, index=True)
    transaction_id = Column(String(64), ForeignKey("transactions.transaction_id"), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    risk_score = Column(Float, nullable=False)  # 0.0 to 1.0
    risk_level = Column(String(16), nullable=False)  # LOW, MEDIUM, HIGH, CRITICAL
    model_name = Column(String(64), nullable=False)
    explanation_summary = Column(Text, nullable=False)
    explanation_details = Column(JSON, nullable=True)
    status = Column(String(32), default="NEW", index=True)  # NEW, INVESTIGATING, CONFIRMED_FRAUD, FALSE_POSITIVE, RESOLVED
    notes = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    # Relationships
    transaction = relationship("Transaction", back_populates="alerts")


class ModelRun(Base):
    __tablename__ = "model_runs"

    run_id = Column(String(64), primary_key=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    model_type = Column(String(64), nullable=False)  # rule_based, tabular, gnn
    metrics = Column(JSON, nullable=False)
    config = Column(JSON, nullable=True)
    threshold = Column(Float, nullable=False)
    is_active = Column(Boolean, default=False)
