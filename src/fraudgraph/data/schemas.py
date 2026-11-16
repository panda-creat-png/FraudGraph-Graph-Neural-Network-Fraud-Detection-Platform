"""Pydantic schemas for data validation and ingestion."""

from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator


class AccountSchema(BaseModel):
    """Schema for account records."""
    account_id: str = Field(..., description="Unique account identifier")
    account_type: Literal["consumer", "merchant", "business"] = Field(
        default="consumer",
        description="Type of account"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Account creation timestamp"
    )
    initial_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_compromised: bool = Field(default=False)


class TransactionInput(BaseModel):
    """Schema for incoming transaction payload before scoring/ingestion."""
    transaction_id: str = Field(..., description="Unique transaction ID")
    sender_id: str = Field(..., description="Originating account ID")
    receiver_id: str = Field(..., description="Destination account ID")
    timestamp: datetime = Field(..., description="Timestamp of transaction")
    amount: float = Field(..., gt=0.0, description="Transaction amount (must be positive)")
    currency: str = Field(default="USD", max_length=3)
    channel: Literal["mobile", "web", "pos", "atm", "wire"] = Field(default="mobile")
    device_id: Optional[str] = Field(default=None, description="Hardware device fingerprint")
    ip_address: Optional[str] = Field(default=None, description="Client IP address")
    merchant_category: Optional[str] = Field(default=None, description="MCC category if applicable")
    synthetic_is_fraud: Optional[int] = Field(default=0, ge=0, le=1, description="Ground truth synthetic label")
    synthetic_pattern: Optional[str] = Field(default="normal", description="Planted synthetic pattern type")

    @field_validator("receiver_id")
    @classmethod
    def prevent_self_transfers(cls, v, info):
        if "sender_id" in info.data and v == info.data["sender_id"]:
            # Self-transfers can be tracked as unusual behavior, but validate sender!=receiver if required
            pass
        return v


class TransactionRecord(TransactionInput):
    """Full database transaction record."""
    created_at: datetime = Field(default_factory=datetime.utcnow)
