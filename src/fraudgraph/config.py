"""Configuration management for FraudGraph using Pydantic Settings."""

import os
from pathlib import Path
from typing import Literal, List, Optional, Union, Any
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings with environment variable override support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "FraudGraph"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug_flag(cls, v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "debug", "dev")
        return bool(v)

    # Database
    DATABASE_URL: str = Field(
        default=f"sqlite:///{PROJECT_ROOT / 'data' / 'fraudgraph.db'}",
        description="Database connection string (SQLite or PostgreSQL)"
    )

    # Graph parameters
    ROLLING_WINDOWS_HOURS: List[int] = [1, 24, 168]
    CYCLE_MAX_LENGTH: int = 3
    EGO_NET_HOURS: int = 48

    # ML & Evaluation
    ACTIVE_MODEL: Literal["tabular", "gnn", "rule_based"] = "tabular"
    RANDOM_SEED: int = 42
    TEST_SIZE: float = 0.15
    VAL_SIZE: float = 0.15
    REVIEW_CAPACITY_PERCENT: float = 0.05
    GNN_HIDDEN_DIM: int = 32
    GNN_NUM_LAYERS: int = 2
    GNN_EPOCHS: int = 40
    GNN_LEARNING_RATE: float = 0.01

    # Streaming
    DEFAULT_STREAM_RATE: float = 2.0  # Events per second


settings = Settings()
