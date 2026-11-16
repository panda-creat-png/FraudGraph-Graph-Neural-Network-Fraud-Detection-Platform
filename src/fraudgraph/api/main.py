"""FastAPI application factory and middleware configuration for FraudGraph."""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fraudgraph.config import settings
from fraudgraph.db.session import init_db
from fraudgraph.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    init_db()

    app = FastAPI(
        title="FraudGraph API",
        description=(
            "Graph Neural Network Financial Fraud Detection & Explainable Decision-Support Service. "
            "Scores transactions against dynamic temporal graph snapshots, detects high-velocity attacks, "
            "shared device nexus rings, and circular wash trading."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )

    # Enable CORS for Streamlit and external clients
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    @app.get("/")
    def root():
        return {
            "app": "FraudGraph",
            "version": "1.0.0",
            "documentation": "/docs",
            "health": "/api/v1/health"
        }

    return app


app = create_app()
