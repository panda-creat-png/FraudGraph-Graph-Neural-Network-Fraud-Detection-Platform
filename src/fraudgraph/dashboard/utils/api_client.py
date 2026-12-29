"""Cached API client and formatting helpers for the FraudGraph Streamlit dashboard."""

import os
from typing import Any, Dict, Optional
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


@st.cache_resource
def get_http_session() -> requests.Session:
    """Reuse a single HTTP session across reruns for connection pooling."""
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})
    return session


def api_request(
    endpoint: str,
    method: str = "GET",
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """Send an HTTP request to the FastAPI backend; returns parsed JSON or None on failure."""
    url = f"{API_URL}{endpoint}"
    session = get_http_session()
    try:
        resp = session.request(
            method=method.upper(),
            url=url,
            params=params,
            json=json_body,
            timeout=timeout,
        )
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health() -> Optional[Dict[str, Any]]:
    return api_request("/api/v1/health", timeout=3.0)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_analytics_overview() -> Optional[Dict[str, Any]]:
    return api_request("/api/v1/analytics/overview")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_alerts(
    status: Optional[str] = None,
    min_risk: Optional[float] = None,
    limit: int = 100,
    offset: int = 0,
    search: str = "",
    tiers: tuple[str, ...] = (),
) -> Optional[Dict[str, Any]]:
    params: Dict[str, Any] = {"limit": limit, "offset": offset}
    if search:
        params["search"] = search
    if tiers:
        params["tiers"] = tiers
    if status and status != "ALL":
        params["status"] = status
    if min_risk is not None and min_risk > 0:
        params["min_risk"] = min_risk
    return api_request("/api/v1/alerts", params=params)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_models() -> Optional[Dict[str, Any]]:
    return api_request("/api/v1/models")


@st.cache_data(ttl=15, show_spinner=False)
def fetch_accounts(search: Optional[str] = None, limit: int = 100) -> Optional[Dict[str, Any]]:
    params: Dict[str, Any] = {"limit": limit}
    if search:
        params["search"] = search
    return api_request("/api/v1/accounts", params=params)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_alert_neighborhood(alert_id: str, hops: int = 2, max_nodes: int = 35) -> Optional[Dict[str, Any]]:
    return api_request(
        f"/api/v1/alerts/{alert_id}/neighborhood",
        params={"hops": hops, "max_nodes": max_nodes},
    )


@st.cache_data(ttl=15, show_spinner=False)
def fetch_account_neighborhood(account_id: str, hops: int = 2, max_nodes: int = 40) -> Optional[Dict[str, Any]]:
    return api_request(
        f"/api/v1/accounts/{account_id}/neighborhood",
        params={"hops": hops, "max_nodes": max_nodes},
    )


def clear_data_caches() -> None:
    """Invalidate cached read endpoints after a mutation (triage update, new score, stream step)."""
    fetch_analytics_overview.clear()
    fetch_alerts.clear()
    fetch_accounts.clear()
    fetch_alert_neighborhood.clear()
    fetch_account_neighborhood.clear()


def render_backend_offline_notice() -> None:
    """Display an actionable error banner when FastAPI is not running."""
    st.error(
        f"Cannot connect to the FraudGraph API at `{API_URL}`. "
        "Start the backend server with `.\\.venv\\Scripts\\uvicorn.exe fraudgraph.api.main:app --host 127.0.0.1 --port 8000` "
        "(or `.\\run.ps1 api`) and refresh.",
        title="Backend API unreachable",
        icon=":material/cloud_off:",
    )


def risk_badge_markdown(level: str) -> str:
    """Return a clean Streamlit Markdown colored badge for a risk level."""
    lvl = (level or "LOW").upper()
    color_map = {
        "CRITICAL": "red",
        "HIGH": "orange",
        "MEDIUM": "yellow",
        "LOW": "green",
    }
    color = color_map.get(lvl, "gray")
    return f":{color}-badge[{lvl}]"


def status_badge_markdown(status: str) -> str:
    """Return a clean Streamlit Markdown colored badge for an alert review status."""
    st_val = (status or "NEW").upper()
    color_map = {
        "NEW": "blue",
        "INVESTIGATING": "orange",
        "CONFIRMED_FRAUD": "red",
        "FALSE_POSITIVE": "green",
        "RESOLVED": "gray",
    }
    color = color_map.get(st_val, "gray")
    return f":{color}-badge[{st_val.replace('_', ' ')}]"
