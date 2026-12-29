"""Live chronological streaming replay simulator and real-time scoring sandbox."""

from datetime import datetime, timezone
from typing import Any, Dict
from uuid import uuid4
import streamlit as st

from fraudgraph.dashboard.utils.api_client import (
    api_request,
    clear_data_caches,
    fetch_models,
    render_backend_offline_notice,
    risk_badge_markdown,
)
from fraudgraph.dashboard.utils.charts import build_risk_gauge_option

mode = st.segmented_control(
    "Simulation mode", ["Test transaction", "Replay stream"],
    default="Test transaction", label_visibility="collapsed",
)


@st.fragment(run_every=2)
def render_stream_panel() -> None:
    """Self-refreshing stream simulator controls and live progress telemetry."""
    status_data = api_request("/api/v1/stream/status", timeout=3.0)
    if status_data is None:
        render_backend_offline_notice()
        return

    is_running = bool(status_data.get("is_running", False))
    curr_idx = int(status_data.get("current_index", 0))
    tot_evts = max(1, int(status_data.get("total_events", 1)))
    alerts_emitted = int(status_data.get("total_alerts_emitted", 0))
    speed = float(status_data.get("playback_speed", 2.0))
    last_ev = status_data.get("last_event_time") or "Not started"

    with st.container(border=True):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.subheader("Transaction replay", icon=":material/stream:")
        with top_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if is_running:
                    st.badge("Streaming live", icon=":material/sensors:", color="green")
                else:
                    st.badge("Paused", icon=":material/pause_circle:", color="gray")

        c1, c2, c3, c4 = st.columns([1, 1, 1.5, 2], vertical_alignment="bottom")
        with c1:
            if is_running:
                if st.button("Pause replay", icon=":material/pause:", width="stretch", key="stream_pause"):
                    api_request("/api/v1/stream/pause", method="POST")
                    clear_data_caches()
                    st.rerun()
            else:
                if st.button("Start replay", icon=":material/play_arrow:", type="primary", width="stretch", key="stream_start"):
                    rate_val = st.session_state.get("stream_rate_pick") or speed
                    api_request("/api/v1/stream/start", method="POST", params={"rate_hz": rate_val})
                    clear_data_caches()
                    st.rerun()
        with c2:
            if st.button("Reset stream", icon=":material/restart_alt:", width="stretch", key="stream_reset"):
                api_request("/api/v1/stream/reset", method="POST")
                clear_data_caches()
                st.rerun()
        with c3:
            selected_rate = st.segmented_control(
                "Playback rate (tx/sec)",
                options=[1.0, 2.0, 5.0, 10.0],
                default=speed if speed in (1.0, 2.0, 5.0, 10.0) else 2.0,
                format_func=lambda r: f"{int(r)}/s",
                key="stream_rate_pick",
            )
            if selected_rate and is_running and abs(float(selected_rate) - speed) > 0.05:
                api_request("/api/v1/stream/start", method="POST", params={"rate_hz": float(selected_rate)})
        with c4:
            st.progress(min(1.0, curr_idx / tot_evts))
            st.caption(f"Processed {curr_idx:,} / {tot_evts:,} events | Last event: {last_ev}")

        with st.grid(3, gap="medium"):
            st.metric("Events replayed", f"{curr_idx:,}", border=True, height="stretch")
            st.metric("Alerts emitted", f"{alerts_emitted:,}", border=True, height="stretch")
            st.metric("Current rate", f"{speed:.1f} tx/sec", border=True, height="stretch")

        if is_running:
            clear_data_caches()


if mode == "Replay stream":
    render_stream_panel()
    st.stop()

# Real-time Scoring Sandbox with Scenario Presets
st.subheader("Test a transfer", icon=":material/science:")
st.caption("Choose a scenario and adjust the transfer details. Previews leave the network and alert queue unchanged.")

SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "Normal retail transfer": {
        "sender": "ACC_00001",
        "receiver": "ACC_00015",
        "amount": 48.50,
        "channel": "pos",
        "device": "DEV_NORMAL_01",
    },
    "High-value wire": {
        "sender": "ACC_00010",
        "receiver": "ACC_00099",
        "amount": 4250.00,
        "channel": "wire",
        "device": "DEV_WIRE_99",
    },
    "Suspicious mobile burst": {
        "sender": "ACC_00012",
        "receiver": "ACC_00088",
        "amount": 1650.00,
        "channel": "mobile",
        "device": "DEV_FRAUD_NEXUS_101",
    },
}

preset_choice = st.pills(
    "Scenario presets",
    list(SCENARIO_PRESETS.keys()),
    default="Normal retail transfer",
    key="sandbox_preset_pills",
    on_change=lambda: st.session_state.pop("last_sandbox_result", None),
)
preset = SCENARIO_PRESETS.get(preset_choice or "Normal retail transfer", SCENARIO_PRESETS["Normal retail transfer"])

registry = fetch_models() or {}
model_types = [m["type"] for m in registry.get("models", [])]
sandbox_left, sandbox_right = st.columns([1.1, 1.0], gap="medium")

with sandbox_left:
    with st.form(f"scenario_{preset_choice}"):
        c1, c2 = st.columns(2)
        with c1:
            sender_id = st.text_input("Sender account ID", value=preset["sender"])
            amount = st.number_input("Amount ($)", min_value=1.0, max_value=100000.0, value=float(preset["amount"]))
            device_id = st.text_input("Device ID (optional)", value=preset["device"])
        with c2:
            receiver_id = st.text_input("Receiver account ID", value=preset["receiver"])
            channels = ["mobile", "web", "wire", "pos", "atm"]
            ch_idx = channels.index(preset["channel"]) if preset["channel"] in channels else 0
            channel = st.selectbox("Channel", channels, index=ch_idx)
            model_override = st.selectbox(
                "Scoring model", [None, *model_types],
                format_func=lambda name: name or f"Active ({registry.get('active_model', 'default')})",
            )

        persist = st.checkbox("Save this transfer and create an alert if flagged", value=False)
        submitted = st.form_submit_button("Score transaction", type="primary", icon=":material/bolt:", width="stretch")

with sandbox_right:
    with st.container(border=True, height="stretch"):
        st.markdown("**Last result**")
        if submitted:
            st.session_state.pop("last_sandbox_result", None)
            now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
            payload = {
                "transaction_id": f"TX_SANDBOX_{uuid4().hex}",
                "sender_id": sender_id.strip(),
                "receiver_id": receiver_id.strip(),
                "timestamp": now_iso,
                "amount": float(amount),
                "currency": "USD",
                "channel": channel,
                "device_id": device_id.strip() or None,
                "model_override": model_override,
            }
            endpoint = "/api/v1/transactions" if persist else "/api/v1/score/preview"
            res = api_request(endpoint, method="POST", json_body=payload)
            if res:
                res["scenario"] = f"{sender_id} to {receiver_id} / USD {amount:,.2f}"
                res.setdefault("model_name", model_override or registry.get("active_model", "default"))
            if res and not persist:
                st.session_state["last_sandbox_result"] = res
            elif res and persist:
                clear_data_caches()
                st.session_state["last_sandbox_result"] = res
                st.toast("Transaction ingested and scored", icon=":material/check:")
            else:
                st.error("Scoring request failed. Verify the FastAPI server is running.", icon=":material/error:")

        result = st.session_state.get("last_sandbox_result")
        if result:
            st.caption(result["scenario"])
            score_val = float(result.get("risk_score", 0.0))
            risk_lvl = str(result.get("risk_level", "LOW"))
            st.echarts_chart(
                build_risk_gauge_option(score_val, risk_lvl),
                height=240,
                alt=f"Risk gauge showing {score_val * 100:.1f}% ({risk_lvl}) risk score",
            )
            st.markdown(
                f"{risk_badge_markdown(risk_lvl)} "
                f"**Flagged:** {'Yes' if result.get('is_flagged') else 'No'} "
                f"| **Model:** `{result.get('model_name', model_override)}`"
            )
            ev_items = result.get("evidence_summary", [])
            if ev_items:
                for ev in ev_items:
                    st.markdown(f":material/chevron_right: {ev}")
        else:
            st.info(
                "Submit a transaction to inspect its calibrated risk score and graph evidence.",
                icon=":material/touch_app:",
            )
