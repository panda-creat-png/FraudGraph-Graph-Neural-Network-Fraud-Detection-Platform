"""Alert triage and case investigation workspace."""

import pandas as pd
import streamlit as st
from streamlit.typing import DataframeState

from fraudgraph.dashboard.utils.api_client import (
    api_request,
    clear_data_caches,
    fetch_alert_neighborhood,
    fetch_alerts,
    render_backend_offline_notice,
    risk_badge_markdown,
    status_badge_markdown,
)
from fraudgraph.dashboard.utils.charts import (
    build_feature_attribution_option,
    build_network_graph_option,
)

PAGE_SIZE = 25

with st.container(border=True):
    search, status, risk = st.columns([2, 1, 1])
    search_q = search.text_input("Search by ID", placeholder="Account, transaction or alert",
                                 max_chars=128, key="triage_search").strip()
    status_filter = status.selectbox(
        "Review status", ["ALL", "NEW", "INVESTIGATING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "RESOLVED"],
        format_func=lambda x: x.replace("_", " ").title(),
    )
    min_risk = risk.slider("Minimum score", 0.0, 1.0, 0.0, 0.05)
    risk_tiers = st.pills("Risk tiers", ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                          format_func=str.title, selection_mode="multi",
                          help="Leave empty to include every tier.")

filters = (search_q, status_filter, min_risk, tuple(risk_tiers))
if st.session_state.get("queue_filters") != filters:
    st.session_state.queue_filters = filters
    st.session_state.queue_page = 0
index = st.session_state.queue_page
result = fetch_alerts(status_filter, min_risk, PAGE_SIZE, index * PAGE_SIZE, search_q, tuple(risk_tiers))
if result is None:
    render_backend_offline_notice()
    st.stop()

filtered_alerts = result["alerts"]
total = result["total_count"]
if not filtered_alerts and index:
    st.session_state.queue_page = 0
    st.rerun()
if not filtered_alerts:
    st.info("No matching alerts. Clear the search or broaden the filters.")
    st.stop()

with st.container(horizontal=True, vertical_alignment="center"):
    st.subheader(f"{total:,} matching alerts", width="stretch")
    if total > PAGE_SIZE:
        if st.button("Previous", disabled=index == 0):
            st.session_state.queue_page -= 1
            st.rerun()
        st.caption(f"Page {index + 1} of {(total + PAGE_SIZE - 1) // PAGE_SIZE}")
        if st.button("Next", disabled=(index + 1) * PAGE_SIZE >= total):
            st.session_state.queue_page += 1
            st.rerun()
st.caption("Select a row to review the evidence below. The first case opens by default.")

queue_df = pd.DataFrame(filtered_alerts)
queue_df["timestamp"] = pd.to_datetime(queue_df["timestamp"])

selection_event: DataframeState = st.dataframe(
    queue_df[[
        "alert_id",
        "timestamp",
        "sender_id",
        "receiver_id",
        "amount",
        "risk_score",
        "risk_level",
        "status",
        "model_name",
    ]],
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="queue_" + "_".join(row["alert_id"] for row in filtered_alerts),
    height=min(320, 40 + 36 * len(filtered_alerts)),
    alt="Filterable compliance alert queue showing transaction details, risk scores, and review status",
    column_config={
        "alert_id": st.column_config.TextColumn("Alert ID", pinned=True),
        "timestamp": st.column_config.DatetimeColumn("Timestamp", format="MMM DD, HH:mm"),
        "sender_id": st.column_config.TextColumn("Sender"),
        "receiver_id": st.column_config.TextColumn("Receiver"),
        "amount": st.column_config.NumberColumn("Amount", format="dollar"),
        "risk_score": st.column_config.ProgressColumn(
            "Risk score", min_value=0.0, max_value=1.0, format="%.3f"
        ),
        "risk_level": st.column_config.TextColumn("Tier"),
        "status": st.column_config.TextColumn("Status"),
        "model_name": st.column_config.TextColumn("Model"),
    },
)

selected_rows = selection_event.selection.rows if selection_event and selection_event.selection else []
if selected_rows:
    selected_alert = filtered_alerts[selected_rows[0]]
else:
    selected_alert = filtered_alerts[0]

selected_id = selected_alert["alert_id"]
detail_data = fetch_alert_neighborhood(selected_id, hops=2, max_nodes=35)

if not detail_data:
    st.warning("Unable to load neighborhood details for the selected alert.", icon=":material/warning:")
    st.stop()

expl = detail_data.get("explanation", {})
subgraph_data = detail_data.get("subgraph", {})

# Split Inspector: Evidence & Disposition (left) | Interactive 2-Hop Graph (right)
left_col, right_col = st.columns([1.1, 1.2], gap="medium")

with left_col:
    with st.container(border=True, height="stretch"):
        st.subheader(f"Case {selected_id}", icon=":material/policy:")
        st.markdown(
            f"{risk_badge_markdown(detail_data['risk_level'])} "
            f"{status_badge_markdown(selected_alert['status'])} "
            f"`Score: {detail_data['risk_score']:.3f}`"
        )

        st.table(
            {
                "Transaction": f"`{selected_alert['transaction_id']}`",
                "Transfer": f"`{selected_alert['sender_id']}` -> `{selected_alert['receiver_id']}`",
                "Amount": f"**${float(selected_alert['amount']):,.2f}**",
                "Model": f"`{selected_alert['model_name']}`",
            },
            border="horizontal",
        )

        st.markdown("**Evidence**")
        evidence_list = expl.get("evidence_summary", [])
        if isinstance(evidence_list, list) and evidence_list:
            for ev in evidence_list:
                st.markdown(f":material/chevron_right: {ev}")
        else:
            st.caption(selected_alert.get("explanation_summary", "No evidence details recorded."))

        top_feats = expl.get("top_contributing_features", [])
        if top_feats:
            st.markdown("**Top contributing features**")
            opt = build_feature_attribution_option(top_feats)
            if opt:
                st.echarts_chart(
                    opt,
                    height=200,
                    alt="Horizontal bar chart of top features contributing to the transaction risk score",
                )

        # Investigator Disposition Form
        with st.form(key=f"disposition_form_{selected_id}"):
            st.markdown("**Review decision**")
            status_options = ["NEW", "INVESTIGATING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "RESOLVED"]
            current_idx = status_options.index(selected_alert["status"]) if selected_alert["status"] in status_options else 0
            new_status = st.selectbox("Case status", status_options, index=current_idx)
            notes_val = st.text_area(
                "Investigation notes",
                value=selected_alert.get("notes") or "",
                placeholder="Document compliance rationale, customer outreach, or escalation notes...",
                height=80,
            )
            save_btn = st.form_submit_button("Save review", type="primary", icon=":material/save:", width="stretch")

            if save_btn:
                updated = api_request(
                    f"/api/v1/alerts/{selected_id}",
                    method="PATCH",
                    json_body={"status": new_status, "notes": notes_val},
                )
                if updated:
                    clear_data_caches()
                    st.toast(f"Alert {selected_id} updated to {new_status}", icon=":material/check_circle:")
                    st.rerun()
                else:
                    st.error("Failed to save disposition to API.", icon=":material/error:")

with right_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Connected accounts", icon=":material/hub:")
        nodes = subgraph_data.get("nodes", [])
        edges = subgraph_data.get("edges", [])

        st.caption(
            f"Showing {len(nodes)} connected accounts and {len(edges)} directed transfers around "
            f"{subgraph_data.get('center', '')}. Drag nodes or scroll to zoom."
        )

        if st.button("Explore sender", icon=":material/hub:"):
            st.session_state.explorer_account_id = selected_alert["sender_id"]
            st.switch_page("app_pages/graph_explorer.py")

        if nodes:
            st.echarts_chart(
                build_network_graph_option(subgraph_data, layout="force"),
                height=440,
                alt="Interactive 2-hop directed network graph showing sender, receiver, and connected counterparties",
            )
        else:
            st.info("No historical edges found in the current lookback window.", icon=":material/info:")

        neigh_ev = expl.get("neighborhood_evidence", {})
        if neigh_ev:
            with st.expander("Structural neighborhood summary", icon=":material/analytics:"):
                st.table(
                    {
                        "Sender 7d out-degree": f"{neigh_ev.get('sender_out_degree_7d', 0)}",
                        "Sender 7d in-degree": f"{neigh_ev.get('sender_in_degree_7d', 0)}",
                        "Receiver 7d in-degree": f"{neigh_ev.get('receiver_in_degree_7d', 0)}",
                        "Shared device ID": str(neigh_ev.get("shared_device_id") or "None"),
                        "Cycle detected": "Yes" if neigh_ev.get("cycle_detected") else "No",
                    },
                    border="horizontal",
                )
