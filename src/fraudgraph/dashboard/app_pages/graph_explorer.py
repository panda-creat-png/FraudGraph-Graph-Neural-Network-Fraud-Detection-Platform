"""Interactive live graph topology explorer backed by real NetworkX graph state."""

from typing import Any, Dict, List
import pandas as pd
import streamlit as st
from streamlit.typing import EChartsState

from fraudgraph.dashboard.utils.api_client import (
    fetch_account_neighborhood,
    fetch_accounts,
    render_backend_offline_notice,
)
from fraudgraph.dashboard.utils.charts import build_network_graph_option

def focus_account(account_id):
    st.session_state.explorer_account_id = account_id
    st.session_state.pop("graph_explorer_account_select", None)
    st.session_state.pop("account_search", None)


query = st.text_input("Find an account", placeholder="Search all accounts by ID", key="account_search")
accounts_resp = fetch_accounts(search=query.strip(), limit=200)
if accounts_resp is None:
    render_backend_offline_notice()
    st.stop()

accounts_list: List[Dict[str, Any]] = accounts_resp.get("accounts", [])
focus = st.session_state.explorer_account_id
if not query and focus and not any(a["account_id"] == focus for a in accounts_list):
    extra = fetch_accounts(search=focus) or {}
    accounts_list.extend(a for a in extra.get("accounts", []) if a["account_id"] == focus)
if not accounts_list:
    st.info("No matching accounts. Try a shorter ID.", icon=":material/info:")
    st.stop()

account_options = [a["account_id"] for a in accounts_list]
account_labels = {
    a["account_id"]: (
        f"{a['account_id']} ({a['account_type']}) — "
        f"deg {a['in_degree'] + a['out_degree']} | {a['alert_count']} alerts"
    )
    for a in accounts_list
}

# Sync explorer_account_id default cleanly
if st.session_state.get("explorer_account_id") not in account_options:
    st.session_state.explorer_account_id = account_options[0]

# Controls Bar
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 1.2], vertical_alignment="bottom")
    with c1:
        selected_account = st.selectbox(
            "Account",
            options=account_options,
            index=account_options.index(st.session_state.explorer_account_id),
            format_func=lambda x: account_labels.get(x, x),
            key="graph_explorer_account_select",
        )
        st.session_state.explorer_account_id = selected_account
    with c2:
        hops_val = st.segmented_control(
            "Distance",
            options=[1, 2, 3],
            default=2,
            format_func=lambda h: str(h),
            key="graph_explorer_hops",
        )
        hops = int(hops_val or 2)
    with c3:
        layout_mode = st.segmented_control(
            "Graph layout",
            options=["force", "circular"],
            default="force",
            format_func=lambda m: "Force" if m == "force" else "Circular",
            key="graph_explorer_layout",
        )
        layout = str(layout_mode or "force")
    with c4:
        max_nodes = st.slider(
            "Max nodes",
            min_value=10,
            max_value=80,
            value=35,
            step=5,
            key="graph_explorer_max_nodes",
        )

neighborhood = fetch_account_neighborhood(selected_account, hops=hops, max_nodes=max_nodes)
if not neighborhood:
    st.error("Failed to fetch account neighborhood from backend API.", icon=":material/error:")
    st.stop()

# Account KPIs
with st.grid(4, min_column_width=170, gap="small"):
    st.metric(
        "Account type",
        str(neighborhood.get("account_type", "consumer")).title(),
        border=True,
        height="stretch",
    )
    st.metric(
        "In / Out degree",
        f"{neighborhood.get('in_degree', 0)} / {neighborhood.get('out_degree', 0)}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Linked alerts",
        f"{neighborhood.get('alert_count', 0):,}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Shared-device peers",
        f"{neighborhood.get('shared_devices_count', 0):,}",
        border=True,
        height="stretch",
    )

subgraph = neighborhood.get("subgraph", {})
nodes = subgraph.get("nodes", [])
edges = subgraph.get("edges", [])

graph_col, table_col = st.columns([1.4, 1.0], gap="small")

with graph_col:
    with st.container(border=True, height="stretch"):
        st.subheader(f"Network for {selected_account}", icon=":material/share:")
        st.caption(f"{len(nodes)} nodes and {len(edges)} directed edges within {hops} hops. Select a node to change focus.")

        if nodes:
            chart_event: EChartsState = st.echarts_chart(
                build_network_graph_option(subgraph, layout=layout, selectable=True),
                height=460,
                on_select="rerun",
                key=f"explorer_graph_{selected_account}_{hops}_{layout}_{max_nodes}",
                alt=f"Interactive {hops}-hop directed graph neighborhood around account {selected_account}",
            )

            # Support clicking a node to pivot
            selected_groups = (
                chart_event.selection.selected
                if chart_event and chart_event.selection and hasattr(chart_event.selection, "selected")
                else []
            )
            clicked_idx = None
            for grp in selected_groups:
                if grp.get("data_type") in (None, "node") and grp.get("data_indices"):
                    clicked_idx = grp["data_indices"][0]
                    break

            if clicked_idx is not None and 0 <= clicked_idx < len(nodes):
                clicked_node = nodes[clicked_idx]
                clicked_id = clicked_node["id"]
                if clicked_id != selected_account:
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(
                            f"Selected node: **`{clicked_id}`** "
                            f"(In: {clicked_node.get('in_degree', 0)}, Out: {clicked_node.get('out_degree', 0)})"
                        )
                        st.button(f"Explore {clicked_id}", type="primary",
                                  on_click=focus_account, args=(clicked_id,))
        else:
            st.info("This account has no transactions in the current graph window.", icon=":material/info:")

with table_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Transfers", icon=":material/swap_horiz:")
        if edges:
            edges_df = pd.DataFrame(edges)
            st.dataframe(
                edges_df[["source", "target", "amount", "channel", "timestamp"]],
                hide_index=True,
                height=420,
                alt="Directed transfers inside the selected account neighborhood",
                column_config={
                    "source": st.column_config.TextColumn("From"),
                    "target": st.column_config.TextColumn("To"),
                    "amount": st.column_config.NumberColumn("Amount", format="dollar"),
                    "channel": st.column_config.TextColumn("Channel"),
                    "timestamp": st.column_config.TextColumn("Timestamp"),
                },
            )
        else:
            st.info("No edges in this neighborhood.", icon=":material/info:")