"""Risk overview with direct navigation into account investigations."""

import pandas as pd
import streamlit as st

from fraudgraph.dashboard.utils.api_client import fetch_analytics_overview, render_backend_offline_notice
from fraudgraph.dashboard.utils.charts import (
    build_risk_distribution_option,
    build_volume_alert_trend_option,
    severity_chart,
)

data = fetch_analytics_overview()
if not data:
    render_backend_offline_notice()
    st.stop()

tx = data["total_transactions"]
alerts = data["total_alerts"]
with st.grid(4, min_column_width=180):
    for label, value, detail, icon in [
        ("Transactions", f"{tx:,}", f"{data['total_accounts']:,} accounts", "swap_horiz"),
        ("Alerts", f"{alerts:,}", f"{alerts / tx:.2%} flag rate" if tx else "No transfers", "notifications"),
        ("Open cases", f"{data['open_alerts']:,}", f"{data['critical_alerts']:,} critical overall", "inbox"),
        ("Flagged volume", f"${data['flagged_volume']:,.0f}", f"{data['avg_risk_score']:.1%} average risk", "payments"),
    ]:
        st.metric(label, value, icon=f":material/{icon}:", border=True,
                  delta=detail, delta_color="off", delta_arrow="off")

if data.get("unlinked_alerts"):
    st.caption(
        f"Queue totals cover saved transfers. {data['unlinked_alerts']:,} other alerts "
        "have no matching transaction and are excluded from this overview."
    )

activity, risk = st.columns([1.8, 1])
with activity, st.container(border=True, height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Transaction activity", width="stretch")
        mode = st.segmented_control("Measure", ["Count", "Volume"], default="Count",
                                    label_visibility="collapsed")
    trends = data["trends"]
    if trends:
        st.echarts_chart(build_volume_alert_trend_option(trends, mode == "Volume"),
                         height=252, alt="Transactions on the left axis and alert counts on the right")
        st.caption(f"{trends[0]['bucket']} to {trends[-1]['bucket']}  /  6-hour intervals")
    else:
        st.info("Activity will appear after the first transaction.")

with risk, st.container(border=True, height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Alert risk", width="stretch")
        group = st.segmented_control("Group by", ["Tier", "Score"], default="Tier",
                                     label_visibility="collapsed")
    if not alerts:
        st.caption("No alerts recorded.")
    elif group == "Score":
        st.echarts_chart(build_risk_distribution_option(data["risk_distribution"]),
                         height=265, alt="Alert counts by risk score range")
    else:
        levels = data["risk_level_breakdown"]
        st.echarts_chart(severity_chart(levels), height=255, alt=f"Alert counts by tier {levels}")
        st.caption(f"{levels.get('CRITICAL', 0)} critical and {levels.get('HIGH', 0)} high-risk alerts")

with st.container(border=True):
    st.subheader("Flagged accounts")
    rows = data["top_risk_accounts"]
    if rows:
        st.caption("Select an account to explore its transfers.")
        selected = st.dataframe(
            pd.DataFrame(rows), hide_index=True, on_select="rerun", selection_mode="single-row",
            alt="Flagged accounts ranked by risk",
            column_config={
                "account_id": "Account", "alert_count": "Alerts",
                "max_risk_score": st.column_config.ProgressColumn(
                    "Peak risk", min_value=0.0, max_value=1.0, format="percent"),
                "total_flagged_amount": st.column_config.NumberColumn("Flagged amount", format="dollar"),
            },
        )
        if selected.selection.rows:
            st.session_state.explorer_account_id = rows[selected.selection.rows[0]]["account_id"]
            st.switch_page("app_pages/graph_explorer.py")
    else:
        st.caption("No flagged accounts yet.")

with st.expander("Queue status and network totals"):
    st.write(f"{data['graph_nodes']:,} accounts and {data['graph_edges']:,} connections")
    st.table({k.replace("_", " ").title(): v for k, v in data["status_breakdown"].items()},
             border="horizontal", alt="Alerts by review status")

st.warning("Review the evidence before making a decision. A risk score alone cannot establish fraud.",
           icon=":material/policy:")
