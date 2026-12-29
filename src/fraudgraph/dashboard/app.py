"""Shared navigation and service status for the investigation workspace."""

from pathlib import Path

import streamlit as st

from fraudgraph.dashboard.utils.api_client import clear_data_caches, fetch_health, fetch_models

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FraudGraph", page_icon=":material/hub:", layout="wide")
st.session_state.setdefault("explorer_account_id", None)


def page(name, title, icon):
    return st.Page(
        ROOT / "app_pages" / f"{name}.py",
        title=title,
        icon=f":material/{icon}:",
        url_path=name.replace("_", "-"),
    )


groups = {
    "Workspace": [
        page("overview", "Overview", "space_dashboard"),
        page("triage", "Alert queue", "notifications_active"),
        page("graph_explorer", "Graph explorer", "hub"),
    ],
    "Testing": [
        page("streaming", "Simulator", "tune"),
        page("models", "Model performance", "query_stats"),
    ],
}
current = st.navigation(groups, position="hidden")


def refresh():
    fetch_health.clear()
    fetch_models.clear()
    clear_data_caches()


with st.sidebar:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.image("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">
        <rect width="40" height="40" rx="12" fill="#6956df"/>
        <path d="M10 23L19 10L30 18L21 30Z M10 23L30 18" stroke="white"
        stroke-width="2" fill="none"/>
        <g fill="white"><circle cx="10" cy="23" r="3.5"/><circle cx="19" cy="10" r="3.5"/>
        <circle cx="21" cy="30" r="3.5"/></g><circle fill="#66ffe2" cx="30" cy="18" r="4"/>
        </svg>""", width=38, alt="")
        st.header("FraudGraph", anchor=False)
    for group, links in groups.items():
        st.space("small")
        st.caption(group.upper())
        for link in links:
            st.page_link(link, width="stretch")
    st.divider()
    health = fetch_health()
    if health:
        st.badge("API connected", icon=":material/check_circle:", color="green")
        st.caption(f"Active model  **{health.get('active_model', 'Unknown').upper()}**")
    else:
        st.badge("API offline", icon=":material/cloud_off:", color="red")

with st.container(horizontal=True, vertical_alignment="center"):
    st.title(current.title, anchor=False, width="stretch")
    st.button("Refresh", icon=":material/refresh:", on_click=refresh)
    if current.title == "Overview" and st.button(
        "Review alerts", icon=":material/arrow_forward:", type="primary"
    ):
        st.switch_page(groups["Workspace"][1])

current.run()
