"""Apache ECharts chart option builders for the FraudGraph operational dashboard."""

from typing import Any, Dict, List, Optional
import pandas as pd


def build_volume_alert_trend_option(trends, volume=False):
    """Compare activity with alerts for each recorded six-hour interval."""
    df = pd.DataFrame(trends)
    metric = "Volume ($)" if volume else "Transactions"
    df = df.rename(columns={
        "bucket": "Time", "tx_count": "Transactions",
        "tx_volume": "Volume ($)", "alert_count": "Alerts",
    })
    df["Time"] = pd.to_datetime(df["Time"]).dt.strftime("%b %d, %H:%M")
    return {
        "color": ["#9081FF", "#24B8AC"],
        "tooltip": {"trigger": "axis", "confine": True},
        "legend": {"left": 0, "icon": "circle", "itemWidth": 10},
        "grid": {"left": 48, "right": 32, "top": 48, "bottom": 38},
        "dataset": {"source": df[["Time", metric, "Alerts"]]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": [
            {"type": "value", "splitNumber": 4},
            {"type": "value", "minInterval": 1, "splitLine": {"show": False}},
        ],
        "dataZoom": [{"type": "inside", "zoomOnMouseWheel": "ctrl"}],
        "series": [
            {
                "name": metric, "type": "line", "smooth": 0.22,
                "showSymbol": len(df) < 8, "lineStyle": {"width": 3},
                "areaStyle": {"opacity": 0.18},
                "encode": {"x": "Time", "y": metric},
            },
            {
                "name": "Alerts", "type": "bar", "yAxisIndex": 1,
                "barMaxWidth": 12, "itemStyle": {"borderRadius": [4, 4, 0, 0]},
                "encode": {"x": "Time", "y": "Alerts"},
            },
        ],
    }


def severity_chart(counts):
    levels = ["Critical", "High", "Medium", "Low"]
    values = [counts.get(level.upper(), 0) for level in levels]
    return {
        "color": ["#F96D85", "#FFAE62", "#9C89FA", "#24B8AC"],
        "tooltip": {"trigger": "item", "formatter": "{b}  {c} ({d}%)"},
        "title": {"text": f"{sum(values):,}", "subtext": "Alerts", "left": "center",
                  "top": "30%", "textStyle": {"fontSize": 26}},
        "legend": {"bottom": 0, "icon": "circle", "itemWidth": 10},
        "dataset": {"source": pd.DataFrame({"Tier": levels, "Alerts": values})},
        "series": [{
            "type": "pie", "radius": ["54%", "73%"], "center": ["50%", "41%"],
            "label": {"show": False}, "padAngle": 2, "itemStyle": {"borderRadius": 5},
            "encode": {"itemName": "Tier", "value": "Alerts"},
        }],
    }


def build_risk_distribution_option(risk_bins: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Bar chart showing risk score distribution across probability buckets."""
    df = pd.DataFrame(risk_bins)
    if df.empty:
        df = pd.DataFrame({"range_label": ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"], "count": [0]*5})

    df = df.rename(columns={"range_label": "Score range", "count": "Alert count"})

    return {
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 45, "right": 20, "top": 24, "bottom": 36},
        "dataset": {"source": df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "minInterval": 1},
        "series": [
            {
                "name": "Alerts",
                "type": "bar",
                "barMaxWidth": 44,
                "itemStyle": {"borderRadius": [6, 6, 0, 0]},
                "label": {"show": True, "position": "top"},
                "encode": {"x": "Score range", "y": "Alert count"},
            }
        ],
    }


def build_model_comparison_option(summary_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Grouped bar chart comparing PR-AUC, ROC-AUC, Precision, Recall, and Precision@5%."""
    df = pd.DataFrame(summary_rows)
    return {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0},
        "grid": {"left": 45, "right": 20, "top": 42, "bottom": 36},
        "dataset": {"source": df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1.05},
        "series": [
            {"name": "PR-AUC", "type": "bar", "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "encode": {"x": "Model", "y": "PR-AUC"}},
            {"name": "ROC-AUC", "type": "bar", "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "encode": {"x": "Model", "y": "ROC-AUC"}},
            {"name": "Precision", "type": "bar", "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "encode": {"x": "Model", "y": "Precision"}},
            {"name": "Recall", "type": "bar", "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "encode": {"x": "Model", "y": "Recall"}},
            {"name": "Prec@5% Cap", "type": "bar", "itemStyle": {"borderRadius": [4, 4, 0, 0]}, "encode": {"x": "Model", "y": "Prec@5% Cap"}},
        ],
    }


def build_risk_gauge_option(score: float, risk_level: str) -> Dict[str, Any]:
    """Gauge chart for single transaction real-time risk scoring."""
    pct = round(float(score) * 100.0, 1)
    return {
        "series": [
            {
                "type": "gauge",
                "startAngle": 200,
                "endAngle": -20,
                "min": 0,
                "max": 100,
                "splitNumber": 5,
                "axisLine": {
                    "lineStyle": {
                        "width": 16,
                        "color": [
                            [0.35, "#10B981"],
                            [0.60, "#F59E0B"],
                            [0.80, "#F97316"],
                            [1.00, "#EF4444"],
                        ],
                    }
                },
                "pointer": {"length": "58%", "width": 5},
                "axisTick": {"distance": -16, "length": 5},
                "splitLine": {"distance": -16, "length": 14},
                "axisLabel": {"distance": 22, "fontSize": 11},
                "detail": {
                    "valueAnimation": True,
                    "formatter": f"{{value}}%\n{risk_level}",
                    "fontSize": 20,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "55%"],
                },
                "data": [{"value": pct, "name": "Risk score"}],
                "title": {"offsetCenter": [0, "82%"], "fontSize": 12},
            }
        ]
    }


def build_feature_attribution_option(drivers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Horizontal bar chart of top risk-driving features."""
    df = pd.DataFrame(drivers)
    if df.empty:
        return {}
    df = df.sort_values(by="contribution", ascending=True)
    return {
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 180, "right": 30, "top": 12, "bottom": 28},
        "dataset": {"source": df},
        "xAxis": {"type": "value", "name": "Attribution"},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "barMaxWidth": 22,
                "itemStyle": {"borderRadius": [0, 4, 4, 0]},
                "encode": {"x": "contribution", "y": "feature"},
            }
        ],
    }


def build_network_graph_option(
    subgraph: Dict[str, Any],
    layout: str = "force",
    selectable: bool = False,
) -> Dict[str, Any]:
    """Interactive Apache ECharts directed transaction network graph."""
    raw_nodes = subgraph.get("nodes", [])
    raw_edges = subgraph.get("edges", [])
    center = subgraph.get("center", "")
    target = subgraph.get("target", "")

    categories = [
        {"name": "Sender / Focus", "itemStyle": {"color": "#EF4444"}},
        {"name": "Receiver", "itemStyle": {"color": "#F59E0B"}},
        {"name": "Counterparty", "itemStyle": {"color": "#3B82F6"}},
    ]

    nodes_data = []
    for n in raw_nodes:
        nid = str(n["id"])
        in_deg = int(n.get("in_degree", 0))
        out_deg = int(n.get("out_degree", 0))
        deg = in_deg + out_deg

        if nid == center:
            cat = 0
            size = 38
        elif nid == target:
            cat = 1
            size = 34
        else:
            cat = 2
            size = max(18, min(30, 16 + deg * 2))

        nodes_data.append({
            "name": nid,
            "category": cat,
            "symbolSize": size,
            "value": f"In: {in_deg} | Out: {out_deg}",
            "label": {"show": nid in (center, target) or len(raw_nodes) <= 20},
        })

    # Aggregate parallel edges between the same (source, target) for crisp visual links
    edge_agg: Dict[tuple, Dict[str, Any]] = {}
    for e in raw_edges:
        pair = (str(e["source"]), str(e["target"]))
        amt = float(e.get("amount", 0.0))
        ch = str(e.get("channel", "mobile"))
        if pair not in edge_agg:
            edge_agg[pair] = {"count": 0, "total_amt": 0.0, "channels": set()}
        edge_agg[pair]["count"] += 1
        edge_agg[pair]["total_amt"] += amt
        edge_agg[pair]["channels"].add(ch)

    links_data = []
    for (src, dst), info in edge_agg.items():
        is_primary = (src == center and dst == target)
        links_data.append({
            "source": src,
            "target": dst,
            "value": f"${info['total_amt']:,.2f} ({info['count']} tx via {', '.join(sorted(info['channels']))})",
            "lineStyle": {
                "width": 3.5 if is_primary else min(3.0, 1.0 + 0.4 * info["count"]),
                "curveness": 0.16,
                "opacity": 0.95 if is_primary else 0.65,
            },
        })

    series_cfg: Dict[str, Any] = {
        "type": "graph",
        "layout": "circular" if layout == "circular" else "force",
        "roam": True,
        "draggable": True,
        "categories": categories,
        "data": nodes_data,
        "links": links_data,
        "edgeSymbol": ["none", "arrow"],
        "edgeSymbolSize": [4, 9],
        "emphasis": {"focus": "adjacency", "lineStyle": {"width": 4}},
        "label": {"position": "right", "fontSize": 11},
        "force": {
            "repulsion": 260,
            "edgeLength": [70, 140],
            "gravity": 0.08,
        },
        "circular": {"rotateLabel": True},
    }
    if selectable:
        series_cfg["selectedMode"] = "single"

    return {
        "tooltip": {"trigger": "item", "formatter": "{b}<br/>{c}"},
        "legend": [{"data": [c["name"] for c in categories], "top": 0}],
        "series": [series_cfg],
    }
