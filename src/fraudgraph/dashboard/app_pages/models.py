"""Model evaluation lab: benchmark metrics, validation threshold comparison, and model governance."""

from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from fraudgraph.dashboard.utils.api_client import fetch_models, render_backend_offline_notice
from fraudgraph.dashboard.utils.charts import build_model_comparison_option

models_data = fetch_models()
if models_data is None:
    render_backend_offline_notice()
    st.stop()

m_list: List[Dict[str, Any]] = models_data.get("models", [])
if not m_list:
    st.warning("No trained models found. Run `.\\.venv\\Scripts\\python.exe -m fraudgraph.models.pipeline` first.", icon=":material/warning:")
    st.stop()

summary_rows = []
confusion_rows = []
for m in m_list:
    met = m.get("metrics", {})
    summary_rows.append({
        "Model": m["name"],
        "Active": "Active" if m.get("is_active") else "Standby",
        "Threshold": float(met.get("threshold", m.get("threshold", 0.5))),
        "Precision": float(met.get("precision", 0.0)),
        "Recall": float(met.get("recall", 0.0)),
        "F1": float(met.get("f1", 0.0)),
        "PR-AUC": float(met.get("pr_auc", 0.0)),
        "ROC-AUC": float(met.get("roc_auc", 0.0)),
        "FPR": float(met.get("fpr", 0.0)),
        "Prec@5% Cap": float(met.get("precision_at_capacity", 0.0)),
        "Recall@5% Cap": float(met.get("recall_at_capacity", 0.0)),
    })
    confusion_rows.append({
        "Model": m["name"],
        "True Positives (TP)": int(met.get("tp", 0)),
        "False Positives (FP)": int(met.get("fp", 0)),
        "True Negatives (TN)": int(met.get("tn", 0)),
        "False Negatives (FN)": int(met.get("fn", 0)),
    })

by_name = {row["Model"]: row for row in summary_rows}
active = next((r["Model"] for r in summary_rows if r["Active"] == "Active"), None)
with st.container(border=True):
    st.subheader("Model details")
    chosen = st.segmented_control(
        "Select model", list(by_name), default=active or summary_rows[0]["Model"],
        label_visibility="collapsed",
    )
    row = by_name[chosen or active or summary_rows[0]["Model"]]
    st.caption(f"{row['Active']}  /  Validation threshold {row['Threshold']:.3f}")
    with st.grid(4, min_column_width=155):
        for key, label in [("Precision", "Precision"), ("Recall", "Recall"),
                           ("FPR", "False positive rate"), ("Recall@5% Cap", "Recall at 5% capacity")]:
            st.metric(label, f"{row[key]:.1%}", border=True)

with st.container(border=True):
    st.subheader("Model comparison", icon=":material/bar_chart:")
    st.caption("Scores on the most recent 15% of transactions. Higher values indicate better performance.")
    st.echarts_chart(
        build_model_comparison_option(summary_rows),
        height=360,
        alt="Grouped bar chart comparing PR-AUC, ROC-AUC, Precision, Recall, and Precision at 5% capacity across models",
    )

with st.container(border=True):
    st.subheader("All test metrics", icon=":material/table_chart:")
    bench_df = pd.DataFrame(summary_rows)
    st.dataframe(
        bench_df,
        hide_index=True,
        alt="Detailed evaluation metrics for each trained fraud detection model on the holdout test split",
        column_config={
            "Model": st.column_config.TextColumn("Model architecture", pinned=True),
            "Active": st.column_config.TextColumn("Serving state"),
            "Threshold": st.column_config.NumberColumn("Val threshold", format="%.3f"),
            "Precision": st.column_config.ProgressColumn("Precision", min_value=0.0, max_value=1.0, format="%.3f"),
            "Recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.3f"),
            "F1": st.column_config.NumberColumn("F1", format="%.3f"),
            "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.3f"),
            "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0.0, max_value=1.0, format="%.3f"),
            "FPR": st.column_config.NumberColumn("FPR", format="%.4f"),
            "Prec@5% Cap": st.column_config.NumberColumn("Prec@5% cap", format="%.4f"),
            "Recall@5% Cap": st.column_config.NumberColumn("Recall@5% cap", format="%.4f"),
        },
    )

with st.expander("Error counts and evaluation method", icon=":material/fact_check:"):
    st.dataframe(
        pd.DataFrame(confusion_rows),
        hide_index=True,
        alt="Confusion matrix counts on the chronological holdout test split",
    )
    st.caption(
        "Evaluation protocol: 70% earliest transactions for training, 15% middle split for validation-only "
        "threshold tuning, and 15% latest transactions for holdout testing. Positive class weighting addresses "
        "class imbalance. All fraud labels in the default demo are synthetic."
    )
