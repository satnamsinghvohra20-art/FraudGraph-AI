import streamlit as st
from pathlib import Path
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from fraudgraph.engine import MAX_BYTES, read_transactions, score_transactions, network_summary, build_graph

st.set_page_config(page_title="FraudGraph AI MVP", page_icon="🕸️", layout="wide")
st.title("🕸️ FraudGraph AI")
st.caption("Transaction-risk and network intelligence | Decision support only — alerts are not proof of fraud.")

sample = Path(__file__).resolve().parent / "data/sample/transactions.csv"
upload = st.sidebar.file_uploader("Upload transaction CSV", type=["csv"])
try:
    if upload is not None and upload.size > MAX_BYTES:
        raise ValueError("File exceeds 10 MiB limit")
    if upload is None:
        with sample.open("rb") as stream:
            df = read_transactions(stream)
    else:
        df = read_transactions(upload)
    scored = score_transactions(df)
    summary = network_summary(df)
except Exception as exc:
    st.error(f"Could not analyse data: {exc}")
    st.stop()

st.sidebar.info("Dataset mode: Uploaded CSV" if upload else "Dataset mode: Synthetic demo data")
a, b, c, d = st.columns(4)
a.metric("Transactions", len(df))
b.metric("Accounts", summary["accounts"])
c.metric("Network groups", summary["connected_groups"])
d.metric("High-risk alerts", int((scored.risk_level == "HIGH").sum()))

st.subheader("Risk distribution")
st.plotly_chart(px.histogram(scored, x="risk_level", category_orders={"risk_level": ["LOW", "MEDIUM", "HIGH"]}), use_container_width=True)
st.subheader("Transaction alerts")
st.dataframe(scored, use_container_width=True, hide_index=True)
st.download_button("Download scored alerts", scored.to_csv(index=False), "fraudgraph_alerts.csv", "text/csv")

st.subheader("Account network (top 100 edges)")
full_graph = build_graph(df)
top_edges = sorted(full_graph.edges(data=True), key=lambda e: e[2]["amount"], reverse=True)[:100]
graph = full_graph.edge_subgraph([(u, v) for u, v, _ in top_edges])
positions = nx.spring_layout(graph, seed=42)
edges = graph.edges(data=True)
edge_x, edge_y = [], []
for u, v, _ in edges:
    x0, y0 = positions[u]
    x1, y1 = positions[v]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]
fig = go.Figure(data=[
    go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1), hoverinfo="none"),
    go.Scatter(x=[positions[n][0] for n in graph], y=[positions[n][1] for n in graph], mode="markers+text", text=list(graph.nodes), textposition="top center", marker=dict(size=12), hoverinfo="text")
])
fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=520)
st.plotly_chart(fig, use_container_width=True)
st.warning("The baseline uses unsupervised anomaly detection. Scores are relative anomaly indicators, not calibrated fraud probabilities. Validate against labelled, time-separated data before operational use.")
