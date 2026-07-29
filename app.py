from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ["tcn", "lstm", "arima", "naive"]

st.set_page_config(page_title="Sensor Telemetry Forecasting", layout="wide")
st.title("Sensor Telemetry Forecasting")
st.caption("Forecasting appliance energy telemetry 60 minutes ahead — classical baselines vs deep learning.")

metrics_path = RESULTS / "metrics.csv"
if not metrics_path.exists():
    st.warning("Run `python scripts/run_all.py` first to generate results.")
    st.stop()

metrics = pd.read_csv(metrics_path).sort_values("rmse").reset_index(drop=True)


@st.cache_data
def load_pred(name: str):
    data = np.load(RESULTS / f"pred_{name}.npz")
    return data["actual"], data["pred"]


left, right = st.columns([2, 1])

with right:
    st.subheader("Leaderboard")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    best = metrics.iloc[0]["model"]
    st.metric("Best model", best.upper(), f"{metrics.iloc[0]['rmse']:.1f} Wh RMSE")
    st.caption("Naive persistence is the honesty anchor. Deep models beat ARIMA only marginally.")

with left:
    model = st.selectbox("Model", MODELS, index=MODELS.index(metrics.iloc[0]["model"]))
    actual, pred = load_pred(model)
    n = len(actual)
    size = st.slider("Window size (steps)", 100, min(600, n), 300, step=50)
    start = st.slider("Start step", 0, max(0, n - size), 0, step=10)
    a = actual[start:start + size]
    p = pred[start:start + size]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(a, label="actual", color="#333333", linewidth=1.2)
    ax.plot(p, label=f"{model} forecast", color="#C44E52", linewidth=1.2, alpha=0.85)
    ax.set_xlabel("test step (10-min intervals)")
    ax.set_ylabel("Appliances (Wh)")
    ax.legend()
    st.pyplot(fig)

    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    mae = float(np.mean(np.abs(a - p)))
    c1, c2 = st.columns(2)
    c1.metric("RMSE (this window)", f"{rmse:.1f} Wh")
    c2.metric("MAE (this window)", f"{mae:.1f} Wh")

st.divider()
st.subheader("RMSE across all models")
st.image(str(RESULTS / "rmse_comparison.png"))
