import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Live Crypto Analysis System", layout="wide")
st.title("Live Crypto Market Real-Time Data Analysis")


@st.cache_resource
def load_bundle():
    return joblib.load("model.pkl")


bundle = load_bundle()
model = bundle["model"]
features = bundle["features"]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    # Returns & absolute move size
    d["return_1"] = d["Close"].pct_change(1)
    d["abs_ret_1"] = d["return_1"].abs()
    d["return_3"] = d["Close"].pct_change(3)
    d["return_6"] = d["Close"].pct_change(6)
    d["return_12"] = d["Close"].pct_change(12)

    # Multi-window realized volatility
    d["vol_3"] = d["abs_ret_1"].rolling(3).mean()
    d["vol_6"] = d["abs_ret_1"].rolling(6).mean()
    d["vol_12"] = d["abs_ret_1"].rolling(12).mean()
    d["vol_24"] = d["abs_ret_1"].rolling(24).mean()
    d["vol_ratio_6_24"] = d["vol_6"] / (d["vol_24"] + 1e-9)

    # High-Low range & ATR (14)
    d["hl_range"] = (d["High"] - d["Low"]) / (d["Close"] + 1e-9)
    d["atr_6"] = d["hl_range"].rolling(6).mean()
    d["atr_14"] = d["hl_range"].rolling(14).mean()

    # Moving averages & Bollinger width
    sma_5 = d["Close"].rolling(5).mean()
    sma_15 = d["Close"].rolling(15).mean()
    std_20 = d["Close"].rolling(20).std()
    sma_20 = d["Close"].rolling(20).mean()
    d["sma_5"] = sma_5
    d["sma_15"] = sma_15
    d["ma_diff_5_15"] = (sma_5 - sma_15) / (sma_15 + 1e-9)
    d["bb_width"] = (4 * std_20) / (sma_20 + 1e-9)

    # Volume spikes
    d["vol_spike"] = d["Volume"] / (d["Volume"].rolling(15).mean() + 1e-9)

    # RSI (14)
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    d["rsi_14"] = 100 - (100 / (1 + rs))

    # Time-of-day (cyclical)
    hour = d.index.hour
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return d


# Sidebar controls (Module 5 & Module 6 experiments)
st.sidebar.header("Controls & Module 6 Experiments")
ticker = st.sidebar.selectbox(
    "Select Ticker (Crypto 24/7)",
    ["BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD"]
)
noise_level = st.sidebar.slider("Inject Gaussian Noise (%)", 0.0, 5.0, 0.0, 0.5)
refresh_sec = st.sidebar.slider("Refresh Interval (sec)", 5, 30, 10)

placeholder = st.empty()
iteration = 0

while True:
    t0 = time.perf_counter()
    df = yf.download(ticker, period="3d", interval="5m", multi_level_index=False, progress=False)
    df = df.dropna()

    # Module 6: Inject synthetic noise condition if slider > 0
    if noise_level > 0:
        noise = np.random.normal(0, noise_level / 100.0, size=len(df))
        df["Close"] = df["Close"] * (1 + noise)

    df = add_features(df)
    latest = df.dropna().iloc[-1:]

    pred = int(model.predict(latest[features])[0])
    prob = float(model.predict_proba(latest[features])[0][pred])
    latency_ms = (time.perf_counter() - t0) * 1000

    # Anomaly check (Z-score on 1-step return)
    mean_r = df["return_1"].tail(50).mean()
    std_r = df["return_1"].tail(50).std() + 1e-9
    z_score = float((latest["return_1"].values[0] - mean_r) / std_r)
    is_anomaly = abs(z_score) > 2.5

    with placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{ticker} Price", f"${latest['Close'].values[0]:,.2f}")
        c2.metric(
            "Next 30m Volatility",
            "HIGH VOL ⚡" if pred == 1 else "CALM 🟢",
            f"{prob * 100:.1f}% conf"
        )
        c3.metric("Anomaly Status", "ALERT 🚨" if is_anomaly else "Normal ✅", f"Z={z_score:.2f}")
        c4.metric("Pipeline Latency", f"{latency_ms:.0f} ms")

        fig = go.Figure()
        tail = df.tail(60)
        fig.add_trace(go.Scatter(x=tail.index, y=tail["Close"], mode="lines", name="Close"))
        fig.add_trace(go.Scatter(x=tail.index, y=tail["sma_5"], mode="lines", name="SMA 5"))
        fig.add_trace(go.Scatter(x=tail.index, y=tail["sma_15"], mode="lines", name="SMA 15"))
        fig.update_layout(title=f"{ticker} Live Price & Moving Averages", height=420)
        st.plotly_chart(fig, use_container_width=True, key=f"price_chart_{iteration}")

    iteration += 1
    time.sleep(refresh_sec)