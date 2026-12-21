# Live Crypto Market Real-Time Data Analysis

A real-time cryptocurrency market monitoring and volatility-prediction pipeline built with Python, `yfinance`, `scikit-learn`, Plotly, and Streamlit. The application ingests live 5-minute market bars, computes 19 technical and volatility features, predicts upcoming 30-minute volatility regimes, flags Z-score return anomalies, and tracks end-to-end pipeline latency.

**Live Demo:** [crypto-realtime-analysis-d5ikhztocyjl7xzh8whxgy.streamlit.app](https://crypto-realtime-analysis-d5ikhztocyjl7xzh8whxgy.streamlit.app)

---

## Features

- **Live Market Data:** Fetches intraday 5-minute OHLCV data for 24/7 crypto tickers (`BTC-USD`, `ETH-USD`, `SOL-USD`, `DOGE-USD`) via `yfinance`.
- **Feature Engineering (19 Features):** Multi-horizon returns, rolling realized volatility (`3`, `6`, `12`, `24` windows), volatility ratio, high-low range, ATR (`6`, `14`), moving average divergence (`SMA 5` vs `SMA 15`), Bollinger Band width, volume spike ratio, RSI (`14`), and cyclical time-of-day encodings (`hour_sin`, `hour_cos`).
- **Volatility Regime Prediction:** Uses a regularized `HistGradientBoostingClassifier` trained on 60 days of 5-minute `BTC-USD` data (17,126 samples) to predict whether the next 30 minutes (6 candles) will enter a **HIGH VOL** or **CALM** regime.
- **Real-Time Anomaly Detection:** Flags sudden price movements using a rolling 50-bar Z-score on 1-step returns (`|Z| > 2.5`).
- **Interactive Dashboard & Latency Tracking:** Displays live price, prediction confidence, anomaly status, moving averages chart, and end-to-end pipeline latency (in ms).
- **Stress-Testing Controls (Module 6):** Includes a ticker switcher for out-of-distribution testing (`DOGE-USD`) and a Gaussian noise injection slider (`0%–5%`) to observe prediction stability and false-alert sensitivity.

---

## Model Evolution & Evaluation

Models were evaluated using a strict chronological 80/20 split (no random shuffling) to prevent time-series data leakage:

| Model Version | Target | Train Accuracy | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 5m Direction (Up/Down) | 0.5220 | 0.5176 | 0.5018 | 0.3309 | 0.3988 |
| Random Forest | 15m Direction (Up/Down) | 0.6101 | 0.5092 | 0.4966 | 0.4874 | 0.4920 |
| Random Forest | 15m Volatility Alert | 0.7527 | 0.6508 | 0.6218 | 0.7103 | 0.6631 |
| **HistGradientBoosting** | **30m Volatility Alert** | **0.8380** | **0.6760** | **0.6042** | **0.7480** | **0.6685** |

*Note: Switching from noisy short-term direction prediction to volatility regime prediction substantially improved test accuracy and recall, aligning with volatility clustering in crypto markets.*

---

## Project Structure

```text
crypto-realtime-analysis/
├── 1_data_eda.py                 # Historical data download & EDA plots
├── 3_train_evaluate.py           # Feature engineering, model training & evaluation
├── app.py                        # Live Streamlit dashboard & stress-test controls
├── model.pkl                     # Trained HistGradientBoosting model & feature list
├── module1_eda.png               # Generated EDA visualization
├── module4_confusion_matrix.png  # Generated confusion matrix plot
├── requirements.txt              # Python dependencies
└── .gitignore
