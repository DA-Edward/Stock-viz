"""
Real‑Time Stock Signal Dashboard
================================

This Streamlit application creates a simple dashboard that tracks a stock’s
price in real time, computes the relative strength index (RSI), and
evaluates short‑term momentum.  A gauge chart is used to visualise
overbought/oversold conditions and the app emits a BUY/SELL/WAIT
recommendation based on the current RSI and momentum readings.  A
portfolio tracker is included as an optional feature so users can
upload a CSV file containing the symbols they own, the quantity
purchased, and the purchase price.  The application is designed to run
with ``streamlit run app.py`` and will refresh itself every 10 seconds.

Because outbound network requests are disabled in this environment the
app attempts to import ``yfinance``; if it is unavailable or fails to
download data the application falls back to a simulated price stream.
The RSI is calculated manually from price history using the standard
formula.  Traditional RSI thresholds of 30 for oversold and 70 for
overbought are used【445062316280409†L300-L306】【77640224128518†L370-L392】.  Momentum is
computed as the percentage change over the last five minutes, where
negative momentum indicates bearish conditions【259853832728045†L204-L217】.
"""

from __future__ import annotations

import datetime as _dt
import math
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _try_download(symbol: str, period: str = "1d", interval: str = "1m") -> pd.DataFrame:
    """
    Attempt to download historical intraday data for a given symbol using yfinance.

    If yfinance is not installed or the call fails for any reason (for example,
    because outbound network access is disabled), an empty DataFrame is returned.

    Parameters
    ----------
    symbol : str
        The ticker symbol (e.g. 'AAPL').
    period : str, optional
        The lookback period for yfinance (e.g. '1d' for one day), by default '1d'.
    interval : str, optional
        The sampling interval for yfinance (e.g. '1m' for one minute), by default '1m'.

    Returns
    -------
    pandas.DataFrame
        A DataFrame indexed by datetime with a 'Close' column if successful, otherwise
        an empty DataFrame.
    """
    try:
        import yfinance as yf  # type: ignore

        data = yf.download(symbol, period=period, interval=interval, progress=False)
        # some versions of yfinance may return None on failure
        if data is None or data.empty:
            return pd.DataFrame()
        return data
    except Exception:
        # yfinance isn't installed or network call failed
        return pd.DataFrame()


def _compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Compute the relative strength index (RSI) for a series of prices.

    The RSI is calculated using the classic formula proposed by J. Welles
    Wilder Jr. The function uses simple moving averages for gains and
    losses over a given window.  Values range between 0 and 100;
    readings above 70 indicate an overbought condition and readings
    below 30 indicate an oversold condition【77640224128518†L370-L392】.

    Parameters
    ----------
    prices : pandas.Series
        Series of prices indexed by datetime.
    window : int, optional
        Lookback period for RSI calculation, by default 14.

    Returns
    -------
    pandas.Series
        The RSI values indexed the same as ``prices``.  The first
        ``window`` elements will be NaN.
    """
    # price differences between consecutive periods
    delta = prices.diff()
    # positive gains (down movements replaced with 0)
    up = delta.clip(lower=0)
    # negative losses (up movements replaced with 0 and sign reversed)
    down = -delta.clip(upper=0)
    # calculate rolling means of gains and losses
    roll_up = up.rolling(window).mean()
    roll_down = down.rolling(window).mean()
    # avoid division by zero
    rs = roll_up / roll_down
    # compute RSI; multiply by 100 to express as percentage
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _simulate_price_history(start_price: float, periods: int, step_seconds: int) -> pd.DataFrame:
    """
    Generate a simulated price history using a geometric random walk.

    In situations where real‑time data cannot be fetched (e.g. offline
    environments), this helper creates a DataFrame of prices sampled
    every ``step_seconds`` seconds.  The price evolves via a lognormal
    random walk with a small drift and volatility component.

    Parameters
    ----------
    start_price : float
        Initial price for the series.
    periods : int
        Number of time points to simulate.
    step_seconds : int
        Number of seconds between each simulated price.

    Returns
    -------
    pandas.DataFrame
        DataFrame with 'timestamp' and 'price' columns.
    """
    now = _dt.datetime.now()
    times = [now - _dt.timedelta(seconds=step_seconds * i) for i in range(periods)][::-1]
    prices = [start_price]
    # choose drift and volatility for simulation; values produce mild movement
    drift = 0.0001  # average return per step
    volatility = 0.0015  # standard deviation of returns per step
    for _ in range(1, periods):
        # generate random return
        rnd = np.random.normal(drift, volatility)
        prices.append(prices[-1] * math.exp(rnd))
    return pd.DataFrame({"timestamp": times, "price": prices}).set_index("timestamp")


def _update_data(symbol: str, history_minutes: int = 30) -> Tuple[pd.DataFrame, bool]:
    """
    Retrieve or simulate intraday price history for a symbol.

    This function attempts to download data via yfinance.  If the call
    succeeds, the closing prices are resampled to 10‑second intervals
    by forward filling missing values.  When yfinance is not available
    or returns no data, a simulated price history of ``history_minutes``
    minutes is produced instead.  A boolean flag indicates whether the
    data is simulated or real.

    Parameters
    ----------
    symbol : str
        Stock ticker symbol.
    history_minutes : int, optional
        Number of minutes of history to supply when simulating, by default 30.

    Returns
    -------
    (pandas.DataFrame, bool)
        A tuple containing the price history DataFrame and a flag that is
        ``True`` if the data was simulated, ``False`` otherwise.  The
        DataFrame has a datetime index and a 'price' column.
    """
    # try to fetch data via yfinance (1m bars)
    data = _try_download(symbol, period="1d", interval="1m")
    if not data.empty and "Close" in data.columns:
        # convert index to datetime and resample to 10‑second intervals
        df = data[["Close"]].copy().rename(columns={"Close": "price"})
        df = df.resample("10S").ffill()
        # restrict to last ``history_minutes`` minutes for performance
        cutoff = df.index.max() - _dt.timedelta(minutes=history_minutes)
        df = df.loc[df.index >= cutoff]
        return df, False
    # fallback: simulate price
    periods = history_minutes * 60 // 10  # number of 10‑second intervals
    start_price = 100.0  # arbitrary starting price
    df = _simulate_price_history(start_price, periods, step_seconds=10)
    return df, True


def _compute_momentum(prices: pd.Series, window_steps: int) -> float:
    """
    Compute momentum as the percentage change over ``window_steps`` periods.

    Momentum is defined as

    .. math:: \frac{\text{Price}_{t} - \text{Price}_{t - n}}{\text{Price}_{t - n}} \times 100,

    where ``n`` is the number of steps in the past.  If there are not
    enough data points, the function returns ``nan``.  Negative
    momentum indicates bearish conditions while positive values
    indicate bullish momentum【259853832728045†L204-L217】.

    Parameters
    ----------
    prices : pandas.Series
        Series of price values.
    window_steps : int
        Number of periods ago to use for comparison.  For example, if
        prices are sampled every 10 seconds and momentum should reflect
        five minutes, ``window_steps`` should be 30.

    Returns
    -------
    float
        The momentum percentage.
    """
    # If there are not enough observations to look back ``window_steps``
    # periods plus the current period then the momentum cannot be
    # computed.
    if len(prices) <= window_steps:
        return float("nan")
    # ``iloc`` returns a scalar for a Series; convert explicitly to float
    try:
        past_price = float(prices.iloc[-window_steps - 1])
        current_price = float(prices.iloc[-1])
    except Exception:
        # fall back to NaN on unexpected structures
        return float("nan")
    # avoid divide‑by‑zero: if the past price is zero, momentum is undefined
    if past_price == 0:
        return float("nan")
    return (current_price - past_price) / past_price * 100.0


def _determine_signal(rsi: float, momentum: float) -> str:
    """
    Generate a trading recommendation based on RSI and momentum.

    Simple heuristics are applied:

    - If the RSI is below 30 (oversold) and momentum is non‑negative, issue
      a "BUY" recommendation because prices could rebound【445062316280409†L300-L306】【259853832728045†L204-L217】.
    - If the RSI is above 70 (overbought) and momentum is negative, issue
      a "SELL" recommendation because prices could decline【77640224128518†L370-L392】.
    - Otherwise, instruct the user to "WAIT".

    Parameters
    ----------
    rsi : float
        The latest RSI value.
    momentum : float
        Momentum as a percentage.

    Returns
    -------
    str
        One of "BUY", "SELL" or "WAIT".
    """
    # avoid NaN comparisons
    if math.isnan(rsi) or math.isnan(momentum):
        return "WAIT"
    if rsi < 30 and momentum >= 0:
        return "BUY"
    if rsi > 70 and momentum < 0:
        return "SELL"
    return "WAIT"


def main() -> None:
    """
    Entrypoint for the Streamlit application.

    This function builds the user interface, fetches or simulates the
    price history for the selected symbol, computes the RSI and
    momentum indicators, displays a gauge chart, and shows a simple
    recommendation.  It also provides an optional portfolio tracker
    where users can upload a CSV with ``symbol``, ``qty`` and
    ``buy_price`` columns.  The page refreshes itself every 10 seconds
    to update the data.
    """
    st.set_page_config(page_title="Real‑Time Stock Signal Dashboard", layout="wide")
    st.title("📈 Real‑Time Stock Signal Dashboard")

    # Sidebar settings
    st.sidebar.header("Dashboard Settings")
    symbol = st.sidebar.text_input("Stock Symbol", value="AAPL", max_chars=10)
    rsi_period = st.sidebar.number_input("RSI Lookback Period", min_value=5, max_value=60, value=14, step=1)
    history_minutes = st.sidebar.slider("History (minutes)", min_value=5, max_value=120, value=30, step=5)

    # Acquire data (either real via yfinance or simulated)
    history_df, simulated = _update_data(symbol.upper(), history_minutes)
    prices = history_df["price"].copy()

    # Compute indicators
    rsi_series = _compute_rsi(prices, window=int(rsi_period))
    current_rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty else float("nan")
    # momentum over 5 minutes; 5 minutes = 30 * (60/10) => 30 steps if sampling every 10s
    momentum = _compute_momentum(prices, window_steps=(5 * 60 // 10))
    current_price = float(prices.iloc[-1]) if not prices.empty else float("nan")
    signal = _determine_signal(current_rsi, momentum)

    # Top level information display
    info_cols = st.columns(4)
    info_cols[0].metric("Current Price", f"${current_price:,.2f}")
    info_cols[1].metric("RSI", f"{current_rsi:,.2f}")
    # Show momentum as percentage with two decimals
    if math.isnan(momentum):
        momentum_str = "N/A"
    else:
        momentum_str = f"{momentum:,.2f}%"
    info_cols[2].metric("Momentum (5m)", momentum_str)
    info_cols[3].metric("Recommendation", signal)

    # Gauge chart for RSI
    gauge_ranges = [0, 30, 70, 100]
    gauge_colors = ["#88cc44", "#ffd700", "#ff6347"]  # green, yellow, red
    gauge_steps = [
        {"range": [gauge_ranges[i], gauge_ranges[i + 1]], "color": gauge_colors[i]}
        for i in range(len(gauge_colors))
    ]
    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=current_rsi if not math.isnan(current_rsi) else 0,
            title={"text": f"RSI ({int(rsi_period)})"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkgrey"},
                "bar": {"color": "darkblue"},
                "steps": gauge_steps,
                "threshold": {
                    "line": {"color": "blue", "width": 4},
                    "thickness": 0.75,
                    "value": current_rsi if not math.isnan(current_rsi) else 0,
                },
            },
        )
    )
    gauge_fig.update_layout(height=250, margin=dict(l=40, r=40, t=40, b=40))

    # Time series chart combining price and RSI
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices.index, y=prices, name="Price", line=dict(color="#0074D9")))
    fig.add_trace(go.Scatter(x=rsi_series.index, y=rsi_series, name="RSI", yaxis="y2", line=dict(color="#FF4136")))
    fig.update_layout(
        yaxis=dict(title="Price", side="left", showgrid=False),
        yaxis2=dict(title="RSI", overlaying="y", side="right", range=[0, 100], showgrid=False),
        title=f"{symbol.upper()} Price & RSI",
        margin=dict(l=40, r=40, t=30, b=30),
        height=400
    )

    # Layout charts
    chart_col1, chart_col2 = st.columns([1, 1])
    chart_col1.subheader("RSI Gauge")
    chart_col1.plotly_chart(gauge_fig, use_container_width=True)
    chart_col2.subheader("Price & RSI Chart")
    chart_col2.plotly_chart(fig, use_container_width=True)

    # Optional portfolio tracker
    st.markdown("---")
    st.subheader("Portfolio Tracker (Optional)")
    with st.expander("Upload your portfolio CSV (columns: symbol, qty, buy_price)"):
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                portfolio_df = pd.read_csv(uploaded_file)
                # normalise column names
                portfolio_df.columns = [c.lower().strip() for c in portfolio_df.columns]
                required_cols = {"symbol", "qty", "buy_price"}
                if not required_cols.issubset(set(portfolio_df.columns)):
                    st.error("CSV must contain columns: symbol, qty, buy_price")
                else:
                    # ensure numeric types
                    portfolio_df["qty"] = pd.to_numeric(portfolio_df["qty"], errors="coerce")
                    portfolio_df["buy_price"] = pd.to_numeric(portfolio_df["buy_price"], errors="coerce")
                    # fetch or simulate current prices per symbol
                    values = []
                    costs = []
                    current_prices = []
                    for sym, qty, bp in portfolio_df[["symbol", "qty", "buy_price"]].itertuples(index=False):
                        sym = str(sym).upper()
                        # reuse data for main symbol if matches
                        if sym == symbol.upper() and not prices.empty:
                            price_now = float(prices.iloc[-1])
                        else:
                            # try to download intraday price for this symbol
                            df_sym, sim_flag = _update_data(sym, history_minutes=history_minutes)
                            price_now = float(df_sym["price"].iloc[-1]) if not df_sym.empty else math.nan
                        current_prices.append(price_now)
                        values.append(qty * price_now if not math.isnan(price_now) else math.nan)
                        costs.append(qty * bp)
                    portfolio_df["current_price"] = current_prices
                    portfolio_df["current_value"] = values
                    portfolio_df["cost_basis"] = costs
                    portfolio_df["pnl"] = portfolio_df["current_value"] - portfolio_df["cost_basis"]
                    total_value = portfolio_df["current_value"].sum()
                    total_cost = portfolio_df["cost_basis"].sum()
                    total_pnl = portfolio_df["pnl"].sum()
                    st.dataframe(portfolio_df.style.format({
                        "qty": "{:.0f}",
                        "buy_price": "${:,.2f}",
                        "current_price": "${:,.2f}",
                        "current_value": "${:,.2f}",
                        "cost_basis": "${:,.2f}",
                        "pnl": "${:,.2f}"
                    }))
                    st.write(f"**Portfolio Value:** ${total_value:,.2f}")
                    st.write(f"**Total Cost Basis:** ${total_cost:,.2f}")
                    st.write(f"**Total P&L:** ${total_pnl:,.2f}")
            except Exception as e:
                st.error(f"Failed to process file: {e}")

    # Show whether data is simulated or real
    if simulated:
        st.info("Real‑time data could not be fetched; using simulated prices.")

    # Auto refresh every 10 seconds
    # Insert a small script with meta refresh to reload the page; this avoids busy loops
    st.markdown(
        "<meta http-equiv='refresh' content='10'>", unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()