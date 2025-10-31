"""Data loading and feature engineering.

Provides utilities to fetch price data (via yfinance or CSV), compute features
(momentum, volatility, RSI), and prepare train/test splits and normalized states.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from .features import momentum, volatility, rsi, zscore_fit, zscore_apply

try:
    import yfinance as yf
except Exception:
    yf = None

DEFAULT_FEATURES = ["momentum", "volatility", "rsi"]

def load_prices(
    symbol: str = "GLD",
    start: str = "2006-01-01",
    end: str = None,
    source: str = "yfinance",
    csv_path: str | None = None,
) -> pd.DataFrame:
    """Load daily prices for `symbol` between `start` and `end`.
    Returns a DataFrame with columns: [Date(index), Close, Return].
    If `source` == 'csv', reads from `csv_path` (must contain 'Date' and 'Close').
    """
    end = end or datetime.utcnow().strftime("%Y-%m-%d")
    if source == "csv" and csv_path:
        df = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date")
        df = df.set_index("Date")
        df = df[["Close"]].copy()
    else:
        if yf is None:
            raise RuntimeError("yfinance not available; install or provide csv_path.")
        df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError("Downloaded price dataframe is empty.")
        df = df[["Close"]].copy()

    df["Return"] = np.log(df["Close"]).diff().fillna(0.0)
    return df

def make_features(
    prices: pd.DataFrame,
    momentum_window: int = 20,
    vol_window: int = 20,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Compute feature columns: momentum, volatility, rsi."""
    out = prices.copy()
    out["momentum"] = momentum(out["Close"], window=momentum_window)
    out["volatility"] = volatility(out["Return"], window=vol_window)
    out["rsi"] = rsi(out["Close"], period=rsi_period)
    return out.dropna().copy()

def split_train_test(df: pd.DataFrame, split_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe at `split_date` (YYYY-MM-DD). Train: < split_date; Test: >= split_date."""
    train = df.loc[df.index < split_date].copy()
    test = df.loc[df.index >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("Split produced empty train or test. Adjust your split_date.")
    return train, test

def normalize_train_test(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str] = None):
    """Z-score normalize `feature_cols` using stats fit on train; apply to both train/test.
    Returns (train_norm, test_norm, stats_dict).
    """
    feature_cols = feature_cols or DEFAULT_FEATURES
    stats = zscore_fit(train, feature_cols)
    train_n = zscore_apply(train, feature_cols, stats)
    test_n = zscore_apply(test, feature_cols, stats)
    return train_n, test_n, stats