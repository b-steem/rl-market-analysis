"""Feature utilities: momentum, volatility, RSI, and normalization.

The default state vector is (momentum, volatility, rsi). All features should be
precomputed and **normalized** (z-score using train sample) before used by the agent.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def momentum(close: pd.Series, window: int = 20) -> pd.Series:
    """Simple momentum as pct change over `window` days.
    Returns a float series (e.g., 0.05 == +5% over window).
    """
    return close.pct_change(window).fillna(0.0)

def volatility(returns: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of daily returns over `window` days."""
    return returns.rolling(window).std().fillna(returns.std())

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI(14) style indicator in [0, 100].
    Implementation avoids extra dependencies.
    """
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = (roll_up / (roll_down + 1e-12)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out

def zscore_fit(df: pd.DataFrame, cols: list[str]) -> dict:
    """Fit z-score scaler on given columns of df (mean & std)."""
    stats = {}
    for c in cols:
        mu = float(df[c].mean())
        sigma = float(df[c].std() or 1.0)
        if sigma == 0.0:
            sigma = 1.0
        stats[c] = (mu, sigma)
    return stats

def zscore_apply(df: pd.DataFrame, cols: list[str], stats: dict) -> pd.DataFrame:
    """Apply z-score scaling to df[cols] using precomputed stats."""
    out = df.copy()
    for c in cols:
        mu, sigma = stats[c]
        out[c] = (out[c] - mu) / (sigma if sigma != 0 else 1.0)
    return out

def build_state_row(row: pd.Series, feature_cols: list[str]) -> np.ndarray:
    """Convert a dataframe row to a numpy state vector (ordered by feature_cols)."""
    return row[feature_cols].to_numpy(dtype=np.float64)