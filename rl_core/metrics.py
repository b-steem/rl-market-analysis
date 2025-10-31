"""Backtest metrics: Sharpe, drawdown, CAGR, turnover."""
from __future__ import annotations
import numpy as np
import pandas as pd

def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252, eps: float = 1e-12) -> float:
    mu = returns.mean() * periods_per_year
    sigma = returns.std() * (periods_per_year ** 0.5)
    return float(mu / (sigma + eps))

def equity_from_logrets(logrets: pd.Series, start_equity: float = 1000.0) -> pd.Series:
    eq = [start_equity]
    for r in logrets:
        eq.append(eq[-1] * np.exp(r))
    return pd.Series(eq[1:], index=logrets.index)

def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / (roll_max + 1e-12) - 1.0
    return float(dd.min())

def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    if equity.empty:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    years = max(1e-12, len(equity) / periods_per_year)
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)

def turnover(actions: list[int]) -> float:
    """Approximate turnover as fraction of steps with non-hold actions."""
    if not actions:
        return 0.0
    non_hold = sum(1 for a in actions if a != 0)
    return non_hold / len(actions)