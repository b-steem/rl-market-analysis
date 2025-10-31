"""Trading environment for a single asset with incremental position control.

- State vector: (momentum, volatility, rsi) by default (z-scored).
- Actions: {-1, 0, +1} mapped to {-0.1, 0.0, +0.1} position *change* (10% steps).
  Position is bounded to [0.0, 1.0] (no shorting for simplicity).
  If an action would exceed bounds, it becomes a no-op (but the agent still "chose" it).
- Reward: position_{t-1} * return_t - cost * |Δposition|
  (cost default 0; set in constructor)
- Equity starts at 1000 USD (configurable).

This env is episodic over the provided data window. `done` is True at the last index.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any, List

class TradingEnv:
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str] = ("momentum", "volatility", "rsi"),
        cost_per_unit: float = 0.0,
        init_equity: float = 1000.0,
    ):
        assert set(feature_cols).issubset(df.columns), "Missing feature columns in df."
        self.df = df.copy()
        self.feature_cols = list(feature_cols)
        self.cost = float(cost_per_unit)
        self.init_equity = float(init_equity)

        self.actions = [-1, 0, 1]              # sell 10%, hold, buy 10%
        self.delta = 0.10                       # 10% step
        self.min_pos, self.max_pos = 0.0, 1.0  # no short for MVP

        self.reset()

    @property
    def state_shape(self) -> int:
        return len(self.feature_cols)

    def reset(self) -> np.ndarray:
        self.t = 1  # start at 1 because Return at t=0 is usually 0 after diff
        self.position = 0.0
        self.equity = self.init_equity
        self.done = False
        self.trades = 0
        self.total_cost = 0.0
        # caches for UI
        self.trace = {k: [] for k in ["t","close","ret","position","equity","action","reward"]}
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        row = self.df.iloc[self.t]
        return row[self.feature_cols].to_numpy(dtype=np.float64)

    def step(self, action_idx: int):
        if self.done:
            raise RuntimeError("Episode has finished. Call reset().")

        a = int(self.actions[action_idx])
        prev_pos = self.position
        # desired new position
        new_pos = prev_pos + a * self.delta
        # clamp
        clamped = max(self.min_pos, min(self.max_pos, new_pos))
        pos_change = clamped - prev_pos

        # market return at time t
        r_t = float(self.df.iloc[self.t]["Return"])  # log return
        # reward based on previous position exposure
        reward = prev_pos * r_t - self.cost * abs(pos_change)
        # update equity (convert log return to multiplicative on exposed capital)
        self.equity *= np.exp(prev_pos * r_t)
        # apply position change after reward calc (common convention)
        if abs(pos_change) > 1e-12:
            self.trades += 1
            self.total_cost += self.cost * abs(pos_change)
        self.position = clamped

        # logging
        row = self.df.iloc[self.t]
        self.trace["t"].append(self.t)
        self.trace["close"].append(float(row["Close"])) 
        self.trace["ret"].append(r_t)
        self.trace["position"].append(self.position)
        self.trace["equity"].append(self.equity)
        self.trace["action"].append(a)
        self.trace["reward"].append(reward)

        # advance time
        self.t += 1
        if self.t >= len(self.df):
            self.done = True

        next_state = None if self.done else self._get_state()
        info = {"pos_change": pos_change}
        return next_state, reward, self.done, info