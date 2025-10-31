# RL Gold Playground (SARSA(0), Streamlit)

An interactive Streamlit demo that trains a SARSA(0) agent to trade a single asset
with actions: **buy +10%**, **hold**, **sell -10%** of portfolio allocation.
The default state is a 3-tuple: **(momentum, volatility, RSI)**, all computed from price.
Trading costs are set to 0 by default but are configurable.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
streamlit run app_streamlit/app.py
```

## Data
By default, the app fetches daily prices from Yahoo Finance via `yfinance` for the symbol
you choose (e.g., GLD). Alternatively, point to a local CSV with columns at least
`Date, Close`. (You can adapt `rl_core/data.py` to your format.)

## Project layout
```
rl-gold-playground/
  app_streamlit/app.py      # Streamlit UI
  rl_core/
    data.py                 # load & feature engineering
    features.py             # momentum/vol/rsi + normalization
    env.py                  # trading environment
    sarsa_linear.py         # SARSA(0) with linear Q
    metrics.py              # sharpe, drawdown, CAGR, turnover
    __init__.py
  artifacts/
    runs/                   # saved run traces
  data/                     # (optional) local CSVs
  requirements.txt
  README.md
```