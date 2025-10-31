
"""Streamlit app for RL Gold Playground (SARSA(0), Linear Q) with Run/Pause/Step.

Run:
    streamlit run app_streamlit/app.py

Notes:
- State = (momentum, volatility, rsi) by default; easily changeable in sidebar.
- Actions = {-1, 0, +1} => sell 10%, hold, buy 10% (bounded 0..100% allocation).
- Costs default to 0.0 but adjustable via sidebar.
- Start equity = $1000.
- Train/Test split: agent learns on train, then evaluation freezes weights on test.
- Animation: Play/Pause with adjustable steps per frame and frame delay (ms).
"""
import streamlit as st
import numpy as np
import pandas as pd
import time
from datetime import datetime

from rl_core.data import load_prices, make_features, split_train_test, normalize_train_test, DEFAULT_FEATURES
from rl_core.env import TradingEnv
from rl_core.sarsa_linear import SarsaLinearAgent
from rl_core.metrics import sharpe_ratio, max_drawdown, cagr

st.set_page_config(page_title="RL Gold Playground", layout="wide")

# Initialize session keys
for k, v in {
    "phase": "train",              # 'train' or 'test'
    "play": False,                   # animation on/off
    "frame_delay_ms": 300,           # delay between frames
    "steps_per_frame": 10,           # env steps per refresh
    "deltas": [],                    # TD errors (train)
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -------------- Sidebar Controls --------------
st.sidebar.header("Data & Features")
symbol = st.sidebar.text_input("Symbol", value="GLD")
start_date = st.sidebar.text_input("Start", value="2006-01-01")
end_date = st.sidebar.text_input("End", value=datetime.utcnow().strftime("%Y-%m-%d"))
split_date = st.sidebar.text_input("Train/Test split date (YYYY-MM-DD)", value="2016-01-01")

st.sidebar.subheader("State features (choose 3)")
all_feats = ["momentum","volatility","rsi"]
feature_cols = []
for f in all_feats:
    if st.sidebar.checkbox(f, value=True if f in ("momentum","volatility","rsi") else False, key=f"feat_{f}"):
        feature_cols.append(f)
if len(feature_cols) != 3:
    st.sidebar.warning("Please select exactly 3 features for 2D+1 state (demo expects 3).", icon="⚠️")


st.sidebar.header("Environment")
cost_bps = st.sidebar.number_input("Cost per unit position change (bps fraction)", value=0.0, step=0.0001, format="%f")
init_equity = st.sidebar.number_input("Starting equity", value=1000.0, step=100.0)

st.sidebar.header("SARSA(0) Hyperparams")
alpha = st.sidebar.number_input("alpha (step size)", value=0.02, step=0.01, format="%f")
gamma = st.sidebar.number_input("gamma (discount)\", value=0.99, step=0.01, format="%f")
epsilon = st.sidebar.number_input("epsilon (exploration)", value=0.05, step=0.01, format="%f")

st.sidebar.header("Animation Controls")
st.session_state.phase = st.sidebar.selectbox("Phase", options=["train","test"], index=0)
st.session_state.steps_per_frame = st.sidebar.slider("Steps per frame", 1, 200, st.session_state.steps_per_frame)
st.session_state.frame_delay_ms = st.sidebar.slider("Frame delay (ms)", 50, 2000, st.session_state.frame_delay_ms)
play_toggle = st.sidebar.toggle("Play / Pause", value=st.session_state.play)
st.session_state.play = play_toggle

st.sidebar.header("Manual Run Controls")
do_reset = st.sidebar.button("Reset / Reload Data", type="primary")
do_step_once = st.sidebar.button("Step xN (current phase)")

# -------------- Data Prep --------------
if "data_cache" not in st.session_state or do_reset:
    prices = load_prices(symbol=symbol, start=start_date, end=end_date, source="yfinance")
    feats = make_features(prices)
    train_df, test_df = split_train_test(feats, split_date=split_date)
    train_n, test_n, stats = normalize_train_test(train_df, test_df, feature_cols=feature_cols or DEFAULT_FEATURES)

    st.session_state.data_cache = {
        "train": train_n,
        "test": test_n,
        "feature_cols": feature_cols or DEFAULT_FEATURES
    }
    # Create envs
    st.session_state.env_train = TradingEnv(train_n, feature_cols=st.session_state.data_cache["feature_cols"], cost_per_unit=cost_bps, init_equity=init_equity)
    st.session_state.env_test = TradingEnv(test_n, feature_cols=st.session_state.data_cache["feature_cols"], cost_per_unit=cost_bps, init_equity=init_equity)
    # Agent
    n_features = len(st.session_state.data_cache["feature_cols"])
    st.session_state.agent = SarsaLinearAgent(n_features=n_features, n_actions=3, alpha=alpha, gamma=gamma, epsilon=epsilon, seed=42)

    st.session_state.deltas = []

# Sync hp/cost without full reset
st.session_state.agent.alpha = float(alpha)
st.session_state.agent.gamma = float(gamma)
st.session_state.agent.epsilon = float(epsilon)
st.session_state.env_train.cost = float(cost_bps)
st.session_state.env_test.cost = float(cost_bps)

# -------------- Step Functions --------------
def train_steps(n: int):
    env = st.session_state.env_train
    agent = st.session_state.agent
    for _ in range(n):
        if env.done:
            break
        s = env._get_state()
        a = agent.select_action(s)
        s_next, r, done, info = env.step(a)
        if done:
            agent.update(s, a, r, None, None)
            break
        a_next = agent.select_action(s_next)
        delta = agent.update(s, a, r, s_next, a_next)
        st.session_state.deltas.append(delta)

def test_steps(n: int):
    env = st.session_state.env_test
    agent = st.session_state.agent
    for _ in range(n):
        if env.done:
            break
        s = env._get_state()
        a = agent.greedy_action(s)
        s_next, r, done, info = env.step(a)
        if done:
            break

# Manual step
if do_step_once:
    if st.session_state.phase == "train":
        train_steps(st.session_state.steps_per_frame)
    else:
        test_steps(st.session_state.steps_per_frame)

# Auto-run animation tick
if st.session_state.play:
    if st.session_state.phase == "train":
        train_steps(st.session_state.steps_per_frame)
    else:
        test_steps(st.session_state.steps_per_frame)
    # throttle and rerun to animate
    time.sleep(st.session_state.frame_delay_ms / 1000.0)
    st.experimental_rerun()

# -------------- Layout --------------
st.title("RL Gold Playground — SARSA(0), Linear Q (Animated)")

# Top KPIs row
kcol1, kcol2, kcol3, kcol4 = st.columns(4)
def kpis_from_env(env) -> dict:
    if len(env.trace["t"]) < 2:
        return {"Sharpe":0.0, "MaxDD":0.0, "CAGR":0.0, "Steps":0}
    logrets_exposed = pd.Series(env.trace["ret"]) * pd.Series(env.trace["position"]).shift(1).fillna(0.0)
    equity = (pd.Series(env.trace["equity"]))  # already compounded
    return {
        "Sharpe": round(sharpe_ratio(logrets_exposed), 3),
        "MaxDD": round(max_drawdown(equity), 3),
        "CAGR": round(cagr(equity), 3),
        "Steps": len(env.trace["t"]),
    }

env_display = st.session_state.env_train if st.session_state.phase=="train" else st.session_state.env_test
k = kpis_from_env(env_display)
kcol1.metric("Sharpe", k["Sharpe"])
kcol2.metric("Max Drawdown", k["MaxDD"])
kcol3.metric("CAGR", k["CAGR"])
kcol4.metric("Steps", k["Steps"])

col1, col2 = st.columns([2,1])

with col1:
    st.subheader("Price & Equity ({} phase)".format(st.session_state.phase.capitalize()))
    trace = env_display.trace
    if len(trace["t"]) > 1:
        df_plot = pd.DataFrame({
            "t": trace["t"],
            "Close": trace["close"],
            "Equity": trace["equity"],
            "Action": trace["action"],
            "Position": trace["position"],
        })
        st.line_chart(df_plot.set_index("t")[ ["Close","Equity"] ])
        st.caption("Actions: -1=sell 10%, 0=hold, +1=buy 10%. Position in [0,1].")
        st.bar_chart(df_plot.set_index("t")[ ["Action"] ])
    else:
        st.info("Use Play/Pause or Step xN to start the simulation.")

with col2:
    st.subheader("TD error (train)")
    if st.session_state.deltas:
        delta_df = pd.DataFrame({"delta": st.session_state.deltas[-300:]})
        st.line_chart(delta_df)
    else:
        st.write("No TD updates yet.")

st.divider()
st.write("""
**Hints**
- Toggle *Phase* to switch between training (learning) and test (frozen greedy policy).
- Use *Play/Pause* for animation or *Step xN* for manual stepping.
- Adjust *Steps per frame* and *Frame delay* to control animation feel.
- Change *costs*, *hyperparameters*, or *features* in the sidebar and hit *Reset/Reload* for a clean run.
""")
