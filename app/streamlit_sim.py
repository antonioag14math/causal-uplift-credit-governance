"""Interactive Basel IRB & Causal Uplift Portfolio Simulator (zero-cost deployable)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from causal_credit.economic_layer import (
    basel_expected_loss_reduction,
    calibrate_basel_proxy,
    compare_policies,
    optimal_allocation,
)
from causal_credit.simulation import simulate_dataset

st.set_page_config(page_title="Causal Credit Restructuring Simulator", layout="wide")
st.title("Causal Uplift & Basel IRB Debt Restructuring Simulator")
st.caption(
    "Interactive policy sandbox illustrating why CATE-based allocation outperforms "
    "risk-only prioritization under finite budgets and EU AI Act governance."
)

with st.sidebar:
    st.header("Jurisdictional & Economic Calibration")
    n_borrowers = st.slider("Simulated portfolio size", 2_000, 30_000, 10_000, step=2_000)
    lgd = st.slider("Loss Given Default (LGD, Basel IRB proxy = 45%)", 0.20, 0.80, 0.45, step=0.01)
    cost_ratio = st.slider("Restructuring Cost Ratio (% of loan)", 0.01, 0.15, 0.05, step=0.005)
    budget_fraction = st.slider(
        "Operational Budget (% of full-portfolio cost)", 0.05, 0.50, 0.20, step=0.05
    )
    estimation_noise = st.slider(
        "Estimator RMSE noise (model uncertainty)", 0.00, 0.08, 0.038, step=0.002
    )


@st.cache_data
def load_sim(n: int) -> pd.DataFrame:
    return simulate_dataset(n=n, seed=42)


df = load_sim(n_borrowers)
rng = np.random.default_rng(42)

tau_true = df["tau_true"].to_numpy()
tau_hat = np.clip(tau_true + rng.normal(0.0, estimation_noise, size=len(tau_true)), -0.2, 0.5)
amounts = df["loan_amount"].to_numpy()
base_risk = df["base_risk"].to_numpy()

value_rec, cost, budget = calibrate_basel_proxy(
    amounts, lgd=lgd, cost_ratio=cost_ratio, budget_fraction=budget_fraction
)
comparison = compare_policies(tau_hat, tau_true, base_risk, value_rec, cost, budget)
alloc = optimal_allocation(tau_hat, value_rec, cost, budget)
el_freed = basel_expected_loss_reduction(alloc["treat"].to_numpy(), tau_hat, lgd, amounts)

break_even = cost_ratio / lgd
opt_val = float(comparison.loc[0, "total_incremental_value"])
risk_val = float(comparison.loc[3, "total_incremental_value"])
opt_treated = int(comparison.loc[0, "n_treated"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Break-even Uplift tau*", f"{break_even:.1%}")
c2.metric("Optimal CATE Policy Value", f"€{opt_val:,.0f}", delta=f"€{opt_val - risk_val:,.0f}")
c3.metric("Borrowers Treated", f"{opt_treated:,} ({opt_treated / n_borrowers:.1%})")
c4.metric("Basel EL Reduction (Delta EL)", f"€{el_freed:,.0f}")

st.subheader("Policy Comparison Under Current Calibration")
st.dataframe(comparison, use_container_width=True, hide_index=True)
st.bar_chart(comparison.set_index("policy")["total_incremental_value"])

model_card_path = Path("docs/MODEL_CARD.md")
with st.expander("AI Governance & EU AI Act Model Card Summary"):
    if model_card_path.exists():
        st.markdown(model_card_path.read_text(encoding="utf-8"))
    else:
        st.info(
            "Governance reminder: External LGD and cost parameters are illustrative proxies. "
            "Operational deployment requires recalibrating V(x) and c(x) to local regimes."
        )
