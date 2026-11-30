"""Economic decision layer and Basel IRB capital impact (Section 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causal_credit.config import DEFAULT_BUDGET_FRACTION, DEFAULT_COST_RATIO, DEFAULT_LGD


def expected_value_uplift(
    tau_hat: np.ndarray,
    value_recovered: float | np.ndarray,
    cost: np.ndarray,
) -> np.ndarray:
    """Compute Delta V(x) = V(x) * tau_hat(x) - c(x) (Equation 16)."""
    return value_recovered * tau_hat - cost


def value_cost_ratio(
    tau_hat: np.ndarray,
    value_recovered: float | np.ndarray,
    cost: np.ndarray,
) -> np.ndarray:
    """Compute value-to-cost priority ratio rho(x) = V(x)*tau_hat(x) / c(x) (Equation 19)."""
    return (value_recovered * tau_hat) / np.maximum(cost, 1e-6)


def optimal_allocation(
    tau_hat: np.ndarray,
    value_recovered: float | np.ndarray,
    cost: np.ndarray,
    budget: float,
) -> pd.DataFrame:
    """Solve the LP relaxation of the 0/1 budget-constrained knapsack problem."""
    n = len(tau_hat)
    rho = value_cost_ratio(tau_hat, value_recovered, cost)
    delta_v = expected_value_uplift(tau_hat, value_recovered, cost)

    order = np.argsort(-rho)
    cum_cost = np.cumsum(cost[order])
    treat_ordered = (cum_cost <= budget) & (delta_v[order] > 0.0)
    treat = np.zeros(n, dtype=bool)
    treat[order] = treat_ordered

    return pd.DataFrame(
        {
            "rho": rho,
            "delta_V": delta_v,
            "cost": cost,
            "treat": treat,
        }
    )


def policy_value(
    treat: np.ndarray,
    tau_true: np.ndarray,
    value_recovered: float | np.ndarray,
    cost: np.ndarray,
) -> float:
    """Evaluate realized total incremental portfolio value against ground-truth tau(x)."""
    return float(np.sum(treat * (value_recovered * tau_true - cost)))


def basel_expected_loss_reduction(
    treat: np.ndarray,
    tau_hat: np.ndarray,
    lgd: float | np.ndarray,
    ead: np.ndarray,
) -> float:
    """Compute expected loss reduction Delta EL = sum(z_i * tau_hat_i * LGD_i * EAD_i)."""
    return float(np.sum(treat * np.maximum(tau_hat, 0.0) * lgd * ead))


def compare_policies(
    tau_hat: np.ndarray,
    tau_true: np.ndarray,
    base_risk: np.ndarray,
    value_recovered: float | np.ndarray,
    cost: np.ndarray,
    budget: float,
) -> pd.DataFrame:
    """Compare optimal CATE policy against three portfolio baselines (Table 3)."""
    n = len(tau_hat)
    rows: list[tuple[str, float, int]] = []

    alloc = optimal_allocation(tau_hat, value_recovered, cost, budget)
    treat_opt = alloc["treat"].to_numpy()
    rows.append(
        (
            "Optimal Policy (tau_hat)",
            policy_value(treat_opt, tau_true, value_recovered, cost),
            int(treat_opt.sum()),
        )
    )

    cum_cost_all = np.cumsum(cost)
    treat_all = cum_cost_all <= budget
    rows.append(
        (
            "Treat All (up to budget)",
            policy_value(treat_all, tau_true, value_recovered, cost),
            int(treat_all.sum()),
        )
    )

    treat_none = np.zeros(n, dtype=bool)
    rows.append(("Treat No One", policy_value(treat_none, tau_true, value_recovered, cost), 0))

    order_risk = np.argsort(-base_risk)
    cum_cost_risk = np.cumsum(cost[order_risk])
    treat_risk_ordered = cum_cost_risk <= budget
    treat_risk = np.zeros(n, dtype=bool)
    treat_risk[order_risk] = treat_risk_ordered
    rows.append(
        (
            "Prioritize by Base Risk (no CATE)",
            policy_value(treat_risk, tau_true, value_recovered, cost),
            int(treat_risk.sum()),
        )
    )

    return pd.DataFrame(rows, columns=["policy", "total_incremental_value", "n_treated"])


def calibrate_basel_proxy(
    loan_amounts: np.ndarray,
    lgd: float = DEFAULT_LGD,
    cost_ratio: float = DEFAULT_COST_RATIO,
    budget_fraction: float = DEFAULT_BUDGET_FRACTION,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (V(x), c(x), budget) under the Basel Foundation IRB proxy calibration."""
    value_recovered = lgd * loan_amounts
    cost = cost_ratio * loan_amounts
    budget = float(budget_fraction * cost.sum())
    return value_recovered, cost, budget
