"""Observational causal inference utilities (IPW, cross-fitted AIPW, SMD, E-value)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from causal_credit.config import RANDOM_STATE


@dataclass
class ObservationalReport:
    balance_df: pd.DataFrame
    ate_df: pd.DataFrame
    e_hat: np.ndarray
    raw_rr: float
    raw_e_value: float
    aipw_rr: float
    aipw_e_value: float


def standardized_mean_diff(x_treated: np.ndarray, x_control: np.ndarray) -> float:
    pooled_sd = np.sqrt((x_treated.var(ddof=1) + x_control.var(ddof=1)) / 2.0)
    if pooled_sd == 0.0:
        return 0.0
    return float((x_treated.mean() - x_control.mean()) / pooled_sd)


def compute_e_value(risk_ratio: float) -> float:
    """VanderWeele & Ding (2017) E-value for a given risk ratio."""
    if not np.isfinite(risk_ratio) or risk_ratio <= 0:
        return float("nan")
    rr = max(risk_ratio, 1.0 / risk_ratio)
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def run_observational_study(
    X: pd.DataFrame,
    W: np.ndarray,
    Y: np.ndarray,
    propensity_clip: tuple[float, float] = (0.001, 0.999),
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> ObservationalReport:
    """Run balance audit, calibrated propensity estimation (no class_weight='balanced'),
    normalized IPW, cross-fitted AIPW, and E-value sensitivity analysis."""
    X_arr = X.to_numpy(dtype=float)

    balance_rows = [
        {
            "feature": col,
            "raw_smd": round(standardized_mean_diff(X_arr[W == 1, i], X_arr[W == 0, i]), 4),
        }
        for i, col in enumerate(X.columns)
    ]
    balance_df = (
        pd.DataFrame(balance_rows)
        .sort_values("raw_smd", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    e_hat = np.empty(len(Y), dtype=float)
    mu1_hat = np.empty(len(Y), dtype=float)
    mu0_hat = np.empty(len(Y), dtype=float)

    for tr, va in skf.split(X_arr, W):
        ps_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        ps_pipe.fit(X_arr[tr], W[tr])
        e_hat[va] = ps_pipe.predict_proba(X_arr[va])[:, 1]

        m1_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m1_pipe.fit(X_arr[tr][W[tr] == 1], Y[tr][W[tr] == 1])
        mu1_hat[va] = m1_pipe.predict_proba(X_arr[va])[:, 1]

        m0_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m0_pipe.fit(X_arr[tr][W[tr] == 0], Y[tr][W[tr] == 0])
        mu0_hat[va] = m0_pipe.predict_proba(X_arr[va])[:, 1]

    e_clipped = np.clip(e_hat, propensity_clip[0], propensity_clip[1])

    p1_raw = float(Y[W == 1].mean())
    p0_raw = float(Y[W == 0].mean())
    raw_diff = p1_raw - p0_raw

    w_t = W / e_clipped
    w_c = (1.0 - W) / (1.0 - e_clipped)
    ipw_ate = float((np.sum(w_t * Y) / np.sum(w_t)) - (np.sum(w_c * Y) / np.sum(w_c)))

    psi_1 = mu1_hat + W * (Y - mu1_hat) / e_clipped
    psi_0 = mu0_hat + (1.0 - W) * (Y - mu0_hat) / (1.0 - e_clipped)
    aipw_scores = psi_1 - psi_0
    aipw_ate = float(aipw_scores.mean())
    aipw_se = float(aipw_scores.std(ddof=1) / np.sqrt(len(Y)))

    ate_df = pd.DataFrame(
        [
            {"method": "Raw Mean Difference", "ATE": round(raw_diff, 5), "SE": np.nan},
            {"method": "IPW (Calibrated, Hajek)", "ATE": round(ipw_ate, 5), "SE": np.nan},
            {
                "method": "AIPW (Cross-Fitted, Doubly Robust)",
                "ATE": round(aipw_ate, 5),
                "SE": round(aipw_se, 5),
            },
        ]
    )

    raw_rr = p1_raw / p0_raw if p0_raw > 0 else np.nan
    p1_aipw = float(np.clip(psi_1.mean(), 1e-6, 1.0))
    p0_aipw = float(np.clip(psi_0.mean(), 1e-6, 1.0))
    aipw_rr = p1_aipw / p0_aipw

    return ObservationalReport(
        balance_df=balance_df,
        ate_df=ate_df,
        e_hat=e_hat,
        raw_rr=round(raw_rr, 4),
        raw_e_value=round(compute_e_value(raw_rr), 4),
        aipw_rr=round(aipw_rr, 4),
        aipw_e_value=round(compute_e_value(aipw_rr), 4),
    )
