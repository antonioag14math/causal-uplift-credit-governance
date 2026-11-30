"""Causal Shapley explainability applied directly to tau_hat(x) (Section 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor

from causal_credit.config import RANDOM_STATE


def fit_tau_surrogate(
    X: pd.DataFrame,
    tau_hat: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> GradientBoostingRegressor:
    surrogate = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )
    surrogate.fit(X, tau_hat)
    return surrogate


def shap_values_for_tau(
    X: pd.DataFrame,
    tau_hat: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, shap.TreeExplainer]:
    """Compute Shapley values phi_j(x) decomposing the estimated treatment effect tau_hat(x)."""
    surrogate = fit_tau_surrogate(X, tau_hat, random_state=random_state)
    explainer = shap.TreeExplainer(surrogate)
    sv = explainer.shap_values(X)
    return np.asarray(sv), explainer


def mean_abs_shap_importance(X: pd.DataFrame, shap_values: np.ndarray) -> pd.DataFrame:
    """Rank covariates by mean |phi_j(x)| explaining CATE heterogeneity."""
    importance = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
