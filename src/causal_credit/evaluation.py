"""Evaluation metrics for Layer A (known ground-truth tau) and Layer B (Qini / AUUC)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def bias(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    return float(np.mean(tau_hat - tau_true))


def rmse(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))


def mae(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    return float(np.mean(np.abs(tau_hat - tau_true)))


def rank_correlation(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    rho, _ = spearmanr(tau_hat, tau_true)
    return float(rho)


def ate_error(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    return float(tau_hat.mean() - tau_true.mean())


def summarize_estimator(
    name: str,
    tau_hat: np.ndarray,
    tau_true: np.ndarray,
) -> dict[str, float | str]:
    return {
        "estimator": name,
        "bias": round(bias(tau_hat, tau_true), 5),
        "RMSE": round(rmse(tau_hat, tau_true), 5),
        "MAE": round(mae(tau_hat, tau_true), 5),
        "rank_correlation": round(rank_correlation(tau_hat, tau_true), 4),
        "ATE_error": round(ate_error(tau_hat, tau_true), 5),
        "estimated_ATE": round(float(tau_hat.mean()), 5),
    }


def results_table(results: list[dict[str, float | str]]) -> pd.DataFrame:
    return pd.DataFrame(results).set_index("estimator").sort_values("RMSE")


def qini_curve(
    priority_score: np.ndarray,
    W: np.ndarray,
    Y_positive: np.ndarray,
) -> pd.DataFrame:
    """Standard Qini curve ordered descending by `priority_score` (`Y_positive=1` is success)."""
    order = np.argsort(-priority_score)
    W_ord, Y_ord = W[order], Y_positive[order]
    n = len(W_ord)

    n_t_cum = np.cumsum(W_ord)
    n_c_cum = np.cumsum(1 - W_ord)
    y_t_cum = np.cumsum(Y_ord * W_ord)
    y_c_cum = np.cumsum(Y_ord * (1 - W_ord))

    with np.errstate(divide="ignore", invalid="ignore"):
        qini = y_t_cum - y_c_cum * np.where(n_c_cum > 0, n_t_cum / np.maximum(n_c_cum, 1), 0.0)

    frac = np.arange(1, n + 1) / n
    return pd.DataFrame({"fraction_treated": frac, "qini": qini})


def auuc(priority_score: np.ndarray, W: np.ndarray, Y_positive: np.ndarray) -> float:
    curve = qini_curve(priority_score, W, Y_positive)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(curve["qini"], curve["fraction_treated"]))
