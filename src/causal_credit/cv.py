"""Out-of-fold (OOF) 5-fold stratified cross-validation for CATE estimators (Section 4.3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from causal_credit.config import RANDOM_STATE
from causal_credit.estimators import FittedEstimator


@dataclass
class OOFResult:
    name: str
    tau_oof: np.ndarray
    lower_oof: np.ndarray | None = None
    upper_oof: np.ndarray | None = None


def cross_val_predict_cate(
    name: str,
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], FittedEstimator],
    X: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    compute_intervals: bool = False,
    alpha: float = 0.05,
) -> OOFResult:
    """Estimate out-of-fold CATE predictions using StratifiedKFold stratified by treatment W."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    tau_oof = np.empty(len(Y), dtype=float)
    lower_oof = np.empty(len(Y), dtype=float) if compute_intervals else None
    upper_oof = np.empty(len(Y), dtype=float) if compute_intervals else None

    for train_idx, val_idx in skf.split(X, W):
        est = fit_fn(X[train_idx], W[train_idx], Y[train_idx])
        tau_oof[val_idx] = est.effect(X[val_idx])
        if compute_intervals and lower_oof is not None and upper_oof is not None:
            lo, hi = est.predict_interval(X[val_idx], alpha=alpha)
            lower_oof[val_idx] = lo
            upper_oof[val_idx] = hi

    return OOFResult(name=name, tau_oof=tau_oof, lower_oof=lower_oof, upper_oof=upper_oof)
