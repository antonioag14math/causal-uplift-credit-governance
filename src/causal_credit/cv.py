"""Out-of-fold (OOF) 5-fold stratified cross-validation for CATE estimators (Section 4.3)."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from causal_credit.config import RANDOM_STATE
from causal_credit.estimators import FittedEstimator


@dataclass
class OOFResult:
    name: str
    tau_oof: np.ndarray
    lower_oof: np.ndarray | None = None
    upper_oof: np.ndarray | None = None


def _fit_predict_fold(
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], FittedEstimator],
    X_train: np.ndarray,
    W_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    val_idx: np.ndarray,
    compute_intervals: bool,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    est = fit_fn(X_train, W_train, Y_train)
    tau_val = est.effect(X_val)
    lo_val: np.ndarray | None = None
    hi_val: np.ndarray | None = None
    if compute_intervals:
        lo_val, hi_val = est.predict_interval(X_val, alpha=alpha)
    return val_idx, tau_val, lo_val, hi_val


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
    n_jobs: int | None = None,
) -> OOFResult:
    """Estimate out-of-fold CATE predictions using StratifiedKFold stratified by treatment W."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X, W))

    tau_oof = np.empty(len(Y), dtype=float)
    lower_oof = np.empty(len(Y), dtype=float) if compute_intervals else None
    upper_oof = np.empty(len(Y), dtype=float) if compute_intervals else None

    if n_jobs is None:
        if len(Y) < 2000 or "causal forest" in name.lower():
            eff_jobs = 1
        else:
            eff_jobs = min(n_splits, os.cpu_count() or 1)
    else:
        eff_jobs = n_jobs

    if eff_jobs == 1:
        results = [
            _fit_predict_fold(
                fit_fn,
                X[train_idx],
                W[train_idx],
                Y[train_idx],
                X[val_idx],
                val_idx,
                compute_intervals,
                alpha,
            )
            for train_idx, val_idx in splits
        ]
    else:
        results = Parallel(n_jobs=eff_jobs)(
            delayed(_fit_predict_fold)(
                fit_fn,
                X[train_idx],
                W[train_idx],
                Y[train_idx],
                X[val_idx],
                val_idx,
                compute_intervals,
                alpha,
            )
            for train_idx, val_idx in splits
        )

    for val_idx, tau_val, lo_val, hi_val in results:
        tau_oof[val_idx] = tau_val
        if compute_intervals and lower_oof is not None and upper_oof is not None:
            if lo_val is not None and hi_val is not None:
                lower_oof[val_idx] = lo_val
                upper_oof[val_idx] = hi_val

    return OOFResult(name=name, tau_oof=tau_oof, lower_oof=lower_oof, upper_oof=upper_oof)