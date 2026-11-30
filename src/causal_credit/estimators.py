"""Unified wrappers for the six CATE estimators evaluated in Section 4."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from econml.dml import NonParamDML
from econml.dr import DRLearner
from econml.grf import CausalForest
from econml.metalearners import SLearner, TLearner, XLearner
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from causal_credit.config import (
    PROPENSITY_CLIP_HIGH,
    PROPENSITY_CLIP_LOW,
    RANDOM_STATE,
)


class ClippedPropensityClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn clone-safe LogisticRegression clipping predicted probabilities
    to [clip_low, clip_high] to prevent inverse-propensity explosion in RLearner."""

    def __init__(
        self,
        clip_low: float = PROPENSITY_CLIP_LOW,
        clip_high: float = PROPENSITY_CLIP_HIGH,
        max_iter: int = 1000,
        C: float = 1.0,
    ) -> None:
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.max_iter = max_iter
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        self._clf = LogisticRegression(max_iter=self.max_iter, C=self.C)
        self._clf.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self._clf.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = self._clf.predict_proba(X)
        probs = np.clip(probs, self.clip_low, self.clip_high)
        return probs / probs.sum(axis=1, keepdims=True)


def _base_gbr(early_stopping: bool = False, **kwargs) -> GradientBoostingRegressor:
    params: dict = {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "random_state": RANDOM_STATE,
    }
    if early_stopping:
        params.update({"validation_fraction": 0.1, "n_iter_no_change": 15, "tol": 1e-4})
    params.update(kwargs)
    return GradientBoostingRegressor(**params)


@dataclass
class FittedEstimator:
    name: str
    model: object
    predict_fn: Callable[[np.ndarray], np.ndarray]

    def effect(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict_fn(X)).ravel()

    def predict_interval(
        self, X: np.ndarray, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self.model, "predict_interval"):
            raise NotImplementedError(f"{self.name} does not expose native confidence intervals.")
        lower, upper = self.model.predict_interval(X, alpha=alpha)
        return np.asarray(lower).ravel(), np.asarray(upper).ravel()


def fit_s_learner(
    X: np.ndarray, W: np.ndarray, Y: np.ndarray, early_stopping: bool = False
) -> FittedEstimator:
    est = SLearner(overall_model=_base_gbr(early_stopping=early_stopping))
    est.fit(Y, W, X=X)
    return FittedEstimator("S-Learner", est, lambda Xn: est.effect(Xn))


def fit_t_learner(
    X: np.ndarray, W: np.ndarray, Y: np.ndarray, early_stopping: bool = False
) -> FittedEstimator:
    est = TLearner(models=_base_gbr(early_stopping=early_stopping))
    est.fit(Y, W, X=X)
    return FittedEstimator("T-Learner", est, lambda Xn: est.effect(Xn))


def fit_x_learner(
    X: np.ndarray, W: np.ndarray, Y: np.ndarray, early_stopping: bool = False
) -> FittedEstimator:
    est = XLearner(
        models=_base_gbr(early_stopping=early_stopping),
        propensity_model=LogisticRegression(max_iter=1000),
    )
    est.fit(Y, W, X=X)
    return FittedEstimator("X-Learner", est, lambda Xn: est.effect(Xn))


def fit_dr_learner(
    X: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    min_propensity: float = PROPENSITY_CLIP_LOW,
    early_stopping: bool = False,
) -> FittedEstimator:
    est = DRLearner(
        model_propensity=LogisticRegression(max_iter=1000),
        model_regression=_base_gbr(early_stopping=early_stopping),
        model_final=_base_gbr(early_stopping=early_stopping),
        random_state=RANDOM_STATE,
        min_propensity=min_propensity,
    )
    est.fit(Y, W, X=X)
    return FittedEstimator("DR-Learner", est, lambda Xn: est.effect(Xn))


def fit_r_learner(
    X: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    clip_bounds: tuple[float, float] | None = (PROPENSITY_CLIP_LOW, PROPENSITY_CLIP_HIGH),
    early_stopping: bool = False,
) -> FittedEstimator:
    model_t = (
        ClippedPropensityClassifier(
            clip_low=clip_bounds[0],
            clip_high=clip_bounds[1],
            max_iter=1000,
        )
        if clip_bounds is not None
        else LogisticRegression(max_iter=1000)
    )
    est = NonParamDML(
        model_y=_base_gbr(early_stopping=early_stopping),
        model_t=model_t,
        model_final=_base_gbr(early_stopping=early_stopping),
        discrete_treatment=True,
        random_state=RANDOM_STATE,
    )
    est.fit(Y, W, X=X)
    return FittedEstimator("R-Learner", est, lambda Xn: est.effect(Xn))


def fit_causal_forest(X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> FittedEstimator:
    est = CausalForest(
        n_estimators=800,
        min_samples_leaf=20,
        max_depth=None,
        honest=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    est.fit(X, W, Y)
    return FittedEstimator("Causal Forest", est, lambda Xn: est.predict(Xn).ravel())

ALL_ESTIMATORS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], FittedEstimator]] = {
    "S-Learner": fit_s_learner,
    "T-Learner": fit_t_learner,
    "X-Learner": fit_x_learner,
    "R-Learner": fit_r_learner,
    "DR-Learner": fit_dr_learner,
    "Causal Forest": fit_causal_forest,
}
