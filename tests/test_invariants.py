"""Executable unit, numerical-invariant, governance, and API tests for causal_credit."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit
from sklearn.base import clone

from causal_credit.api import app
from causal_credit.config import FEATURE_COLS_HC
from causal_credit.cv import cross_val_predict_cate
from causal_credit.economic_layer import calibrate_basel_proxy, optimal_allocation
from causal_credit.estimators import (
    ClippedPropensityClassifier,
    fit_dr_learner,
    fit_r_learner,
    fit_s_learner,
)
from causal_credit.evaluation import rmse
from causal_credit.governance import audit_treatment_allocation_fairness
from causal_credit.observational import compute_e_value, run_observational_study
from causal_credit.simulation import simulate_dataset, validate_covariate_schema


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return simulate_dataset(n=600, seed=42)


def test_schema_contract_rejects_missing_column(sample_df: pd.DataFrame) -> None:
    broken = sample_df.drop(columns=["dti"])
    with pytest.raises(ValueError, match="Missing required covariate columns"):
        validate_covariate_schema(broken)


def test_tau_hump_shape_and_probability_bounds() -> None:
    df = simulate_dataset(n=10_000, seed=7)
    assert df["p1_true"].between(0.0, 1.0).all()
    assert df["tau_true"].ge(0.0).all()
    decile = np.floor(df["base_risk"].rank(pct=True) * 10).clip(upper=9)
    means = df.groupby(decile)["tau_true"].mean()
    assert means.max() > means.iloc[0] and means.max() > means.iloc[-1]


def test_economic_policy_break_even_and_budget() -> None:
    tau_hat = np.array([0.05, 0.11, 0.12, 0.20, 0.25])
    amounts = np.array([10_000.0] * 5)
    value_rec, cost, _ = calibrate_basel_proxy(amounts, lgd=0.45, cost_ratio=0.05)
    budget = 1_100.0
    alloc = optimal_allocation(
        tau_hat=tau_hat, value_recovered=value_rec, cost=cost, budget=budget
    )
    treat = alloc["treat"].to_numpy()
    assert treat.sum() == 2
    assert treat[3] and treat[4]
    assert not treat[0] and not treat[1]
    assert float(np.sum(treat * cost)) <= budget


def test_clipped_propensity_classifier_preserves_params_on_clone() -> None:
    clf = ClippedPropensityClassifier(clip_low=0.02, clip_high=0.98, max_iter=1500, C=0.5)
    cloned = clone(clf)
    params = cloned.get_params()
    assert params["clip_low"] == 0.02
    assert params["clip_high"] == 0.98
    assert params["max_iter"] == 1500
    assert params["C"] == 0.5


def _build_propensity_stress_dataset(
    n: int = 800, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic dataset with strong propensity separation and injected tail outliers.

    logit_e = -1.5 + 3.5 * X[:, 0]. The 3 observations with the lowest and the 3 with the
    highest propensity are forced to W=1, Y=0, which creates extreme inverse-propensity
    weights (Section 4.4) without touching any estimator hyperparameter.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    e = expit(-1.5 + 3.5 * X[:, 0])
    tau_true = 0.05 + 0.10 * expit(X[:, 1])
    p0 = expit(-0.5 + 0.5 * X[:, 2])
    W = rng.binomial(1, e)
    Y = rng.binomial(1, np.clip(p0 + W * tau_true, 0.0, 1.0))

    order = np.argsort(e)
    tails = np.concatenate([order[:3], order[-3:]])
    W[tails] = 1
    Y[tails] = 0
    return X, W, Y, tau_true


def test_propensity_trimming_keeps_dr_and_r_bounded() -> None:
    # Invariant 1: the classifier output is strictly inside [0.02, 0.98], even for |X| = 20.
    X, W, Y, tau_true = _build_propensity_stress_dataset()
    clf = ClippedPropensityClassifier(clip_low=0.02, clip_high=0.98).fit(X, W)
    extreme_rng = np.random.default_rng(0)
    X_extreme = np.vstack(
        [
            np.full((5, X.shape[1]), 20.0),
            np.full((5, X.shape[1]), -20.0),
            extreme_rng.choice([-20.0, 20.0], size=(50, X.shape[1])),
        ]
    )
    probs = clf.predict_proba(X_extreme)
    assert np.isfinite(probs).all()
    assert probs.min() >= 0.02 - 1e-12
    assert probs.max() <= 0.98 + 1e-12

    # Invariant 2: trimming stabilizes DR- and R-learners under propensity tail outliers.
    variants = {
        "DR-Learner": (
            partial(fit_dr_learner, min_propensity=1e-6),
            partial(fit_dr_learner, min_propensity=0.02),
        ),
        "R-Learner": (
            partial(fit_r_learner, clip_bounds=None),
            partial(fit_r_learner, clip_bounds=(0.02, 0.98)),
        ),
    }
    for name, (fit_untrimmed, fit_trimmed) in variants.items():
        tau_untrimmed = fit_untrimmed(X, W, Y).effect(X)
        tau_trimmed = fit_trimmed(X, W, Y).effect(X)
        assert np.isfinite(tau_trimmed).all(), f"{name} trimmed predictions are not finite"
        rmse_untrimmed = rmse(tau_untrimmed, tau_true)
        rmse_trimmed = rmse(tau_trimmed, tau_true)
        assert rmse_trimmed < rmse_untrimmed, (
            f"{name}: trimmed RMSE {rmse_trimmed:.4f} >= untrimmed {rmse_untrimmed:.4f}"
        )
        assert rmse_trimmed < 0.5 * rmse_untrimmed, (
            f"{name}: trimming margin too small ({rmse_trimmed:.4f} vs {rmse_untrimmed:.4f})"
        )


def test_observational_propensity_is_calibrated_not_balanced(sample_df: pd.DataFrame) -> None:
    X = sample_df[FEATURE_COLS_HC]
    W = sample_df["W"].to_numpy()
    Y = sample_df["Y"].to_numpy()

    report = run_observational_study(X, W, Y, n_splits=3, random_state=42)
    assert abs(float(report.e_hat.mean()) - float(W.mean())) < 0.05
    assert np.isfinite(report.aipw_e_value) and report.aipw_e_value >= 1.0
    assert abs(compute_e_value(0.294 / 0.803) - 4.9058) < 0.02


def test_fairlearn_audit_runs_on_allocation(sample_df: pd.DataFrame) -> None:
    X = sample_df[FEATURE_COLS_HC].to_numpy()
    W = sample_df["W"].to_numpy()
    Y = sample_df["Y"].to_numpy()

    oof = cross_val_predict_cate(
        "S-Learner", fit_s_learner, X, W, Y, n_splits=3, random_state=42
    )
    value_rec, cost, budget = calibrate_basel_proxy(sample_df["loan_amount"].to_numpy())
    alloc = optimal_allocation(oof.tau_oof, value_rec, cost, budget)
    audit = audit_treatment_allocation_fairness(
        df=sample_df,
        treat_mask=alloc["treat"].to_numpy(),
        tau_hat=oof.tau_oof,
        sensitive_col="region_rating",
    )
    assert 0.0 <= audit.demographic_parity_diff <= 1.0


def test_fastapi_portfolio_optimization_endpoint() -> None:
    client = TestClient(app)
    resp = client.post(
        "/v1/optimize-portfolio",
        json={
            "items": [
                {"borrower_id": "B1", "tau_hat": 0.05, "loan_amount": 10000.0},
                {"borrower_id": "B2", "tau_hat": 0.22, "loan_amount": 10000.0},
            ],
            "lgd": 0.45,
            "cost_ratio": 0.05,
            "budget_fraction": 0.60,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["n_treated"] == 1
    assert payload["decisions"][0]["treat"] is False
    assert payload["decisions"][1]["treat"] is True
    assert payload["expected_incremental_value"] > 0.0
