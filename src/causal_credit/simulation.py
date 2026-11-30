"""Semi-synthetic data generating process (DGP) for Layer A (Section 7.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid

from causal_credit.config import FEATURE_COLS_HC, RANDOM_STATE


def validate_covariate_schema(
    df: pd.DataFrame,
    required_cols: list[str] = FEATURE_COLS_HC,
) -> None:
    """Raise ValueError if any required covariate is missing or non-numeric."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required covariate columns: {missing}")
    non_numeric = [col for col in required_cols if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"Non-numeric covariate columns detected: {non_numeric}")


def simulate_covariates(n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate synthetic covariates matching the statistical structure of Home Credit."""
    rng = np.random.default_rng(seed)
    latent_quality = rng.normal(0, 1, n)

    ext_source_1 = sigmoid(latent_quality + rng.normal(0, 0.6, n))
    ext_source_2 = sigmoid(latent_quality + rng.normal(0, 0.5, n))
    ext_source_3 = sigmoid(latent_quality + rng.normal(0, 0.7, n))
    dti = np.clip(rng.lognormal(mean=-1.0, sigma=0.5, size=n), 0.01, 3.0)
    annual_income = rng.lognormal(mean=10.3, sigma=0.55, size=n)
    employment_years = np.clip(rng.exponential(scale=6.0, size=n), 0, 40)
    age_years = np.clip(rng.normal(42, 11, n), 21, 75)
    n_previous_delinq = rng.poisson(lam=np.clip(1.5 - latent_quality, 0, None))
    region_rating = rng.choice([1, 2, 3], size=n, p=[0.5, 0.35, 0.15])
    loan_amount = rng.lognormal(mean=9.0, sigma=0.6, size=n)

    return pd.DataFrame(
        {
            "ext_source_1": ext_source_1,
            "ext_source_2": ext_source_2,
            "ext_source_3": ext_source_3,
            "dti": dti,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "age_years": age_years,
            "n_previous_delinq": n_previous_delinq,
            "region_rating": region_rating,
            "loan_amount": loan_amount,
        }
    )


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


def compute_base_risk(df: pd.DataFrame) -> np.ndarray:
    """Standardized baseline risk score s_tilde(x) in [-1, 1] (higher = riskier)."""
    score_avg = df[["ext_source_1", "ext_source_2", "ext_source_3"]].mean(axis=1)
    raw = (
        (-score_avg)
        + 0.15 * df["n_previous_delinq"]
        + 0.1 * _standardize(df["dti"].to_numpy())
    )
    return np.tanh(_standardize(raw.to_numpy()))


def compute_propensity(
    df: pd.DataFrame,
    base_risk: np.ndarray,
    intercept_shift: float = 0.0,
) -> np.ndarray:
    """Historical treatment assignment probability e(x) = P(W=1 | X)."""
    logit_e = (
        (-1.6 + intercept_shift)
        + 1.8 * base_risk
        - 0.9 * (base_risk**2)
        + 0.3 * _standardize(df["dti"].to_numpy())
    )
    e = sigmoid(logit_e)
    return np.clip(e, 0.02, 0.85)


def compute_severity(df: pd.DataFrame) -> np.ndarray:
    """Standardized delinquency / exposure severity sev_tilde(x)."""
    raw = _standardize(np.log(df["loan_amount"].to_numpy())) + 0.5 * _standardize(
        df["n_previous_delinq"].to_numpy()
    )
    return np.tanh(_standardize(raw))


def compute_tau(
    df: pd.DataFrame,
    base_risk: np.ndarray,
    propensity: np.ndarray,
    tau_max: float = 0.22,
    gamma0: float = -0.3,
    gamma1: float = 2.2,
    gamma2: float = 2.0,
    gamma3: float = 1.4,
    gamma4: float = 0.6,
) -> np.ndarray:
    """Compute ground-truth CATE tau(x) with hump-shaped risk response and DTI*sev interaction."""
    dti_tilde = _standardize(df["dti"].to_numpy())
    sev_tilde = compute_severity(df)
    heterogeneity = (
        gamma0
        + gamma1 * base_risk
        - gamma2 * (base_risk**2)
        + gamma3 * dti_tilde * sev_tilde
    )
    overlap_correction = (1.0 - propensity) ** gamma4
    return tau_max * sigmoid(heterogeneity) * overlap_correction


def simulate_on_covariates(
    df: pd.DataFrame,
    seed: int = RANDOM_STATE,
    gamma3: float = 1.4,
    intercept_shift: float = 0.0,
) -> pd.DataFrame:
    """Apply semi-synthetic treatment and potential-outcome DGP over a covariate DataFrame."""
    validate_covariate_schema(df)
    base_risk = compute_base_risk(df)
    propensity = compute_propensity(df, base_risk, intercept_shift=intercept_shift)
    tau = compute_tau(df, base_risk, propensity, gamma3=gamma3)

    logit_p0 = 1.1 - 2.4 * base_risk
    p0 = sigmoid(logit_p0)
    p1 = np.clip(p0 + tau, 0.0, 1.0)

    rng = np.random.default_rng(seed + 2)
    w = rng.binomial(1, propensity)
    y0 = rng.binomial(1, p0)
    y1 = rng.binomial(1, p1)
    y_obs = np.where(w == 1, y1, y0)

    out = df.copy()
    out["base_risk"] = base_risk
    out["propensity_true"] = propensity
    out["tau_true"] = tau
    out["p0_true"] = p0
    out["p1_true"] = p1
    out["W"] = w
    out["Y0_potential"] = y0
    out["Y1_potential"] = y1
    out["Y"] = y_obs
    return out


def simulate_dataset(n: int = 20_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a complete synthetic dataset (covariates + causal ground truth)."""
    cov_df = simulate_covariates(n=n, seed=seed)
    return simulate_on_covariates(cov_df, seed=seed)
