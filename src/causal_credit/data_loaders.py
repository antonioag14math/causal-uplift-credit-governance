"""Unified data loaders for all four empirical datasets (never redistributed in Git)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid

from causal_credit.config import RANDOM_STATE, resolve_raw_data_path

# --- 1. Home Credit Default Risk -------------------------------------------

HC_COLS_TO_LOAD = [
    "TARGET",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_EMPLOYED",
    "DAYS_BIRTH",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "REGION_RATING_CLIENT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
]
DAYS_EMPLOYED_SENTINEL = 365243


def load_home_credit(path: str | Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load and clean application_train.csv (Home Credit Default Risk, n=307,511)."""
    csv_path = resolve_raw_data_path("application_train.csv", path)
    df = pd.read_csv(csv_path, usecols=HC_COLS_TO_LOAD, nrows=nrows)

    out = pd.DataFrame(index=df.index)
    out["target"] = df["TARGET"]

    for col in ("ext_source_1", "ext_source_2", "ext_source_3"):
        raw_col = col.upper()
        missing = df[raw_col].isna()
        out[col] = df[raw_col].fillna(df[raw_col].median())
        if col in ("ext_source_1", "ext_source_3"):
            out[f"{col}_missing"] = missing.astype(int)

    out["dti"] = (df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)).clip(upper=5.0)
    out["dti"] = out["dti"].fillna(out["dti"].median())
    out["annual_income"] = df["AMT_INCOME_TOTAL"]
    out["loan_amount"] = df["AMT_CREDIT"]

    employed_days = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_SENTINEL, np.nan)
    out["employment_missing"] = employed_days.isna().astype(int)
    out["employment_years"] = (-employed_days / 365.25).clip(lower=0.0).fillna(0.0)
    out["age_years"] = -df["DAYS_BIRTH"] / 365.25
    out["n_children"] = df["CNT_CHILDREN"]
    out["n_family_members"] = df["CNT_FAM_MEMBERS"].fillna(1)
    out["def_30_social_circle"] = df["DEF_30_CNT_SOCIAL_CIRCLE"].fillna(0)
    out["def_60_social_circle"] = df["DEF_60_CNT_SOCIAL_CIRCLE"].fillna(0)
    out["region_rating"] = df["REGION_RATING_CLIENT"]
    out["n_bureau_enquiries_year"] = df["AMT_REQ_CREDIT_BUREAU_YEAR"].fillna(0)

    # Documented proxy mapping for the semi-synthetic tau(x) generator
    out["n_previous_delinq"] = out["def_30_social_circle"]
    return out


# --- 2. Give Me Some Credit ------------------------------------------------


def _std(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


def load_and_simulate_gmsc(
    path: str | Path | None = None,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Load cs-training.csv (Give Me Some Credit, n=150,000) and apply semi-synthetic tau(x)."""
    csv_path = resolve_raw_data_path("cs-training.csv", path)
    df = pd.read_csv(csv_path, index_col=0)

    out = pd.DataFrame(index=df.index)
    out["target"] = df["SeriousDlqin2yrs"]
    out["revolving_util"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(
        upper=df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
    )
    out["debt_ratio"] = df["DebtRatio"].clip(upper=df["DebtRatio"].quantile(0.99))
    out["monthly_income_missing"] = df["MonthlyIncome"].isna().astype(int)
    out["monthly_income"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    out["n_open_credit_lines"] = df["NumberOfOpenCreditLinesAndLoans"]
    out["n_dependents_missing"] = df["NumberOfDependents"].isna().astype(int)
    out["n_dependents"] = df["NumberOfDependents"].fillna(df["NumberOfDependents"].median())
    out["n_30_59_late"] = df["NumberOfTime30-59DaysPastDueNotWorse"].clip(upper=20)
    out["n_60_89_late"] = df["NumberOfTime60-89DaysPastDueNotWorse"].clip(upper=20)
    out["n_90_late"] = df["NumberOfTimes90DaysLate"].clip(upper=20)
    out["age"] = df["age"].clip(lower=18)

    base_risk = np.tanh(
        _std(
            0.5 * _std(out["revolving_util"].to_numpy())
            + 0.3 * _std(np.log1p(out["debt_ratio"].to_numpy()))
            + 0.4 * _std(out["n_90_late"].to_numpy())
            + 0.2 * _std(out["n_30_59_late"].to_numpy())
        )
    )
    sev_tilde = np.tanh(
        _std(_std(out["n_90_late"].to_numpy()) + 0.5 * _std(-out["monthly_income"].to_numpy()))
    )

    logit_e = (
        -1.6
        + 1.8 * base_risk
        - 0.9 * (base_risk**2)
        + 0.3 * _std(out["debt_ratio"].to_numpy())
    )
    propensity = np.clip(sigmoid(logit_e), 0.02, 0.85)

    dti_tilde = _std(np.log1p(out["debt_ratio"].to_numpy()))
    heterogeneity = -0.3 + 2.2 * base_risk - 2.0 * (base_risk**2) + 1.4 * dti_tilde * sev_tilde
    tau = 0.22 * sigmoid(heterogeneity) * ((1.0 - propensity) ** 0.6)

    p0 = sigmoid(1.1 - 2.4 * base_risk)
    p1 = np.clip(p0 + tau, 0.0, 1.0)

    rng = np.random.default_rng(seed + 2)
    w = rng.binomial(1, propensity)
    y0 = rng.binomial(1, p0)
    y1 = rng.binomial(1, p1)

    out["base_risk"] = base_risk
    out["propensity_true"] = propensity
    out["tau_true"] = tau
    out["W"] = w
    out["Y"] = np.where(w == 1, y1, y0)
    return out


# --- 3. Lending Club Observational Hardship --------------------------------

LC_USECOLS = [
    "loan_status",
    "hardship_type",
    "dti",
    "annual_inc",
    "loan_amnt",
    "int_rate",
    "grade",
    "emp_length",
    "fico_range_low",
    "fico_range_high",
    "delinq_2yrs",
    "revol_util",
]
LC_RESOLVED = {"Fully Paid": 1, "Charged Off": 0}
LC_GRADES = {g: i for i, g in enumerate("ABCDEFG")}
LC_EMP_MAP = {
    "< 1 year": 0,
    "1 year": 1,
    "2 years": 2,
    "3 years": 3,
    "4 years": 4,
    "5 years": 5,
    "6 years": 6,
    "7 years": 7,
    "8 years": 8,
    "9 years": 9,
    "10+ years": 10,
}


def load_lending_club(path: str | Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load accepted_2007_to_2018Q4.csv filtered to resolved loans (Fully Paid / Charged Off)."""
    csv_path = resolve_raw_data_path("accepted_2007_to_2018Q4.csv", path)
    df = pd.read_csv(csv_path, usecols=LC_USECOLS, low_memory=False, nrows=nrows)
    n_total = len(df)
    df = df[df["loan_status"].isin(LC_RESOLVED)].copy()

    out = pd.DataFrame(index=df.index)
    out["Y"] = df["loan_status"].map(LC_RESOLVED).astype(int)
    out["W"] = df["hardship_type"].notna().astype(int)
    out["dti"] = df["dti"]
    out["annual_inc"] = df["annual_inc"]
    out["loan_amnt"] = df["loan_amnt"]
    out["int_rate"] = df["int_rate"]
    out["grade_ord"] = df["grade"].map(LC_GRADES)
    out["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
    out["delinq_2yrs"] = df["delinq_2yrs"]
    out["revol_util"] = df["revol_util"]

    emp_years = df["emp_length"].map(LC_EMP_MAP)
    out["emp_length_missing"] = emp_years.isna().astype(int)
    out["emp_length_years"] = emp_years.fillna(emp_years.median())

    num_cols = (
        "dti",
        "annual_inc",
        "loan_amnt",
        "int_rate",
        "grade_ord",
        "fico_avg",
        "delinq_2yrs",
        "revol_util",
    )
    for col in num_cols:
        out[col] = out[col].fillna(out[col].median())

    out.attrs = {
        "n_total_csv": n_total,
        "n_resolved": len(out),
        "n_treated": int(out["W"].sum()),
        "n_control": int((out["W"] == 0).sum()),
    }
    return out


# --- 4. Orange Belgium Churn Uplift (Layer B) ------------------------------

PC_COLS = [f"PC{i}" for i in range(1, 161)]
FACTOR_COLS = [f"FACTOR{i}" for i in range(1, 19) if i != 3]  # FACTOR3 is constant (n_unique=1)


def load_orange_churn(
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load churn_uplift_anonymized.csv (Verhelst et al. 2023, n=11,896, real RCT)."""
    csv_path = resolve_raw_data_path("churn_uplift_anonymized.csv", path)
    df = pd.read_csv(csv_path)

    factors_encoded = pd.get_dummies(df[FACTOR_COLS], drop_first=True, dtype=float)
    X = pd.concat([df[PC_COLS], factors_encoded], axis=1)
    W = df["t"].astype(int).to_numpy()
    Y = df["y"].astype(int).to_numpy()
    return X, W, Y
