"""Global constants, feature schemas, and regulatory default parameters."""

from __future__ import annotations

from pathlib import Path

RANDOM_STATE: int = 42

# Propensity score clipping bounds (Section 4.4 numerical stability invariant)
PROPENSITY_CLIP_LOW: float = 0.02
PROPENSITY_CLIP_HIGH: float = 0.98

# Default Basel Foundation IRB & restructuring cost calibration (Section 5.4)
DEFAULT_LGD: float = 0.45
DEFAULT_COST_RATIO: float = 0.05
DEFAULT_BUDGET_FRACTION: float = 0.20

# Core covariates used in Layer A (Home Credit & semi-synthetic simulator)
FEATURE_COLS_HC: list[str] = [
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "dti",
    "annual_income",
    "employment_years",
    "age_years",
    "n_previous_delinq",
    "region_rating",
    "loan_amount",
]

FEATURE_COLS_GMSC: list[str] = [
    "revolving_util",
    "debt_ratio",
    "monthly_income",
    "monthly_income_missing",
    "n_open_credit_lines",
    "n_dependents",
    "n_dependents_missing",
    "n_30_59_late",
    "n_60_89_late",
    "n_90_late",
    "age",
]

FEATURE_COLS_LC: list[str] = [
    "dti",
    "annual_inc",
    "loan_amnt",
    "int_rate",
    "grade_ord",
    "emp_length_years",
    "emp_length_missing",
    "fico_avg",
    "delinq_2yrs",
    "revol_util",
]


def resolve_raw_data_path(filename: str, override_path: str | Path | None = None) -> Path:
    """Locate a raw dataset file in standard repository paths or validate an explicit path."""
    if override_path is not None:
        explicit = Path(override_path)
        if not explicit.exists():
            raise FileNotFoundError(f"Dataset file not found at explicit path: {explicit}")
        return explicit

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path(filename),
        Path("data/raw") / filename,
        repo_root / "data" / "raw" / filename,
    ]
    found = next((c for c in candidates if c.exists()), None)
    if found is None:
        raise FileNotFoundError(
            f"Could not find '{filename}' in data/raw/. Download it from the original "
            "source and place it in data/raw/ or pass an explicit path."
        )
    return found
