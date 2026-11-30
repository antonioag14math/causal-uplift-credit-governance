"""AI Governance & Model Risk audit utilities (EU AI Act Annex III / EBA / SR 11-7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    selection_rate,
)


@dataclass
class FairnessAuditResult:
    sensitive_attribute: str
    by_group: pd.DataFrame
    demographic_parity_diff: float
    demographic_parity_ratio: float
    passes_four_fifths_rule: bool


def audit_treatment_allocation_fairness(
    df: pd.DataFrame,
    treat_mask: np.ndarray,
    tau_hat: np.ndarray,
    sensitive_col: str,
    bins: list[float] | None = None,
    labels: list[str] | None = None,
) -> FairnessAuditResult:
    """Audit whether budget-constrained restructuring allocation exhibits disparate
    selection rates across demographic or regional groups (Fairlearn)."""
    if bins is not None:
        sensitive = pd.cut(
            df[sensitive_col], bins=bins, labels=labels, include_lowest=True
        ).astype(str)
    else:
        sensitive = df[sensitive_col].astype(str)

    y_dummy = np.ones(len(treat_mask), dtype=int)
    y_pred = treat_mask.astype(int)

    frame = MetricFrame(
        metrics={"treatment_rate": selection_rate},
        y_true=y_dummy,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    by_group = frame.by_group.copy()
    by_group["n_borrowers"] = sensitive.value_counts().reindex(by_group.index)
    by_group["mean_tau_hat"] = (
        pd.Series(tau_hat, index=df.index)
        .groupby(sensitive, observed=False)
        .mean()
        .reindex(by_group.index)
    )
    by_group.index.name = "group"

    dp_diff = float(demographic_parity_difference(y_dummy, y_pred, sensitive_features=sensitive))
    if int(y_pred.sum()) == 0:
        dp_ratio = 1.0
    else:
        dp_ratio = float(demographic_parity_ratio(y_dummy, y_pred, sensitive_features=sensitive))

    return FairnessAuditResult(
        sensitive_attribute=sensitive_col,
        by_group=by_group.reset_index(),
        demographic_parity_diff=round(dp_diff, 4),
        demographic_parity_ratio=round(dp_ratio, 4),
        passes_four_fifths_rule=bool(dp_ratio >= 0.80),
    )


def validate_model_risk_invariants(
    tau_hat: np.ndarray,
    max_abs_bound: float = 1.0,
) -> dict[str, bool | float]:
    """Automated Model Risk sanity gate before production deployment."""
    all_finite = bool(np.isfinite(tau_hat).all())
    max_abs = float(np.max(np.abs(tau_hat))) if all_finite else float("inf")
    within_probability_bounds = bool(all_finite and max_abs <= max_abs_bound)
    return {
        "all_finite": all_finite,
        "max_abs_tau_hat": round(max_abs, 5),
        "within_probability_bounds": within_probability_bounds,
    }
