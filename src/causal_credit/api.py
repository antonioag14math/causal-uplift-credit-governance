"""FastAPI policy decisioning endpoint for causal debt restructuring allocation."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from causal_credit.config import DEFAULT_BUDGET_FRACTION, DEFAULT_COST_RATIO, DEFAULT_LGD
from causal_credit.economic_layer import (
    basel_expected_loss_reduction,
    calibrate_basel_proxy,
    optimal_allocation,
)

app = FastAPI(
    title="Causal Debt Restructuring Policy API",
    version="1.0.0",
    description="Budget-constrained CATE portfolio optimization under Basel IRB calibration.",
)


class PortfolioItem(BaseModel):
    borrower_id: str
    tau_hat: float = Field(..., ge=-1.0, le=1.0, description="Estimated individual CATE")
    loan_amount: float = Field(..., gt=0.0, description="Exposure at Default (EAD)")


class PolicyRequest(BaseModel):
    items: list[PortfolioItem]
    lgd: float = Field(DEFAULT_LGD, gt=0.0, le=1.0)
    cost_ratio: float = Field(DEFAULT_COST_RATIO, gt=0.0, le=0.5)
    budget_fraction: float = Field(DEFAULT_BUDGET_FRACTION, gt=0.0, le=1.0)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/optimize-portfolio")
def optimize_portfolio(req: PolicyRequest) -> dict:
    tau_hat = np.array([item.tau_hat for item in req.items], dtype=float)
    amounts = np.array([item.loan_amount for item in req.items], dtype=float)

    value_rec, cost, budget = calibrate_basel_proxy(
        loan_amounts=amounts,
        lgd=req.lgd,
        cost_ratio=req.cost_ratio,
        budget_fraction=req.budget_fraction,
    )
    alloc = optimal_allocation(
        tau_hat=tau_hat, value_recovered=value_rec, cost=cost, budget=budget
    )
    treat_mask = alloc["treat"].to_numpy()

    expected_net_value = float(np.sum(treat_mask * alloc["delta_V"].to_numpy()))
    el_reduction = basel_expected_loss_reduction(treat_mask, tau_hat, req.lgd, amounts)

    return {
        "break_even_tau_threshold": round(req.cost_ratio / req.lgd, 4),
        "budget": round(budget, 2),
        "budget_spent": round(float(np.sum(treat_mask * cost)), 2),
        "n_borrowers": len(req.items),
        "n_treated": int(treat_mask.sum()),
        "treated_share": round(float(treat_mask.mean()), 4),
        "expected_incremental_value": round(expected_net_value, 2),
        "basel_expected_loss_reduction": round(el_reduction, 2),
        "decisions": [
            {
                "borrower_id": item.borrower_id,
                "treat": bool(treat_mask[i]),
                "expected_delta_v": round(float(alloc["delta_V"].iloc[i]), 2),
                "priority_ratio_rho": round(float(alloc["rho"].iloc[i]), 4),
            }
            for i, item in enumerate(req.items)
        ],
    }
