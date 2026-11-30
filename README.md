# Causal Uplift Modeling & AI Governance for Credit Risk Portfolios

Production-grade Python framework for **Conditional Average Treatment Effect (CATE)** estimation, **Basel IRB budget-constrained economic optimization**, and **EU AI Act / Model Risk governance** in debt restructuring portfolios.

## Core Capabilities

- **Multi-Estimator CATE Benchmark (`causal_credit.estimators` & `cv`):** Unified interface for S-, T-, X-, R- (`NonParamDML`), doubly robust DR-learners, and honest Causal Forests under 5-fold stratified Out-Of-Fold (OOF) cross-validation with default `[0.02, 0.98]` propensity-score trimming.
- **Economic Decision Layer (`causal_credit.economic_layer`):** Solves the LP relaxation of the budget-constrained 0/1 knapsack problem (`rho(x) = V(x)*tau_hat(x)/c(x)`), calibrated with Basel Foundation IRB proxies (LGD = 45%, restructuring cost ratio = 5%, break-even uplift = 11.1%) and Basel Expected Loss reduction.
- **Observational Calibration (`causal_credit.observational`):** Cross-fitted, calibrated propensity scores, Hajek IPW, doubly robust AIPW, covariate balance (SMD), and VanderWeele-Ding E-values.
- **AI Governance & Explainability (`causal_credit.explainability`, `governance`, `docs/MODEL_CARD.md`):** Causal SHAP decomposition directly on `tau_hat(x)`, `Fairlearn` treatment-allocation fairness audits, and EU AI Act Annex III Model Card.
- **Serving & Interactive Sandbox (`api.py`, `app/streamlit_sim.py`):** FastAPI policy optimization endpoint and Streamlit economic calibration simulator.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# Generate synthetic fixture and run full test suite (no external datasets required)
python scripts/make_sample_data.py
ruff check src tests scripts app
pytest
```

## Reproducing Empirical Experiments

Third-party datasets are not redistributed due to licensing terms. Place the four original CSVs in `data/raw/`:

1. `application_train.csv` — Home Credit Default Risk (Kaggle)
2. `cs-training.csv` — Give Me Some Credit (Kaggle)
3. `accepted_2007_to_2018Q4.csv` — Lending Club Loan Data (Kaggle)
4. `churn_uplift_anonymized.csv` — Orange Belgium Churn Uplift (Verhelst et al., 2023)

Then run any experiment end-to-end (outputs CSVs to `results/` and vector PDF + 300-DPI PNG figures to `docs/figures/` and `paper/figures/`):

```bash
python scripts/run_experiments.py --experiment layer_b
python scripts/run_experiments.py --experiment lending_club
python scripts/run_experiments.py --experiment gmsc
python scripts/run_experiments.py --experiment home_credit
python scripts/run_experiments.py --experiment diagnostics
python scripts/run_experiments.py --experiment sensitivity
```

## Launch Interactive Simulator & API

```bash
streamlit run app/streamlit_sim.py
uvicorn causal_credit.api:app --reload
```
