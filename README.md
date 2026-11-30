# Causal Uplift Modeling & AI Governance for Credit Risk Portfolios

[![CI](https://github.com/antonioag14math/causal-uplift-credit-governance/actions/workflows/ci.yml/badge.svg)](https://github.com/antonioag14math/causal-uplift-credit-governance/actions)
[![Live Simulator](https://img.shields.io/badge/Streamlit-Live%20Simulator-FF4B4B?logo=streamlit&logoColor=white)](https://causal-uplift-credit-governance.streamlit.app/)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)

Production-grade Python framework integrating **Conditional Average Treatment Effect (CATE)** estimation, **Basel Foundation IRB budget-constrained economic optimization**, and **EU AI Act Annex III / SR 11-7 AI governance** for retail debt restructuring portfolios.

- **Interactive Policy Simulator:** https://causal-uplift-credit-governance.streamlit.app/
- **Technical Paper (`paper/main.tex`):** Full empirical manuscript covering all 6 estimators, sensitivity sweeps, observational E-value audit, and fairness governance.

---

## Headline Empirical Results (5-Fold Stratified OOF)

### 1. Basel IRB Economic Optimization — Home Credit ($n = 307{,}511$)
Calibrated to Basel Foundation IRB senior unsecured proxy parameters ($\text{LGD} = 45\%$, restructuring cost ratio $= 5\%$, break-even uplift $\tau^* = 11.11\%$, budget $= 20\%$ of total portfolio restructuring cost), evaluated strictly out-of-fold using X-Learner $\hat{\tau}(x)$:

| Allocation Policy | Realized Incremental Value | Borrowers Treated |
| :--- | ---: | ---: |
| **Optimal Policy ($\hat{\tau}$ knapsack LP)** | **+$63,590,099** | **23,684** |
| Treat No One (baseline) | $0 | 0 |
| Prioritize by Base Risk (no CATE) | -$75,625,924 | 55,139 |
| Treat All (up to budget) | -$652,060,476 | 61,408 |

Switching from default-risk ranking to causal uplift optimization generates a **+$139.22M realized value swing** while treating less than half as many accounts.

### 2. Multi-Estimator Benchmark Across Regimes

| Estimator | Home Credit RMSE ($n=307\text{k}$) | Home Credit Spearman $\rho_S$ | GMSC RMSE ($n=150\text{k}$) | Orange Belgium OOF AUUC ($n=11.9\text{k}$, RCT) |
| :--- | ---: | ---: | ---: | ---: |
| **X-Learner** | **0.03955** | 0.5135 | 0.02805 | 9.4347 |
| **S-Learner** | 0.03989 | 0.6517 | **0.02500** | **20.7327** |
| **Causal Forest** | 0.04748 | 0.5799 | 0.03454 | 10.3174 |
| **T-Learner** | 0.05148 | 0.3381 | 0.03303 | 4.2826 |
| **R-Learner** (trimmed) | 0.06151 | 0.5906 | 0.07442 | 8.6598 |
| **DR-Learner** (trimmed) | 0.06765 | **0.6915** | 0.08447 | 2.4366 |

### 3. Model Risk & AI Governance Findings

- **Mandatory Propensity Trimming (`[0.02, 0.98]`):** Without trimming on Home Credit, **R-Learner OOF RMSE explodes from `0.0615` to `97.36`** (reversing the estimated ATE sign to `-0.0918`), and **DR-Learner RMSE jumps from `0.0677` to `1.5315`** (Spearman $\rho_S$ collapses from `0.6915` to `0.2922`). Enforced as an automated CI invariant.
- **Causal Forest CI Undercoverage:** Native asymptotic 95% intervals achieve only **85.25% empirical OOF coverage** (mean width `0.1343`) due to finite-sample shrinkage bias (`-0.0259`).
- **Observational Confounding (Lending Club, $n = 1{,}345{,}310$, $5{,}754$ hardship plans):** Severe pre-treatment imbalance (`grade_ord` SMD `+0.454`, `int_rate` `+0.428`, `fico_avg` `-0.386`) and unobserved post-origination liquidity shocks yield cross-fitted **AIPW ATE = `-0.4811 ± 0.0070`** (E-value `4.43`), proving static origination snapshots cannot replace RCT pilots or longitudinal pre-hardship panels.
- **Indirect Disparate Impact (`Fairlearn`):** Even though `region_rating` (`0.00013`) and `age_years` (`0.00101`) have negligible direct Causal SHAP attribution on $\hat{\tau}(x)$, the resulting budget-constrained allocation fails the 80% disparate-impact rule for both **`region_rating`** (`DP_ratio = 0.4567`, `DP_diff = 0.0607`) and **`age_years`** (`DP_ratio = 0.6397`, `DP_diff = 0.0375`).

---

## Visual Summary

| True vs. Estimated CATE (Home Credit) | Randomized Qini Curves (Orange Belgium) |
| :---: | :---: |
| ![Home Credit True vs Estimated CATE](docs/figures/tau_true_vs_estimated_hc.png) | ![Orange Belgium Qini Curves](docs/figures/qini_curves.png) |

| Causal SHAP on $\hat{\tau}(x)$ (Home Credit) | 1D Sensitivity Sweeps (Regime Reversals) |
| :---: | :---: |
| ![Home Credit Causal SHAP](docs/figures/shap_layer_a_home_credit.png) | ![Sensitivity Sweeps](docs/figures/sweep_plots.png) |

---

## Architecture & Core Capabilities

- **`causal_credit.estimators` & `cv`:** Parallelized 5-fold stratified OOF cross-validation across S-, T-, X-, R- (`NonParamDML`), DR-learners, and honest Causal Forests with default `[0.02, 0.98]` propensity trimming.
- **`causal_credit.economic_layer`:** LP relaxation of the budget-constrained 0/1 knapsack problem ($\rho(x) = V(x)\hat{\tau}(x)/c(x)$) and Basel IRB Expected Loss reduction.
- **`causal_credit.observational`:** Cross-fitted calibrated propensity scores (no `class_weight="balanced"` distortion), Hájek IPW, doubly robust AIPW, SMD balance, and VanderWeele–Ding E-values.
- **`causal_credit.explainability` & `governance`:** Causal SHAP on $\hat{\tau}(x)$, `Fairlearn` post-allocation parity audits, and EU AI Act Annex III Model Card (`docs/MODEL_CARD.md`).
- **`causal_credit.api` & `app/streamlit_sim.py`:** FastAPI policy optimization service and interactive Streamlit calibration sandbox.

---

## Quickstart & Reproduction

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"

# Run unit tests & lint on synthetic fixture (no external datasets required)
python scripts/make_sample_data.py
ruff check src tests scripts app
pytest -v
```

To reproduce all empirical benchmarks, place the four public raw CSVs in `data/raw/` (`application_train.csv`, `cs-training.csv`, `accepted_2007_to_2018Q4.csv`, `churn_uplift_anonymized.csv`) and run:

```bash
python scripts/run_experiments.py --experiment layer_b
python scripts/run_experiments.py --experiment lending_club
python scripts/run_experiments.py --experiment gmsc
python scripts/run_experiments.py --experiment home_credit
python scripts/run_experiments.py --experiment diagnostics
python scripts/run_experiments.py --experiment sensitivity
```

Launch the local simulator or REST API:

```bash
streamlit run app/streamlit_sim.py
uvicorn causal_credit.api:app --reload
```

## Author & Citation

**Antonio Aguilera González** — Independent Researcher (`antonioaguileragonzalez2@gmail.com`)  
Full technical manuscript available in [`paper/main.tex`](paper/main.tex).