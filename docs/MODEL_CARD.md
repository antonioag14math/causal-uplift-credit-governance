# Model Card — Causal Debt Restructuring Policy Engine

## 1. Model Details & Regulatory Classification
- **Framework Purpose:** Estimate individual Conditional Average Treatment Effects (CATE), `tau_hat(x)`, of debt restructuring interventions and allocate a finite restructuring budget to maximize incremental portfolio value.
- **Regulatory Scope:** Classified as a **High-Risk AI System** under **EU AI Act Annex III** (creditworthiness assessment and credit portfolio decisioning) and subject to **EBA Guidelines on Loan Origination & Monitoring** and **SR 11-7** Model Risk Management principles.
- **Estimator Family:** Multi-estimator benchmark (S/T/X/R meta-learners, doubly robust DR-learner, and honest Causal Forests) using gradient boosting base learners under 5-fold stratified Out-Of-Fold CV.

## 2. Intended Use & Out-of-Scope Applications
- **Intended Use:** Decision-support prioritization for delinquent retail/consumer credit portfolios subject to human-in-the-loop credit committee oversight and entity-specific financial calibration.
- **Out-of-Scope:** Fully automated adverse credit decisions without human review, or direct operational deployment using external U.S. proxy parameters without local jurisdiction recalibration.

## 3. Known Limitations, Validation Risks & Safeguards
1. **No Universal Dominant Estimator:** Empirical ranking reverses across regimes between semi-synthetic credit data and genuinely randomized retention data. **Safeguard:** Multi-estimator 5-fold OOF validation is mandatory on every new portfolio.
2. **Inverse-Propensity Numerical Instability:** Untrimmed DR-learner and R-learner can suffer extreme RMSE spikes when estimated propensity scores approach 0 or 1. **Safeguard:** Propensity-score trimming to `[0.02, 0.98]` is enforced by default and verified in automated CI unit tests.
3. **Causal Forest Confidence Interval Undercoverage:** Raw asymptotic intervals reflect variance around the estimator expectation without finite-sample bias correction. **Safeguard:** Raw intervals MUST NOT be communicated as calibrated regulatory uncertainty bounds without debiasing or block bootstrap.
4. **Observational Confounding (Ignorability Risk):** On Lending Club observational hardship data, severe pre-treatment imbalance and unobserved time-varying liquidity shocks prevent credible causal identification from origination covariates alone. **Safeguard:** Real-world deployment requires a randomized controlled pilot (RCT) or longitudinal pre-hardship payment covariates.
5. **Jurisdictional Calibration Sensitivity:** Default proxies (LGD = 45% under Basel Foundation IRB; 5% restructuring cost ratio; break-even uplift 11.1%) must be replaced with internal entity recovery and operational cost curves under local insolvency regimes.

## 4. Explainability & Fairness Audit
- **Causal Explainability:** Shapley values are computed directly on `tau_hat(x)` (Layers A and B), explaining *why an intervention works* rather than only baseline default risk.
- **Fairness Audit (`Fairlearn`):** Executed via `scripts/run_experiments.py --experiment home_credit` across age brackets and `region_rating` (results stored in `results/home_credit_semisynthetic/fairness_audit_*.csv`).
