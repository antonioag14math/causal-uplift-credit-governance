# Technical Specification — `causal-uplift-credit-governance` (v1.0)

## 1. Purpose & Engineering Standards
Production-grade, reproducible Python package (`causal_credit`) implementing:
1. Heterogeneous treatment effect (CATE) estimation across six estimator families under a unified interface.
2. Two-layer empirical validation:
   - **Layer A (Semi-synthetic with known ground truth tau(x)):** Home Credit Default Risk (n=307,511) and Give Me Some Credit (n=150,000).
   - **Layer B (Real randomized treatment):** Orange Belgium Telecom Churn (n=11,896, treatment rate 75.7%), plus complementary observational benchmark on Lending Club resolved loans (n=1,345,310, 5,754 hardship plans).
3. Budget-constrained economic optimization (LP relaxation of 0/1 knapsack) calibrated with Basel Foundation IRB benchmarks.
4. AI Governance & Model Risk layer: Causal SHAP on tau_hat(x) (Layers A & B), Fairlearn allocation audit, and EU AI Act Annex III Model Card.

- **Python version:** `>=3.11,<3.14` (recommended: Python 3.12).
- **Global seed:** `RANDOM_STATE = 42`.
- **Data policy:** Raw third-party datasets (`application_train.csv`, `cs-training.csv`, `accepted_2007_to_2018Q4.csv`, `churn_uplift_anonymized.csv`) are NEVER committed to Git. CI tests run on a synthetic 500-row Parquet fixture (`data/sample/home_credit_sample.parquet`).

## 2. Semi-Synthetic Data Generating Process (`causal_credit.simulation`)
- **Core features (`FEATURE_COLS_HC`):** `ext_source_1`, `ext_source_2`, `ext_source_3`, `dti`, `annual_income`, `employment_years`, `age_years`, `n_previous_delinq`, `region_rating`, `loan_amount`.
  *(Note: On real Home Credit, `n_previous_delinq` is mapped from `def_30_social_circle`.)*
- **CATE functional form:**
  `tau(x) = tau_max * sigmoid(gamma0 + gamma1*s_tilde(x) - gamma2*s_tilde(x)^2 + gamma3*DTI_tilde(x)*sev_tilde(x)) * (1 - e(x))^gamma4`
  Default parameters: `tau_max=0.22`, `gamma0=-0.3`, `gamma1=2.2`, `gamma2=2.0`, `gamma3=1.4`, `gamma4=0.6`.
- **Potential outcomes:** `logit_p0 = 1.1 - 2.4 * base_risk`, `p0 = sigmoid(logit_p0)`, `p1 = np.clip(p0 + tau, 0.0, 1.0)`.

## 3. CATE Estimators & Numerical Invariants (`causal_credit.estimators`)
All estimators implement `.fit(X, W, Y)` and `.effect(X) -> np.ndarray` using `GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)` as base learner:
1. `SLearner`
2. `TLearner`
3. `XLearner` (`propensity_model=LogisticRegression(max_iter=1000)`)
4. `DRLearner` (`min_propensity=0.02`)
5. `RLearner` (`NonParamDML` with `ClippedPropensityClassifier` clipping probabilities to `[0.02, 0.98]`)
6. `CausalForest` (`n_estimators=800, min_samples_leaf=20, max_depth=None, honest=True, random_state=42`, exposing `predict_interval(X, alpha=0.05)`)

### Mandatory Numerical Invariant
- Propensity clipping to `[0.02, 0.98]` MUST remain active by default in `DRLearner` and `RLearner` to prevent inverse-propensity RMSE explosion.

## 4. Economic Decision Layer (`causal_credit.economic_layer`)
- **Default Basel IRB / U.S. Servicing Calibration:**
  - `V(x) = 0.45 * loan_amount(x)` (Basel Foundation IRB LGD = 45% for senior unsecured exposures).
  - `c(x) = 0.05 * loan_amount(x)` (restructuring cost ratio proxy).
  - Implied break-even threshold: `tau*(x) = c(x)/V(x) = 0.05 / 0.45 ≈ 11.11%`.
  - Default operational budget: `budget = 0.20 * cost.sum()`.
- **Optimization:** Sort borrowers descending by `rho(x) = V(x)*tau_hat(x)/c(x)` and treat sequentially while `cumulative_cost <= budget` AND `delta_V(x) > 0`.

## 5. Evaluation, Explainability & Governance
- **Metrics (`causal_credit.evaluation`):** Bias, RMSE, MAE, Spearman rank correlation, ATE error (Layer A); Qini curve and AUUC (Layer B, ordering by `-tau_hat` with outcome `1 - Y` when `Y=1` denotes churn).
- **Cross-Validation (`causal_credit.cv`):** 5-fold stratified Out-Of-Fold (OOF) prediction stratified by `W`.
- **Observational Calibration (`causal_credit.observational`):** Calibrated cross-fitted propensity scores (no `class_weight="balanced"` distortion), normalized Hajek IPW, cross-fitted AIPW, SMD balance, and E-values.
- **Causal SHAP (`causal_credit.explainability`):** Surrogate `GradientBoostingRegressor` fitted on `(X, tau_hat)` + `shap.TreeExplainer`, executed on BOTH Layer A (Home Credit) and Layer B (Orange Belgium churn).
- **Fairness Audit (`causal_credit.governance`):** `Fairlearn` demographic parity & selection rate audit over final treatment allocation `z_i` across age brackets and `region_rating`.
- **Figures (`causal_credit.plotting`):** All manuscript figures + Layer B SHAP figure generated in 100% English (dual vector PDF + 300-DPI PNG).
