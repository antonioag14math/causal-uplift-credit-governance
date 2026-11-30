"""Unified experiment runner with 5-fold OOF validation and English publication figures.

Examples:
    python scripts/run_experiments.py --experiment layer_b
    python scripts/run_experiments.py --experiment lending_club
    python scripts/run_experiments.py --experiment gmsc
    python scripts/run_experiments.py --experiment home_credit
    python scripts/run_experiments.py --experiment diagnostics
    python scripts/run_experiments.py --experiment sensitivity
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from causal_credit.config import FEATURE_COLS_GMSC, FEATURE_COLS_HC, FEATURE_COLS_LC, RANDOM_STATE
from causal_credit.cv import cross_val_predict_cate
from causal_credit.data_loaders import (
    load_and_simulate_gmsc,
    load_home_credit,
    load_lending_club,
    load_orange_churn,
)
from causal_credit.economic_layer import calibrate_basel_proxy, compare_policies, optimal_allocation
from causal_credit.estimators import (
    ALL_ESTIMATORS,
    fit_causal_forest,
    fit_dr_learner,
    fit_r_learner,
    fit_s_learner,
    fit_x_learner,
)
from causal_credit.evaluation import auuc, qini_curve, results_table, summarize_estimator
from causal_credit.explainability import mean_abs_shap_importance, shap_values_for_tau
from causal_credit.governance import audit_treatment_allocation_fairness
from causal_credit.observational import run_observational_study
from causal_credit.plotting import (
    plot_causal_shap_bar,
    plot_ci_width_vs_tau,
    plot_propensity_histogram,
    plot_propensity_overlap,
    plot_qini_curves,
    plot_sensitivity_sweeps,
    plot_true_vs_estimated,
)
from causal_credit.simulation import simulate_on_covariates

RESULTS_ROOT = Path("results")
FIG_DOCS = Path("docs/figures")
FIG_PAPER = Path("paper/figures")


def _export_both(plot_fn, filename_stem: str, **kwargs) -> None:
    plot_fn(output_stem=FIG_DOCS / filename_stem, **kwargs)
    plot_fn(output_stem=FIG_PAPER / filename_stem, **kwargs)


def run_layer_b(n_splits: int = 5) -> None:
    out_dir = RESULTS_ROOT / "layer_b_orange_churn"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, W, Y = load_orange_churn()
    print(f"[Layer B] Orange Belgium Churn | n={len(W):,} | treatment_rate={W.mean():.4f}")

    curves: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    oof_preds: dict[str, np.ndarray] = {}

    for name, fit_fn in ALL_ESTIMATORS.items():
        print(f"  -> {n_splits}-fold OOF: {name}")
        oof = cross_val_predict_cate(
            name, fit_fn, X.to_numpy(), W, Y, n_splits=n_splits, random_state=RANDOM_STATE
        )
        tau_hat = oof.tau_oof
        oof_preds[name] = tau_hat
        curves[name] = qini_curve(-tau_hat, W, 1 - Y)
        area = auuc(-tau_hat, W, 1 - Y)
        rows.append(
            {
                "estimator": name,
                "AUUC_OOF": round(area, 4),
                "estimated_ATE": round(float(tau_hat.mean()), 5),
            }
        )

    res_df = pd.DataFrame(rows).sort_values("AUUC_OOF", ascending=False).reset_index(drop=True)
    res_df.to_csv(out_dir / "auuc_oof_by_estimator.csv", index=False)
    print("\n" + res_df.to_string(index=False))

    _export_both(plot_qini_curves, "qini_curves", curves_by_estimator=curves)

    best_name = str(res_df.loc[0, "estimator"])
    print(f"\n[Layer B] Computing Causal SHAP on winner ({best_name})...")
    sv, _ = shap_values_for_tau(X, oof_preds[best_name], random_state=RANDOM_STATE)
    imp = mean_abs_shap_importance(X, sv)
    imp.to_csv(out_dir / "shap_importance_layer_b.csv", index=False)
    print(imp.head(10).to_string(index=False))
    _export_both(
        plot_causal_shap_bar,
        "shap_layer_b_orange",
        importance_df=imp,
        dataset_label="Orange Belgium Churn (Layer B)",
        estimator_name=best_name,
    )


def run_lending_club(n_splits: int = 5) -> None:
    out_dir = RESULTS_ROOT / "lending_club_observational"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_lending_club()
    print(
        f"[Lending Club] Resolved={df.attrs['n_resolved']:,} | "
        f"Treated={df.attrs['n_treated']:,}"
    )

    report = run_observational_study(
        df[FEATURE_COLS_LC], df["W"].to_numpy(), df["Y"].to_numpy(), n_splits=n_splits
    )
    report.balance_df.to_csv(out_dir / "covariate_balance.csv", index=False)
    report.ate_df.to_csv(out_dir / "ate_estimates_calibrated.csv", index=False)
    sens_df = pd.DataFrame(
        [
            {
                "raw_rr": report.raw_rr,
                "raw_e_value": report.raw_e_value,
                "aipw_rr": report.aipw_rr,
                "aipw_e_value": report.aipw_e_value,
            }
        ]
    )
    sens_df.to_csv(out_dir / "sensitivity_evalue.csv", index=False)

    print(
        "\n--- Covariate Balance (Top 5 |SMD|) ---\n",
        report.balance_df.head(5).to_string(index=False),
    )
    print("\n--- Calibrated ATE Estimates ---\n", report.ate_df.to_string(index=False))
    print("\n--- E-Value Sensitivity ---\n", sens_df.to_string(index=False))

    _export_both(
        plot_propensity_overlap,
        "propensity_overlap",
        e_hat=report.e_hat,
        W=df["W"].to_numpy(),
        log_scale_x=True,
    )


def run_gmsc(n_splits: int = 5) -> None:
    out_dir = RESULTS_ROOT / "gmsc_semisynthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_and_simulate_gmsc(seed=RANDOM_STATE)
    X = data[FEATURE_COLS_GMSC].to_numpy()
    W, Y, tau_true = data["W"].to_numpy(), data["Y"].to_numpy(), data["tau_true"].to_numpy()
    print(f"[GMSC] n={len(data):,} | true_ATE={tau_true.mean():.4f} | tr_rate={W.mean():.3f}")

    oof_preds: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for name, fit_fn in ALL_ESTIMATORS.items():
        print(f"  -> {n_splits}-fold OOF: {name}")
        oof = cross_val_predict_cate(
            name, fit_fn, X, W, Y, n_splits=n_splits, random_state=RANDOM_STATE
        )
        oof_preds[name] = oof.tau_oof
        rows.append(summarize_estimator(name, oof.tau_oof, tau_true))

    table = results_table(rows)
    table.to_csv(out_dir / "oof_metrics_gmsc.csv")
    print("\n" + table.to_string())

    best_name = str(table.index[0])
    _export_both(
        plot_true_vs_estimated,
        "tau_true_vs_estimated_gmsc",
        tau_true=tau_true,
        tau_hat=oof_preds[best_name],
        estimator_name=best_name,
        dataset_label="Give Me Some Credit",
    )


def run_home_credit(n_splits: int = 5) -> None:
    out_dir = RESULTS_ROOT / "home_credit_semisynthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_home_credit()
    data = simulate_on_covariates(raw_df, seed=RANDOM_STATE)
    X_df = data[FEATURE_COLS_HC]
    X = X_df.to_numpy()
    W = data["W"].to_numpy()
    Y = data["Y"].to_numpy()
    tau_true = data["tau_true"].to_numpy()
    print(
        f"[Home Credit] n={len(data):,} | true_ATE={tau_true.mean():.4f} "
        f"| treatment_rate={W.mean():.3f}"
    )

    oof_preds: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    cf_lower, cf_upper = None, None

    for name, fit_fn in ALL_ESTIMATORS.items():
        print(f"  -> {n_splits}-fold OOF: {name}")
        is_cf = name == "Causal Forest"
        oof = cross_val_predict_cate(
            name,
            fit_fn,
            X,
            W,
            Y,
            n_splits=n_splits,
            random_state=RANDOM_STATE,
            compute_intervals=is_cf,
        )
        oof_preds[name] = oof.tau_oof
        rows.append(summarize_estimator(name, oof.tau_oof, tau_true))
        if is_cf:
            cf_lower, cf_upper = oof.lower_oof, oof.upper_oof

    table = results_table(rows)
    table.to_csv(out_dir / "oof_metrics_home_credit.csv")
    print("\n" + table.to_string())

    best_name = str(table.index[0])
    tau_best = oof_preds[best_name]

    _export_both(
        plot_true_vs_estimated,
        "tau_true_vs_estimated_hc",
        tau_true=tau_true,
        tau_hat=tau_best,
        estimator_name=best_name,
        dataset_label="Home Credit (Real Covariates)",
    )

    if cf_lower is not None and cf_upper is not None:
        covered = (tau_true >= cf_lower) & (tau_true <= cf_upper)
        width = cf_upper - cf_lower
        cov_rate = float(covered.mean())
        print(
            f"\n[Causal Forest OOF Coverage] empirical={cov_rate:.4f} | "
            f"mean_width={width.mean():.4f}"
        )
        _export_both(
            plot_ci_width_vs_tau,
            "interval_width_vs_tau",
            point_est=oof_preds["Causal Forest"],
            width=width,
            empirical_coverage=cov_rate,
        )

    value_rec, cost, budget = calibrate_basel_proxy(data["loan_amount"].to_numpy())
    policy_df = compare_policies(
        tau_best, tau_true, data["base_risk"].to_numpy(), value_rec, cost, budget
    )
    policy_df.to_csv(out_dir / "policy_comparison_oof.csv", index=False)
    print("\n--- Economic Policy Comparison (OOF) ---\n", policy_df.to_string(index=False))

    alloc = optimal_allocation(tau_best, value_rec, cost, budget)
    treat_mask = alloc["treat"].to_numpy()

    audits = [
        ("region_rating", None, None),
        ("age_years", [18, 30, 45, 60, 100], ["18-30", "31-45", "46-60", "60+"]),
    ]
    for col, bins, labels in audits:
        audit = audit_treatment_allocation_fairness(
            data, treat_mask, tau_best, col, bins=bins, labels=labels
        )
        audit.by_group.to_csv(out_dir / f"fairness_audit_{col}.csv", index=False)
        print(
            f"\n[Fairlearn Audit: {col}] DP_diff={audit.demographic_parity_diff} | "
            f"DP_ratio={audit.demographic_parity_ratio} | "
            f"passes_80pct={audit.passes_four_fifths_rule}"
        )

    sv, _ = shap_values_for_tau(X_df, tau_best, random_state=RANDOM_STATE)
    imp = mean_abs_shap_importance(X_df, sv)
    imp.to_csv(out_dir / "shap_importance_hc.csv", index=False)
    _export_both(
        plot_causal_shap_bar,
        "shap_layer_a_home_credit",
        importance_df=imp,
        dataset_label="Home Credit (Layer A)",
        estimator_name=best_name,
    )


def run_diagnostics(n_splits: int = 5) -> None:
    """Section 4.4: Compare DR-Learner & R-Learner before vs. after [0.02, 0.98] trimming."""
    out_dir = RESULTS_ROOT / "home_credit_semisynthetic" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_home_credit()
    data = simulate_on_covariates(raw_df, seed=RANDOM_STATE)
    X = data[FEATURE_COLS_HC].to_numpy()
    W, Y, tau_true = data["W"].to_numpy(), data["Y"].to_numpy(), data["tau_true"].to_numpy()

    ps_model = LogisticRegression(max_iter=2000).fit(X, W)
    e_hat = ps_model.predict_proba(X)[:, 1]
    _export_both(plot_propensity_histogram, "propensity_histogram", e_hat=e_hat)

    variants = [
        ("DR-Learner (untrimmed, 1e-6)", partial(fit_dr_learner, min_propensity=1e-6)),
        ("DR-Learner (trimmed, 0.02)", partial(fit_dr_learner, min_propensity=0.02)),
        ("R-Learner (untrimmed)", partial(fit_r_learner, clip_bounds=None)),
        ("R-Learner (trimmed, [0.02,0.98])", partial(fit_r_learner, clip_bounds=(0.02, 0.98))),
    ]
    rows = []
    for label, fn in variants:
        print(f"  -> {n_splits}-fold OOF diagnostic: {label}")
        oof = cross_val_predict_cate(
            label, fn, X, W, Y, n_splits=n_splits, random_state=RANDOM_STATE
        )
        rows.append(summarize_estimator(label, oof.tau_oof, tau_true))

    comp = pd.DataFrame(rows).set_index("estimator")
    comp.to_csv(out_dir / "dr_r_learner_before_after_oof.csv")
    print("\n" + comp.to_string())


def run_sensitivity(n_splits: int = 5, n_base: int = 50_000) -> None:
    """Section 4.7 (Figure 4): Three 1D sweeps (gamma3, sample size, treatment rate)."""
    out_dir = RESULTS_ROOT / "home_credit_semisynthetic" / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_full = load_home_credit()
    df_base = df_full.sample(n=min(n_base, len(df_full)), random_state=RANDOM_STATE).reset_index(
        drop=True
    )

    sweep_estimators = {
        "S-Learner": fit_s_learner,
        "X-Learner": fit_x_learner,
        "Causal Forest": fit_causal_forest,
    }

    def _eval_point(df_in: pd.DataFrame, gamma3: float, intercept_shift: float) -> dict[str, float]:
        sim = simulate_on_covariates(
            df_in, seed=RANDOM_STATE, gamma3=gamma3, intercept_shift=intercept_shift
        )
        X_in = sim[FEATURE_COLS_HC].to_numpy()
        W_in = sim["W"].to_numpy()
        Y_in = sim["Y"].to_numpy()
        tau_in = sim["tau_true"].to_numpy()

        metrics: dict[str, float] = {
            "treatment_rate": float(W_in.mean()),
            "simulated_ATE": float(tau_in.mean()),
        }
        for name, fn in sweep_estimators.items():
            oof = cross_val_predict_cate(
                name, fn, X_in, W_in, Y_in, n_splits=n_splits, random_state=RANDOM_STATE
            )
            s = summarize_estimator(name, oof.tau_oof, tau_in)
            metrics[f"{name}_RMSE"] = float(s["RMSE"])
            metrics[f"{name}_bias"] = float(s["bias"])
        return metrics

    print("[Sensitivity A] Sweeping interaction strength gamma3...")
    res_a = pd.DataFrame(
        [
            {"gamma3": g3, **_eval_point(df_base, gamma3=g3, intercept_shift=0.0)}
            for g3 in [0.0, 0.7, 1.4, 2.8, 4.2]
        ]
    )
    res_a.to_csv(out_dir / "sweep_gamma3_oof.csv", index=False)

    print("[Sensitivity B] Sweeping sample size n...")
    sizes = sorted({5_000, 20_000, 50_000, min(150_000, len(df_full)), len(df_full)})
    res_b = pd.DataFrame(
        [
            {
                "n": n_sz,
                **_eval_point(
                    df_full.sample(n=n_sz, random_state=RANDOM_STATE).reset_index(drop=True),
                    gamma3=1.4,
                    intercept_shift=0.0,
                ),
            }
            for n_sz in sizes
        ]
    )
    res_b.to_csv(out_dir / "sweep_sample_size_oof.csv", index=False)

    print("[Sensitivity C] Sweeping treatment imbalance...")
    res_c = pd.DataFrame(
        [
            {"intercept_shift": sh, **_eval_point(df_base, gamma3=1.4, intercept_shift=sh)}
            for sh in [-2.0, -1.0, 0.0, 1.0, 2.0]
        ]
    )
    res_c.to_csv(out_dir / "sweep_treatment_imbalance_oof.csv", index=False)

    _export_both(
        plot_sensitivity_sweeps,
        "sweep_plots",
        res_gamma3=res_a,
        res_n=res_b,
        res_imbalance=res_c,
        estimator_names=list(sweep_estimators.keys()),
    )
    print(f"\nSaved sensitivity sweeps and Figure 4 to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal credit uplift experiments.")
    parser.add_argument(
        "--experiment",
        choices=["layer_b", "lending_club", "gmsc", "home_credit", "diagnostics", "sensitivity"],
        required=True,
    )
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    dispatch = {
        "layer_b": run_layer_b,
        "lending_club": run_lending_club,
        "gmsc": run_gmsc,
        "home_credit": run_home_credit,
        "diagnostics": run_diagnostics,
        "sensitivity": run_sensitivity,
    }
    dispatch[args.experiment](n_splits=args.folds)


if __name__ == "__main__":
    main()
