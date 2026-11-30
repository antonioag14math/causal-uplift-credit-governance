"""Publication-grade English visualization suite (dual PDF vector + 300-DPI PNG export)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _save_dual(fig: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_true_vs_estimated(
    tau_true: np.ndarray,
    tau_hat: np.ndarray,
    estimator_name: str,
    dataset_label: str,
    output_stem: Path,
    sample_size: int = 3000,
) -> None:
    """Figures 1 & 2: Estimated vs. true simulated CATE."""
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    n = len(tau_true)
    idx = np.random.default_rng(0).choice(n, size=min(sample_size, n), replace=False)
    ax.scatter(tau_true[idx], tau_hat[idx], s=6, alpha=0.35, color="#1f5a99", edgecolors="none")
    lims = [min(tau_true.min(), tau_hat.min()), max(tau_true.max(), tau_hat.max())]
    ax.plot(lims, lims, "r--", linewidth=1.2, label="Identity ($y = x$)")
    ax.set_xlabel(r"True $\tau(x)$ (semi-synthetic ground truth)")
    ax.set_ylabel(rf"Estimated $\hat{{\tau}}(x)$ — {estimator_name}")
    ax.set_title(f"{dataset_label}: Estimated vs. True CATE")
    ax.legend(frameon=False)
    _save_dual(fig, output_stem)


def plot_ci_width_vs_tau(
    point_est: np.ndarray,
    width: np.ndarray,
    empirical_coverage: float,
    output_stem: Path,
    sample_size: int = 5000,
) -> None:
    """Figure 3: Causal Forest 95% CI width vs. estimated effect."""
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    idx = np.random.default_rng(0).choice(
        len(point_est), size=min(sample_size, len(point_est)), replace=False
    )
    ax.scatter(point_est[idx], width[idx], s=5, alpha=0.30, color="#1f5a99", edgecolors="none")
    ax.set_xlabel(r"Estimated $\hat{\tau}(x)$ (Causal Forest)")
    ax.set_ylabel("95% Confidence Interval Width")
    ax.set_title(
        f"95% CI Width vs. Estimated Effect (Empirical Coverage: {empirical_coverage:.1%})"
    )
    _save_dual(fig, output_stem)


def plot_sensitivity_sweeps(
    res_gamma3: pd.DataFrame,
    res_n: pd.DataFrame,
    res_imbalance: pd.DataFrame,
    estimator_names: list[str],
    output_stem: Path,
) -> None:
    """Figure 4: Three-panel sensitivity sweep (interaction, sample size, treatment rate)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    for name in estimator_names:
        axes[0].plot(
            res_gamma3["gamma3"], res_gamma3[f"{name}_RMSE"], marker="o", linewidth=1.8, label=name
        )
        axes[1].plot(res_n["n"], res_n[f"{name}_RMSE"], marker="o", linewidth=1.8, label=name)
        axes[2].plot(
            res_imbalance["treatment_rate"],
            res_imbalance[f"{name}_RMSE"],
            marker="o",
            linewidth=1.8,
            label=name,
        )
    axes[0].set_xlabel(r"Interaction Strength ($\gamma_3$)")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("(A) Covariate Interaction")
    axes[1].set_xlabel(r"Sample Size ($n$)")
    axes[1].set_xscale("log")
    axes[1].set_title("(B) Sample Size")
    axes[2].set_xlabel("Treatment Rate")
    axes[2].set_title("(C) Treatment Imbalance")
    for ax in axes:
        ax.legend(fontsize=8.5, frameon=False)
    _save_dual(fig, output_stem)


def plot_qini_curves(
    curves_by_estimator: dict[str, pd.DataFrame],
    output_stem: Path,
) -> None:
    """Figure 5: Qini curves on Orange Belgium randomized churn dataset (Layer B)."""
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for name, curve in curves_by_estimator.items():
        ax.plot(curve["fraction_treated"], curve["qini"], linewidth=1.6, label=name)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlabel("Fraction of Portfolio Treated")
    ax.set_ylabel("Cumulative Incremental Gain (Qini)")
    ax.set_title("Qini Curves — Orange Belgium Churn (Layer B, Randomized)")
    ax.legend(fontsize=8.5, frameon=False)
    _save_dual(fig, output_stem)


def plot_propensity_overlap(
    e_hat: np.ndarray,
    W: np.ndarray,
    output_stem: Path,
    log_scale_x: bool = False,
) -> None:
    """Figure 6: Propensity score overlap by treatment group (Lending Club)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    n_t = int(W.sum())
    n_c = int((W == 0).sum())
    if log_scale_x:
        lo = max(float(e_hat.min()), 1e-4)
        hi = min(float(e_hat.max()), 0.999)
        bins: np.ndarray | int = np.geomspace(lo, max(hi, lo * 10.0), 40)
    else:
        bins = 40
    ax.hist(e_hat[W == 1], bins=bins, alpha=0.6, density=True, label=f"Treated (n={n_t:,})")
    ax.hist(e_hat[W == 0], bins=bins, alpha=0.6, density=True, label=f"Control (n={n_c:,})")
    if log_scale_x:
        ax.set_xscale("log")
    ax.set_xlabel(r"Calibrated Propensity Score $\hat{e}(x) = \hat{P}(W=1 \mid X)$")
    ax.set_ylabel("Density")
    ax.set_title("Propensity Score Overlap (Assumption 3 — Lending Club)")
    ax.legend(frameon=False)
    _save_dual(fig, output_stem)


def plot_propensity_histogram(e_hat: np.ndarray, output_stem: Path) -> None:
    """Diagnostic histogram of estimated propensity scores on Home Credit (Section 4.4)."""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.hist(e_hat, bins=60, color="#1f5a99", alpha=0.8)
    ax.axvline(
        0.02, color="red", linestyle="--", linewidth=1.1, label="Clipping bounds [0.02, 0.98]"
    )
    ax.axvline(0.98, color="red", linestyle="--", linewidth=1.1)
    ax.set_xlabel(r"Estimated Propensity Score $\hat{e}(x)$")
    ax.set_ylabel("Frequency")
    ax.set_title("Home Credit Propensity Score Distribution & Trimming Bounds")
    ax.legend(frameon=False)
    _save_dual(fig, output_stem)


def plot_causal_shap_bar(
    importance_df: pd.DataFrame,
    dataset_label: str,
    estimator_name: str,
    output_stem: Path,
    top_k: int = 12,
) -> None:
    """Top-k mean |SHAP| drivers of treatment-effect heterogeneity tau_hat(x)."""
    top = importance_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f5a99")
    ax.set_xlabel(r"Mean $|\phi_j(x)|$ on $\hat{\tau}(x)$")
    ax.set_title(f"Causal SHAP Importance — {dataset_label} ({estimator_name})")
    _save_dual(fig, output_stem)
