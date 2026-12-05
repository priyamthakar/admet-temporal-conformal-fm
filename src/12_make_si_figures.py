#!/usr/bin/env python3
"""Render Supporting Information figures (figS1–figS3) for Project 2."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import kendalltau, rankdata

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
OUT_DIR = PROJECT_ROOT / "outputs" / "figures"

DPI = 300
INK, MUTED, GRID = "#243246", "#526275", "#DCE2E9"
BLUE, ORANGE, GREEN, PURPLE, SKY, VERMILION, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#333333"
)
NOMINAL = 0.90
THROUGHPUT = (0.50, 0.70, 0.85, 1.00)

FAMILIES = {
    "lgbm": ("LightGBM", BLUE, "o"),
    "catboost": ("CatBoost", ORANGE, "s"),
    "chemprop_v2": ("Chemprop v2", GREEN, "^"),
    "chemberta2": ("ChemBERTa-2", PURPLE, "D"),
    "molformer_xl": ("MoLFormer-XL", SKY, "v"),
    "unimol2": ("Uni-Mol2", VERMILION, "P"),
    "minimol": ("MiniMol", BLACK, "X"),
}

CONFORMAL_METHODS = {
    "standard_split": ("Standard split", BLUE, "o"),
    "tanimoto_mondrian": ("Tanimoto Mondrian", ORANGE, "s"),
    "emb_mahalanobis_weighted": ("Mahalanobis weighting", GREEN, "^"),
    "emb_density_ratio_weighted": ("Density-ratio weighting", PURPLE, "D"),
    "online_aci_batched": ("Batched ACI", BLACK, "X"),
    "online_aci": ("Online ACI", VERMILION, "P"),
}


def configure_plots():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#9CAABB", "axes.linewidth": 0.65,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlesize": 10, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
        "legend.fontsize": 7, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "pdf.fonttype": 42, "figure.dpi": DPI, "savefig.dpi": DPI,
    })


def endpoint_label(task: str) -> str:
    for prefix in ("chembl_", "biogen_"):
        task = task.removeprefix(prefix)
    return task.replace("_", " ")


def panel(ax, letter: str, title: str, subtitle: str | None = None):
    ax.set_title(f"{letter}   {title}", loc="left", pad=21 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7, va="bottom")


def save(fig, directory: Path, name: str):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_figs1(r2_checks: dict) -> plt.Figure:
    """Figure S1: Per-endpoint strict temporal coverage caterpillar & calibration error."""
    cal_err = r2_checks["per_endpoint_calibration_error_tests"]
    methods_plot = [
        "standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted",
        "online_aci_batched", "online_aci",
    ]
    endpoints = sorted(
        cal_err["standard_split"]["per_endpoint_coverage"].keys(),
        key=lambda t: cal_err["standard_split"]["per_endpoint_coverage"][t],
    )
    y = np.arange(len(endpoints))

    fig, (ax_cov, ax_err) = plt.subplots(
        1, 2, figsize=(9.2, 4.9), width_ratios=(1.65, 1.0), layout="constrained"
    )
    panel(
        ax_cov, "A", "Per-endpoint strict temporal coverage",
        "11 ChEMBL 37 endpoints · pred_std-normalized ensemble residuals · 90% nominal target",
    )
    ax_cov.axvspan(0.88, 0.92, color=GRID, alpha=0.35, zorder=0)
    ax_cov.axvline(NOMINAL, color=MUTED, ls="--", lw=1.0, zorder=1)

    offsets = np.linspace(-0.22, 0.22, len(methods_plot))
    for i, ep in enumerate(endpoints):
        vals = [cal_err[m]["per_endpoint_coverage"][ep] for m in methods_plot]
        ax_cov.plot([min(vals), max(vals)], [i, i], color=GRID, lw=1.1, zorder=1)

    for idx, m in enumerate(methods_plot):
        label, color, marker = CONFORMAL_METHODS[m]
        covs = [cal_err[m]["per_endpoint_coverage"][ep] for ep in endpoints]
        ax_cov.scatter(
            covs, y + offsets[idx], color=color, marker=marker, s=36,
            edgecolor="white", linewidth=0.4, label=label, zorder=3,
        )

    ax_cov.set(
        yticks=y,
        yticklabels=[endpoint_label(t) for t in endpoints],
        ylim=(len(endpoints) - 0.5, -0.5),
        xlim=(0.815, 0.955),
        xlabel="Empirical coverage",
    )
    ax_cov.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_cov.grid(axis="x")
    ax_cov.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3,
        columnspacing=0.9, handletextpad=0.3,
    )

    # Panel B: Per-endpoint |cov_e - 0.90| calibration error reduction
    all_methods = [
        "standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted",
        "emb_density_ratio_weighted", "online_aci_batched", "online_aci",
    ]
    panel(
        ax_err, "B", "Per-endpoint calibration error |cov - 90%|",
        "Mean & 95% endpoint bootstrap CI across 11 endpoints",
    )
    ym = np.arange(len(all_methods))
    for idx, m in enumerate(all_methods):
        rec = cal_err[m]
        _, color, marker = CONFORMAL_METHODS[m]
        mean_e = rec["mean_abs_err"]
        lo, hi = rec["abs_err_ci95"]
        ep_vals = list(rec["per_endpoint_abs_err"].values())
        ax_err.scatter(ep_vals, np.full(len(ep_vals), idx) + np.linspace(-0.12, 0.12, len(ep_vals)),
                       color=color, alpha=0.22, s=16, zorder=1)
        ax_err.errorbar(
            mean_e, idx, xerr=[[max(0.0, mean_e - lo)], [max(0.0, hi - mean_e)]],
            color=color, marker=marker, ms=6, elinewidth=1.4, capsize=2.5, zorder=4,
        )
        p_note = ""
        if "delta_abs_err_vs_standard" in rec:
            p = rec["delta_abs_err_vs_standard"]["wilcoxon_pvalue"]
            if p < 0.01:
                p_note = f" (p={p:.4f})"
        ax_err.text(
            max(hi, mean_e) + 0.0025, idx, f"{mean_e:.2%}{p_note}",
            va="center", ha="left", fontsize=6.8, color=INK,
        )

    ax_err.set(
        yticks=ym,
        yticklabels=[CONFORMAL_METHODS[m][0] for m in all_methods],
        ylim=(len(all_methods) - 0.5, -0.5),
        xlim=(-0.002, 0.068),
        xlabel="Absolute endpoint coverage error",
    )
    ax_err.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax_err.grid(axis="x")
    return fig


def make_figs2(utility: pd.DataFrame) -> plt.Figure:
    """Figure S2: Score = absolute selective abstention & score-regime comparison."""
    run_cols = ["task_id", "regime", "model_family", "recipe"]
    sub = utility[
        (utility["prediction"] == "ensemble")
        & utility["task_id"].str.startswith("chembl_")
        & utility["method_alias_of"].isna()
        & utility["throughput"].isin(THROUGHPUT)
    ].copy()
    gamma = sub["gamma"].to_numpy(dtype=float, na_value=np.nan)
    keep_aci = (~sub["method"].isin(["online_aci", "online_aci_batched"])) | np.isclose(gamma, 0.05)
    sub = sub[keep_aci & sub["method"].isin(CONFORMAL_METHODS)].copy()

    # Average across embedding spaces per run, match all 6 methods
    cells = sub.groupby([*run_cols, "score", "method", "throughput"], as_index=False)[["mae", "rmse"]].mean()
    full = cells[cells["throughput"] == 1.0].set_index([*run_cols, "score", "method"])[["mae", "rmse"]]
    comp = cells.join(full, on=[*run_cols, "score", "method"], rsuffix="_full")
    comp["mae"] = comp["mae"] / comp["mae_full"].where(comp["mae_full"] > 0)
    comp["rmse"] = comp["rmse"] / comp["rmse_full"].where(comp["rmse_full"] > 0)

    # Panel A: score=absolute temporal curves
    abs_temp = comp[(comp["regime"] == "temporal") & (comp["score"] == "absolute")]
    ep_abs = abs_temp.groupby(["task_id", "method", "throughput"])[["mae", "rmse"]].mean().reset_index()
    means_abs = ep_abs.groupby(["method", "throughput"])[["mae", "rmse"]].mean()

    # Panel B: 50% throughput MAE across regimes & scores
    p50 = comp[comp["throughput"] == 0.5].groupby(["task_id", "regime", "score", "method"])["mae"].mean().reset_index()
    means_50 = p50.groupby(["regime", "score", "method"])["mae"].mean()

    fig = plt.figure(figsize=(9.2, 5.8), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=(1.0, 0.14, 1.05))
    ax_mae, ax_rmse = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[2, :])

    panel(ax_mae, "A", "Strict temporal abstention (MAE, score = absolute)",
          "Unnormalized 5-seed ensemble residuals: Standard split is constant (100%)")
    panel(ax_rmse, "B", "Strict temporal abstention (RMSE, score = absolute)",
          "Mahalanobis shifts rank ordering via local covariate distance")

    for ax, metric in ((ax_mae, "mae"), (ax_rmse, "rmse")):
        for m, (label, color, marker) in CONFORMAL_METHODS.items():
            if m in means_abs.index.get_level_values(0):
                vals = means_abs.loc[m, metric].reindex(THROUGHPUT)
                ax.plot(THROUGHPUT, vals, color=color, marker=marker, lw=1.3, ms=4.5, label=label, alpha=0.9)
        ax.axhline(1.0, color=MUTED, ls="--", lw=0.85, zorder=0)
        ax.set(
            xlim=(0.46, 1.04), xticks=THROUGHPUT, xlabel="Compound throughput",
            ylabel=f"{metric.upper()} (% of full-throughput)",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.grid(axis="y")

    leg_ax = fig.add_subplot(gs[1, :])
    leg_ax.set_axis_off()
    handles, labels = ax_mae.get_legend_handles_labels()
    leg_ax.legend(handles, labels, loc="center", ncols=6, columnspacing=0.9, handletextpad=0.35)

    panel(
        ax_bar, "C", "Error reduction at 50% throughput: epistemic pred_std vs. absolute residuals",
        "Lower bar = stronger error reduction when abstaining on the widest 50% of intervals",
    )
    reg_order = ["random", "scaffold", "temporal"]
    reg_names = {"random": "Random", "scaffold": "Scaffold", "temporal": "Strict temporal"}
    methods_b = [
        "standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted",
        "emb_density_ratio_weighted", "online_aci_batched", "online_aci",
    ]
    x_groups = np.arange(len(reg_order) * 2)
    bar_w = 0.12
    offsets = np.linspace(-2.5 * bar_w, 2.5 * bar_w, len(methods_b))
    for i_m, m in enumerate(methods_b):
        _, color, _ = CONFORMAL_METHODS[m]
        heights = []
        for reg in reg_order:
            for sc in ("pred_std_normalized", "absolute"):
                heights.append(means_50.get((reg, sc, m), np.nan))
        ax_bar.bar(x_groups + offsets[i_m], heights, width=bar_w * 0.92, color=color, alpha=0.88, label=CONFORMAL_METHODS[m][0])

    ax_bar.axhline(1.0, color=MUTED, ls="--", lw=0.85)
    ax_bar.set_xticks(
        x_groups,
        [f"{reg_names[r]}\n({'pred_std' if s == 'pred_std_normalized' else 'absolute'})"
         for r in reg_order for s in ("pred_std_normalized", "absolute")],
        fontsize=7.2,
    )
    ax_bar.set(ylim=(0.88, 1.06), ylabel="MAE at 50% throughput (% of full)")
    ax_bar.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_bar.grid(axis="y")
    return fig


def make_figs3(leaderboard: pd.DataFrame, cpr: pd.DataFrame) -> plt.Figure:
    """Figure S3: Biogen internal Random vs. Scaffold leaderboard & conformal summary."""
    bio_lb = leaderboard[
        (leaderboard["prediction"] == "ensemble")
        & leaderboard["task_id"].str.startswith("biogen_")
        & leaderboard["regime"].isin(["random", "scaffold"])
    ].copy()
    fam_rmse = bio_lb.groupby(["task_id", "regime", "model_family"])["rmse"].mean().reset_index()
    piv = fam_rmse.pivot(index=["task_id", "model_family"], columns="regime", values="rmse").dropna()
    tasks = sorted(piv.index.get_level_values("task_id").unique())

    fig, (ax_lb, ax_conf) = plt.subplots(
        1, 2, figsize=(9.4, 4.9), width_ratios=(1.2, 1.05), layout="constrained"
    )
    panel(
        ax_lb, "A", "Biogen internal ADME: Random vs. Scaffold RMSE",
        "6 Fang et al. (JCIM 2023) endpoints · family-mean ensemble RMSE + Kendall τ",
    )
    y = np.arange(len(tasks))
    offsets = np.linspace(-0.24, 0.24, len(FAMILIES))
    for i, tid in enumerate(tasks):
        sub_t = piv.loc[tid]
        tau = kendalltau(rankdata(sub_t["random"]), rankdata(sub_t["scaffold"])).statistic
        ax_lb.text(1.03, i, f"τ={tau:+.2f}", va="center", ha="left", fontsize=6.8, color=MUTED)
        for j, (fam, (flabel, color, marker)) in enumerate(FAMILIES.items()):
            if fam in sub_t.index:
                r_val, s_val = sub_t.loc[fam, "random"], sub_t.loc[fam, "scaffold"]
                ax_lb.plot([r_val, s_val], [i + offsets[j], i + offsets[j]], color=color, lw=1.0, alpha=0.55)
                ax_lb.scatter(r_val, i + offsets[j], facecolor="white", edgecolor=color, marker=marker, s=30, zorder=3)
                ax_lb.scatter(s_val, i + offsets[j], color=color, marker=marker, s=30, zorder=4)

    ax_lb.set(
        yticks=y,
        yticklabels=[endpoint_label(t) for t in tasks],
        ylim=(len(tasks) - 0.5, -0.5),
        xlim=(0.30, 1.12),
        xlabel="Test RMSE (log10 endpoint units)",
    )
    ax_lb.grid(axis="x")
    fam_handles = [
        Line2D([], [], color=c, marker=mk, linestyle="none", ms=5, label=lbl)
        for lbl, c, mk in FAMILIES.values()
    ] + [
        Line2D([], [], color=INK, marker="o", markerfacecolor="white", linestyle="none", ms=5, label="Random (open)"),
        Line2D([], [], color=INK, marker="o", linestyle="none", ms=5, label="Scaffold (filled)"),
    ]
    ax_lb.legend(handles=fam_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3, columnspacing=0.8, handletextpad=0.3)

    # Panel B: Biogen Scaffold conformal coverage & width across non-sequential methods
    bio_cpr = cpr[
        (cpr["prediction"] == "ensemble")
        & cpr["task_id"].str.startswith("biogen_")
        & (cpr["regime"] == "scaffold")
        & (cpr["score"] == "pred_std_normalized")
        & cpr["method_alias_of"].isna()
        & cpr["method"].isin(["standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted", "emb_density_ratio_weighted"])
    ].copy()
    run_means = bio_cpr.groupby(["task_id", "model_family", "recipe", "method"], as_index=False)[
        ["coverage", "ood_bin_coverage", "mean_interval_width_normalized"]
    ].mean()
    ep_means = run_means.groupby(["task_id", "method"], as_index=False)[
        ["coverage", "ood_bin_coverage", "mean_interval_width_normalized"]
    ].mean()
    summary = ep_means.groupby("method")[["coverage", "ood_bin_coverage", "mean_interval_width_normalized"]].mean()
    m_order = ["standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted", "emb_density_ratio_weighted"]

    panel(
        ax_conf, "B", "Biogen Scaffold conformal coverage & width",
        "Non-sequential wrappers · 6 Biogen endpoints · pred_std-scaled",
    )
    ax_conf.axvline(NOMINAL, color=MUTED, ls="--", lw=0.95, zorder=1)
    yc = np.arange(len(m_order))
    ylabels = []
    for idx, m in enumerate(m_order):
        label, color, marker = CONFORMAL_METHODS[m]
        ov, ood, wid = summary.loc[m]
        ax_conf.plot([ov, ood], [idx, idx], color=color, lw=1.3, alpha=0.6)
        ax_conf.scatter(ov, idx, color=color, marker=marker, s=46, zorder=3)
        ax_conf.scatter(ood, idx, facecolor="white", edgecolor=color, marker=marker, s=46, zorder=3)
        ylabels.append(f"{label}\nWidth {wid:.2f} SD")
    ax_conf.set(
        yticks=yc,
        yticklabels=ylabels,
        ylim=(len(m_order) - 0.55, -0.55),
        xlim=(0.86, 0.96),
        xlabel="Empirical coverage",
    )
    ax_conf.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_conf.grid(axis="x")
    ax_conf.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=INK, label="Overall"),
            Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white", label="Lowest Tanimoto tertile"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2,
    )
    return fig


def main() -> None:
    configure_plots()
    r2_checks = json.loads((ANALYSIS_DIR / "reviewer2_supplemental_checks.json").read_text(encoding="utf-8"))
    utility = pd.read_csv(ANALYSIS_DIR / "abstention_utility.csv", low_memory=False)
    leaderboard = pd.read_csv(ANALYSIS_DIR / "leaderboard_summary.csv")
    cpr = pd.read_csv(ANALYSIS_DIR / "conformal_results_per_run.csv", low_memory=False)

    save(make_figs1(r2_checks), OUT_DIR, "figS1_per_endpoint_coverage_caterpillar")
    save(make_figs2(utility), OUT_DIR, "figS2_absolute_score_abstention")
    save(make_figs3(leaderboard, cpr), OUT_DIR, "figS3_biogen_internal_random_vs_scaffold")
    print("Generated figS1, figS2, figS3 (PNG + PDF) in", OUT_DIR)


if __name__ == "__main__":
    main()
