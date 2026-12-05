#!/usr/bin/env python3
"""Render four JCIM figures from a split manifest and the output tables of step 08."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import kendalltau, wilcoxon

DPI = 300
INK, MUTED, GRID = "#243246", "#526275", "#DCE2E9"
BLUE, ORANGE, GREEN, PURPLE, SKY, VERMILION, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#333333"
)
REGIMES = ("random", "scaffold", "temporal")
REGIME_LABELS = dict(zip(REGIMES, ("Random", "Scaffold", "Strict temporal")))
REGIME_STYLES = tuple(zip((BLUE, ORANGE, GREEN), ("o", "s", "D")))
FAMILIES = {
    "lgbm": "LightGBM", "catboost": "CatBoost", "chemprop_v2": "Chemprop v2",
    "chemberta2": "ChemBERTa-2", "molformer_xl": "MoLFormer-XL",
    "unimol2": "Uni-Mol2", "minimol": "MiniMol",
}
FAMILY_STYLES = tuple(zip(
    (BLUE, ORANGE, GREEN, PURPLE, SKY, VERMILION, BLACK), ("o", "s", "^", "D", "v", "P", "X")
))
RECIPES = {
    "ecfp_rdkit": "ECFP4 + RDKit", "dmpnn": "D-MPNN", "dmpnn_rdkit": "D-MPNN + RDKit",
    "frozen_mlp": "Frozen MLP", "frozen_fusion_lgbm": "Frozen fusion",
    "lora": "LoRA", "full_ft": "Full fine-tuning",
}
METHODS = {
    "standard_split": ("Standard split [Inductive]", BLUE, "o"),
    "tanimoto_mondrian": ("Tanimoto Mondrian [Inductive]", ORANGE, "s"),
    "emb_mahalanobis_weighted": ("Mahalanobis weighting [Inductive]", GREEN, "^"),
    "emb_density_ratio_weighted": ("Density-ratio [Unlabeled target]", PURPLE, "D"),
    "online_aci_batched": ("Batched ACI [Doc.-batch labels]", BLACK, "X"),
    "online_aci": ("Online ACI [Immediate upper bound]", VERMILION, "P"),
}
INDUCTIVE_METHODS = ("standard_split", "tanimoto_mondrian", "emb_mahalanobis_weighted")
ACI_METHODS = ("online_aci", "online_aci_batched")
BASELINE = "standard_split"
RUN = ["task_id", "regime", "model_family", "recipe"]
COVERAGE = ["coverage", "ood_bin_coverage"]
WIDTH = "mean_interval_width_normalized"
WORST_GAP = "worst_bin_cov_gap"
UNBOUNDED = "unbounded_interval_frac"
INTERVAL_ALIASES = {
    WORST_GAP: ("worst_tanimoto_tertile_cov_gap", "worst_bin_coverage_gap"),
    UNBOUNDED: ("unbounded_fraction",),
}
SCORE = "pred_std_normalized"
ACI_GAMMA = 0.05
NOMINAL = 0.90
THROUGHPUT = (0.50, 0.70, 0.85, 1.00)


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


def read_csv(directory, name, columns, optional=()):
    file = directory / f"{name}.csv"
    selected = set(columns).union(optional)
    data = pd.read_csv(file, usecols=lambda c: c in selected)
    missing = set(columns).difference(data.columns)
    if missing:
        raise ValueError(f"{file} is missing columns: {', '.join(sorted(missing))}")
    return data


def read_analysis_table(directory, name, columns, transfer_dir, keys, optional=()):
    shared = read_csv(directory, name, columns, optional)
    if transfer_dir is None or not (transfer_dir / f"{name}.csv").is_file():
        return shared
    separate = read_csv(transfer_dir, name, columns, optional)
    separate = separate[transfer_mask(separate) & separate["prediction"].eq("ensemble")]
    if separate.empty:
        return shared
    shared_transfer = transfer_mask(shared) & shared["prediction"].eq("ensemble")
    transfer = pd.concat([separate, shared[shared_transfer]]).drop_duplicates(keys)
    return pd.concat([shared[~shared_transfer], transfer], ignore_index=True)


def endpoint_label(task):
    for prefix in ("chembl_", "biogen_"):
        task = task.removeprefix(prefix)
    return task.replace("_", " ")


def temporal_chembl(frame):
    return frame[frame["task_id"].str.startswith("chembl_") & frame["regime"].eq("temporal")]


def panel(ax, letter, title, subtitle=None):
    ax.set_title(f"{letter}   {title}", loc="left", pad=21 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=7, va="bottom")


def empty_panel(ax, message):
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=MUTED)


def save(fig, directory, name):
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def figure_shift(manifest, leaderboard, inversion):
    similarity = pd.DataFrame(manifest["splits"].values())
    similarity = similarity[similarity["task_id"].str.startswith("chembl_")]
    similarity = similarity.pivot(index="task_id", columns="regime", values="median_max_tan_test")
    similarity = similarity.reindex(columns=REGIMES).sort_values("temporal", ascending=False)
    fig, (shift, ranks) = plt.subplots(
        1, 2, figsize=(8.5, max(4.7, 2.6 + 0.19 * len(similarity))),
        width_ratios=(1.0, 1.23), layout="constrained",
    )
    panel(shift, "A", "Chemical shift by endpoint", "ChEMBL 37 test compounds")
    if similarity.empty:
        empty_panel(shift, "No ChEMBL split similarity data")
    else:
        positions = np.arange(len(similarity))
        for position, (_, values) in zip(positions, similarity.iterrows()):
            shift.plot([values.min(), values.max()], [position, position], color=GRID, lw=1.2)
        for index, (regime, (color, marker)) in enumerate(zip(REGIMES, REGIME_STYLES)):
            shift.scatter(similarity[regime], positions + (index - 1) * 0.17,
                          color=color, marker=marker, s=23, label=REGIME_LABELS[regime], zorder=3)
        shift.set(yticks=positions, yticklabels=[endpoint_label(t) for t in similarity.index],
                  ylim=(len(positions) - 0.5, -0.5), xlabel="Median maximum Tanimoto to training set")
        shift.xaxis.set_major_locator(MaxNLocator(5))
        shift.grid(axis="x")
        shift.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3,
                     columnspacing=0.9, handletextpad=0.25)

    rows = leaderboard[leaderboard["task_id"].str.startswith("chembl_")]
    model_rmse = rows.pivot(index=["task_id", "model_family", "recipe"], columns="regime",
                           values="rmse").reindex(columns=REGIMES).dropna()
    family_rmse = model_rmse.groupby(level=["task_id", "model_family"]).mean()
    if family_rmse.empty:
        panel(ranks, "B", "Leaderboard trajectories")
        empty_panel(ranks, "No predictions matched across all three splits")
        return fig
    endpoint_ranks = family_rmse.groupby(level="task_id").rank()
    family_counts = family_rmse.groupby(level="task_id").size()
    n_families = family_rmse.index.get_level_values("model_family").nunique()
    percentile = not family_counts.eq(n_families).all()
    if percentile:
        eligible = family_counts[family_counts > 1]
        if not eligible.empty:
            endpoint_ranks = endpoint_ranks.loc[eligible.index]
            endpoint_ranks = endpoint_ranks.sub(1).div(eligible.sub(1), axis="index", level="task_id")
        else:
            # Ranks from single-family endpoints cannot establish ordering.
            panel(ranks, "B", "Leaderboard trajectories")
            empty_panel(ranks, "No endpoint has multiple matched model families")
            return fig
    trajectories = endpoint_ranks.groupby(level="model_family").mean()
    roster = [family for family in FAMILIES if family in trajectories.index]
    roster.extend(trajectories.index.difference(roster))
    n_tasks = endpoint_ranks.index.get_level_values("task_id").nunique()
    panel(ranks, "B", "Leaderboard trajectories",
          f"{len(roster)} families · {n_tasks} endpoints · matched-recipe mean (MiniMol frozen; Uni-Mol2 FT 4/11)")
    for index, family in enumerate(roster):
        color, marker = FAMILY_STYLES[index % len(FAMILY_STYLES)]
        ranks.plot(range(3), trajectories.loc[family], color=color, marker=marker,
                   lw=1.6, ms=5, alpha=0.90, label=FAMILIES.get(family, family))
    ranks.set(xticks=range(3), xticklabels=REGIME_LABELS.values(), xlim=(-0.15, 2.15),
              ylabel="Mean endpoint family rank percentile" if percentile else "Mean endpoint family rank")
    if percentile:
        ranks.set_ylim(1.05, -0.05)
        ranks.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    else:
        low, high = trajectories.min().min(), trajectories.max().max()
        margin = max(0.35, 0.12 * (high - low))
        ranks.set_ylim(high + margin, low - margin)
        ranks.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ranks.grid(axis="y")
    ranks.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=min(3, len(roster)),
                 columnspacing=1.0, handletextpad=0.45)

    tau_rows = inversion[inversion["ranking_basis"].eq("ensemble_rmse")
                         & inversion["task_id"].isin(endpoint_ranks.index.get_level_values("task_id"))]
    median_tau = tau_rows.groupby(["regime_from", "regime_to"])["kendall_tau"].median()
    summary = []
    for first, second in combinations(REGIMES, 2):
        per_ep_tau = [
            kendalltau(grp[first], grp[second]).statistic
            for _, grp in endpoint_ranks.groupby(level="task_id")
            if len(grp) > 1
        ]
        family_tau = float(np.nanmedian(per_ep_tau)) if per_ep_tau else np.nan
        recipe_tau = median_tau.get((first, second), np.nan)
        name = f"{first.title()} → {second.title()}"
        summary.append(f"{name:<20}  {signed_value(family_tau):>11}   {signed_value(recipe_tau):>12}")
    header = f"{'Kendall τ':<20}  {'Med. family':>11}   {'Med. config.':>12}"
    ranks.text(0.5, -0.34, "\n".join([header, *summary]), transform=ranks.transAxes,
               va="top", ha="center", fontsize=6.8, color=MUTED, family="DejaVu Sans Mono")
    return fig


def signed_value(value):
    return f"{value:+.2f}" if np.isfinite(value) else "NA"


def recipe_intervals(brittleness):
    if brittleness.empty:
        return []
    field = "mean_relative_rmse_degradation"
    rows = brittleness[
        brittleness["regime_from"].eq("random") & brittleness["regime_to"].eq("temporal")
        & brittleness["ranking_basis"].eq("ensemble_rmse") & np.isfinite(brittleness[field])
    ]
    rng = np.random.default_rng(42)
    result = []
    for recipe, values in rows.groupby("recipe"):
        means = values.groupby("task_id")[field].mean().to_numpy()
        draws = rng.choice(means, size=(4000, len(means)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        result.append((recipe, means.mean(), low, high))
    return result


def figure_recipes(leaderboard, brittleness):
    rows = temporal_chembl(leaderboard)
    metrics = rows.pivot(index=["model_family", "recipe"], columns="task_id", values=["rmse", "r2"])
    if not metrics.empty:
        configs = sorted(metrics.index, key=lambda key: (
            list(FAMILIES).index(key[0]) if key[0] in FAMILIES else len(FAMILIES),
            key[0], tuple(RECIPES).index(key[1]) if key[1] in RECIPES else len(RECIPES), key[1],
        ))
        metrics = metrics.loc[configs]
    width = max(8.5, 2.5 + 0.47 * rows["task_id"].nunique())
    heat_height = max(2.6, 0.28 * len(metrics))
    fig, (change, heat) = plt.subplots(2, 1, figsize=(width, 3.0 + heat_height),
                                       height_ratios=(1.55, heat_height), layout="constrained")
    panel(change, "A", "Temporal vs. random RMSE by recipe",
          "Mean relative change and 95% endpoint bootstrap interval")
    estimates = recipe_intervals(brittleness)
    if not estimates:
        empty_panel(change, "No paired random and temporal recipe results")
    else:
        recipes = list(RECIPES)
        recipes.extend(sorted({row[0] for row in estimates}.difference(recipes)))
        for recipe, mean, low, high in estimates:
            index = recipes.index(recipe)
            change.vlines(index, low, high, color=BLUE, lw=1.3)
            change.hlines([low, high], index - 0.075, index + 0.075, color=BLUE, lw=1.1)
            change.scatter(index, mean, color=BLUE, s=24, zorder=3)
        change.axhline(0, color=MUTED, lw=0.9, ls="--")
        change.set(xticks=range(len(recipes)), xticklabels=[RECIPES.get(r, r) for r in recipes],
                   xlim=(-0.5, len(recipes) - 0.5), ylabel="RMSE change")
        change.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        change.grid(axis="y")

    panel(heat, "B", "Strict temporal test performance",
          r"RMSE above $R^2$ · outline = lowest RMSE ($R^2_{\mathrm{OOS}}$ & Spearman $\rho$ in Table S3)")
    if metrics.empty:
        empty_panel(heat, "No strict temporal ensemble predictions")
    else:
        performance_heatmap(fig, heat, metrics)
    return fig


def performance_heatmap(fig, ax, metrics):
    rmse, r2 = metrics["rmse"], metrics["r2"]
    rank = rmse.rank(ascending=False).sub(1).div((rmse.count() - 1).clip(lower=1))
    rank = rank.mask(rmse.notna() & rmse.eq(rmse.min()), 1)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#F1F3F6")
    image = ax.imshow(rank, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="none")
    for col, task in enumerate(rmse):
        best = rmse[task].min()
        for row, rmse_value in enumerate(rmse[task]):
            if not np.isfinite(rmse_value):
                continue
            r2_value = r2[task].iloc[row]
            text = f"{rmse_value:.2f}\n{r2_value:.2f}" if np.isfinite(r2_value) else f"{rmse_value:.2f}\n–"
            is_best = rmse_value == best
            if is_best:
                ax.add_patch(Rectangle((col - 0.47, row - 0.46), 0.94, 0.92,
                                       edgecolor=INK, facecolor="none", lw=1.0))
            ax.text(col, row, text, ha="center", va="center", linespacing=0.96, fontsize=6.4,
                    color="white" if rank[task].iloc[row] < 0.53 else "#161F2C",
                    fontweight="bold" if is_best else "normal")
    labels = [f"{FAMILIES.get(family, family)} · {RECIPES.get(recipe, recipe)}"
              for family, recipe in rmse.index]
    ax.set_xticks(range(len(rmse.columns)), [endpoint_label(t) for t in rmse.columns],
                  rotation=48, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xticks(np.arange(len(rmse.columns) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.7)
    ax.tick_params(which="both", length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.65, aspect=26, pad=0.025, ticks=(0, 1))
    bar.ax.set_yticklabels(["Worst", "Best"])
    bar.set_label("Within-endpoint RMSE rank")
    bar.outline.set_visible(False)


def wrapper_rows(frame):
    rows = frame[frame["prediction"].eq("ensemble") & frame["score"].eq(SCORE)]
    rows = rows.assign(method=rows["method"].replace("rolling_aci", "online_aci"))
    gamma = rows["gamma"]
    default_batched = rows["method"].eq("online_aci_batched") & gamma.isna()
    selected_gamma = np.isclose(gamma.to_numpy(dtype=float, na_value=np.nan), ACI_GAMMA)
    aci_selected = ~rows["method"].isin(ACI_METHODS) | selected_gamma | default_batched
    return rows[rows["method"].isin(METHODS) & aci_selected]


def matched_wrappers(frame, metrics, extra=()):
    # Average embedding variants inside a run before matching wrappers and averaging endpoints.
    keys = [*RUN, *extra]
    cells = frame.groupby([*keys, "method"], as_index=False)[metrics].mean()
    method_counts = cells.groupby(keys)["method"].transform("size")
    return cells[method_counts.eq(cells["method"].nunique())]


def endpoint_means(frame, keys, metrics):
    by_endpoint = frame.groupby(["task_id", *keys])[metrics].mean()
    return by_endpoint.groupby(level=list(keys))[metrics].mean()


def coverage_axis(ax, values, direction="y"):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    lower = min(NOMINAL, finite.min()) if len(finite) else NOMINAL
    limit = max(0, min(0.84, lower - 0.035))
    if direction == "x":
        ax.axvline(NOMINAL, color=MUTED, ls="--", lw=0.9)
        ax.set_xlim(limit, 1.015)
        axis = ax.xaxis
    else:
        ax.axhline(NOMINAL, color=MUTED, ls="--", lw=0.9)
        ax.set_ylim(limit, 1.015)
        axis = ax.yaxis
    axis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))
    axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis=direction)


def plot_efficiency(ax, summary):
    points = summary.dropna(subset=["ood_bin_coverage", WIDTH])
    inductive_pts = points[points.index.isin(INDUCTIVE_METHODS)]
    finite_all = points[np.isfinite(points[WIDTH])]
    finite_ind = inductive_pts[np.isfinite(inductive_pts[WIDTH])].sort_values(
        [WIDTH, "ood_bin_coverage"], ascending=[True, False]
    )
    if not finite_ind.empty:
        best = finite_ind["ood_bin_coverage"].cummax().shift(fill_value=-np.inf)
        frontier = finite_ind[finite_ind["ood_bin_coverage"] > best]
        ax.plot(frontier[WIDTH], frontier["ood_bin_coverage"], color=MUTED,
                ls=":", lw=1, zorder=1)
    unbounded = points[np.isposinf(points[WIDTH])]
    if not unbounded.empty:
        right = finite_all[WIDTH].max() if not finite_all.empty else 0
        left = finite_all[WIDTH].min() if not finite_all.empty else 0
        gap = max(0.2, 0.22 * (right - left), 0.1 * right)
        edge = right + gap
        ax.set_xlim(max(0, left - gap / 2), edge + gap * 0.45)
        ticks = [tick for tick in MaxNLocator(4).tick_values(left, right) if left <= tick <= right]
        if not ticks and not finite_all.empty:
            ticks = [left]
        ax.set_xticks([*ticks, edge], [*(f"{value:.2g}" for value in ticks), "Unbounded"])
        ax.axvline(edge - gap / 2, color=GRID, lw=0.9)
    for method, point in points.iterrows():
        _, color, marker = METHODS[method]
        x = edge if method in unbounded.index else point[WIDTH]
        ax.scatter(x, point["ood_bin_coverage"], color=color, marker=marker,
                   edgecolor="white", linewidth=0.55, s=54, zorder=3)
    coverage_axis(ax, points["ood_bin_coverage"])
    ax.set(xlabel="Mean finite interval width / training SD", ylabel="Lowest-tertile coverage")
    if points.empty:
        ax.text(0.5, 0.4, "No matched width and coverage estimates",
                transform=ax.transAxes, ha="center", color=MUTED)


def matched_embeddings(rows):
    space = rows["embedding_space"].fillna("")
    frozen = rows[space.eq("frozen:" + rows["model_family"])][[*RUN, "method", "ood_bin_coverage"]]
    tuned = rows[space.eq("fine_tuned:" + rows["model_family"] + ":" + rows["recipe"])]
    keys = [*RUN, "method"]
    paired = frozen.merge(tuned[[*keys, "ood_bin_coverage"]], on=keys, suffixes=("_frozen", "_tuned")).dropna(
        subset=["ood_bin_coverage_frozen", "ood_bin_coverage_tuned"]
    )
    columns = ["ood_bin_coverage_frozen", "ood_bin_coverage_tuned"]
    n_runs = int(paired[RUN].drop_duplicates().shape[0]) if not paired.empty else 0
    n_ep = int(paired["task_id"].nunique()) if not paired.empty else 0
    pvals = {}
    for method, grp in paired.groupby("method"):
        ep = grp.groupby("task_id")[columns].mean()
        diff = (ep["ood_bin_coverage_tuned"] - ep["ood_bin_coverage_frozen"]).to_numpy(dtype=float)
        if len(diff) > 0 and np.any(diff != 0):
            pvals[method] = float(wilcoxon(diff).pvalue)
        else:
            pvals[method] = 1.0
    return endpoint_means(paired, ["method"], columns), n_runs, n_ep, pvals


def figure_conformal(intervals):
    rows = wrapper_rows(temporal_chembl(intervals)).copy()
    metrics = [*COVERAGE, WIDTH]
    for metric, aliases in INTERVAL_ALIASES.items():
        present = [column for column in (metric, *aliases) if column in rows]
        if present:
            values = rows[present[0]]
            for alias in present[1:]:
                values = values.combine_first(rows[alias])
            rows[metric] = values
            metrics.append(metric)
    paired = matched_wrappers(rows, metrics)
    methods = [method for method in METHODS if method in rows["method"].values]
    summary = endpoint_means(paired, ["method"], metrics).reindex(methods)
    embeddings, n_paired_runs, n_paired_ep, pvals = matched_embeddings(rows)
    fig = plt.figure(figsize=(8.8, 6.0 if not embeddings.empty else 4.6), layout="constrained")
    main_grid = fig.add_gridspec(
        2 if not embeddings.empty else 1, 2,
        height_ratios=(2.5, 1.2) if not embeddings.empty else (1,), width_ratios=(1.5, 1),
    )
    cov, efficiency = fig.add_subplot(main_grid[0, 0]), fig.add_subplot(main_grid[0, 1])
    panel(cov, "A", "Strict temporal coverage",
          f"{paired['task_id'].nunique()} matched endpoints · 90% target · calibration Tanimoto tertiles")
    panel(efficiency, "B", "Coverage and interval efficiency",
          "pred_std-scaled · finite intervals · dotted = inductive frontier")

    y = np.arange(len(methods))
    labels = []
    for index, method in enumerate(methods):
        label, color, marker = METHODS[method]
        overall, low = summary.loc[method, COVERAGE]
        cov.plot([overall, low], [index, index], color=color, alpha=0.55, lw=1.25)
        cov.scatter(overall, index, marker=marker, color=color, s=42, zorder=3)
        cov.scatter(low, index, marker=marker, facecolor="white", edgecolor=color, s=42, zorder=3)
        point = summary.loc[method]
        details = []
        gap = point.get(WORST_GAP, np.nan)
        unbounded = point.get(UNBOUNDED, np.nan)
        if np.isfinite(gap):
            details.append(f"Worst gap {gap:.1%}")
        if np.isfinite(unbounded) and unbounded > 0:
            details.append(f"{unbounded:.1%} unbounded")
        labels.append(f"{label}\n{' · '.join(details)}" if details else label)
    cov.set(yticks=y, yticklabels=labels, xlabel="Empirical coverage")
    if methods:
        cov.set_ylim(len(y) - 0.55, -0.55)
        for boundary in (2.5, 3.5):
            if boundary < len(y) - 0.5:
                cov.axhline(boundary, color=GRID, lw=0.9, ls="--", zorder=0)
    coverage_axis(cov, summary[COVERAGE], direction="x")
    cov.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=INK, label="Overall"),
        Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white",
               label="Lowest Tanimoto tertile"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    plot_efficiency(efficiency, summary)

    if not embeddings.empty:
        compare = fig.add_subplot(main_grid[1, :])
        p_txt = ", ".join(f"{METHODS[m][0].split(' [')[0]} p={pvals[m]:.2f}" for m in embeddings.index if m in pvals)
        panel(compare, "C", "Paired frozen and fine-tuned embeddings",
              f"{n_paired_runs} paired FT runs · {n_paired_ep} endpoints · seed-0 embeddings · Wilcoxon {p_txt}")
        for index, (method, values) in enumerate(embeddings.iterrows()):
            frozen, tuned = values
            _, color, marker = METHODS[method]
            compare.plot([frozen, tuned], [index, index], lw=1.3, color=color)
            compare.scatter(frozen, index, facecolor="white", edgecolor=color, marker=marker, s=43, zorder=3)
            compare.scatter(tuned, index, facecolor=color, edgecolor=color, marker=marker, s=43, zorder=3)
        compare.set(yticks=range(len(embeddings)),
                    yticklabels=[METHODS[m][0].split(" [")[0] for m in embeddings.index],
                    ylim=(len(embeddings) - 0.55, -0.55), xlabel="Lowest-tertile coverage")
        coverage_axis(compare, embeddings, direction="x")
        compare.legend(handles=[
            Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white", label="Frozen"),
            Line2D([], [], marker="o", linestyle="none", color=INK, label="Fine-tuned"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.34), ncols=2)
    return fig


def utility_curves(utility):
    metrics = ["mae", "rmse"]
    rows = wrapper_rows(temporal_chembl(utility))
    rows = rows[rows["throughput"].isin(THROUGHPUT)]
    paired = matched_wrappers(rows, metrics, extra=("throughput",))
    complete = paired.groupby(RUN)["throughput"].transform("nunique").eq(len(THROUGHPUT))
    paired = paired[complete]
    full = paired[paired["throughput"].eq(1)].set_index([*RUN, "method"])[metrics]
    comparison = paired.join(full, on=[*RUN, "method"], rsuffix="_full")
    for metric in metrics:
        reference = comparison[f"{metric}_full"]
        comparison[metric] = comparison[metric].div(reference.where(reference > 0))
    by_ep = comparison.groupby(["task_id", "method", "throughput"])[metrics].mean().reset_index()
    means = by_ep.groupby(["method", "throughput"])[metrics].mean()
    rng = np.random.default_rng(42)
    ci_lo = pd.DataFrame(index=means.index, columns=metrics, dtype=float)
    ci_hi = pd.DataFrame(index=means.index, columns=metrics, dtype=float)
    for (method, tp), grp in by_ep.groupby(["method", "throughput"]):
        for metric in metrics:
            vals = grp[metric].to_numpy(dtype=float)
            draws = rng.choice(vals, size=(4000, len(vals)), replace=True).mean(axis=1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            ci_lo.loc[(method, tp), metric] = lo
            ci_hi.loc[(method, tp), metric] = hi
    return means, ci_lo, ci_hi


def transfer_mask(frame):
    return frame["task_id"].str.startswith("transfer_", na=False) | frame["regime"].str.startswith("transfer_", na=False)


def external_or_biogen(leaderboard, intervals, utility):
    transfer_intervals = intervals[transfer_mask(intervals) & intervals["prediction"].eq("ensemble")]
    transfer_scores = leaderboard[transfer_mask(leaderboard)]
    transfer_full = utility[transfer_mask(utility) & utility["throughput"].eq(1)
                            & utility["prediction"].eq("ensemble")]
    is_external = not (transfer_intervals.empty and transfer_scores.empty and transfer_full.empty)
    if is_external:
        coverage = transfer_intervals
        # Prefer the standard wrapper and normalized residuals within each run.
        for column, preferred in (("method", BASELINE), ("score", SCORE)):
            matches = coverage[column].eq(preferred)
            has_preferred = matches.groupby([coverage[key] for key in RUN]).transform("any")
            coverage = coverage[matches | ~has_preferred]
        scores = transfer_scores
        full = transfer_full
        ext_n = {}
        if "n_test" in transfer_scores:
            for tid, grp in transfer_scores.groupby("task_id"):
                ext_n[tid] = int(grp["n_test"].iloc[0])
        elif "n_test" in transfer_intervals:
            for tid, grp in transfer_intervals.groupby("task_id"):
                ext_n[tid] = int(grp["n_test"].iloc[0])
    else:
        coverage = intervals[intervals["task_id"].str.startswith("biogen_")
                             & intervals["regime"].isin(REGIMES[:2])]
        coverage = wrapper_rows(coverage)
        coverage = coverage[coverage["method"].eq(BASELINE)]
        scores = leaderboard[leaderboard["task_id"].str.startswith("biogen_")
                             & leaderboard["regime"].isin(REGIMES[:2])]
        full = utility.iloc[:0]
        ext_n = {}
    full = full.groupby(RUN, as_index=False)["rmse"].first()
    performance = pd.concat([scores[[*RUN, "rmse"]], full]).drop_duplicates(RUN)
    results = performance.merge(coverage.groupby(RUN, as_index=False)["coverage"].mean(),
                                on=RUN, how="outer", validate="one_to_one")
    if not is_external:
        matched = results.groupby(["task_id", "model_family", "recipe"])["regime"].transform("nunique")
        results = results[matched.eq(2)]
        return is_external, results.groupby(["task_id", "regime"])[["rmse", "coverage"]].mean(), ext_n
    return is_external, results.groupby(["task_id", "regime", "model_family"])[["rmse", "coverage"]].mean(), ext_n


def figure_utility(leaderboard, intervals, utility):
    curves, ci_lo, ci_hi = utility_curves(utility)
    is_external, external, ext_n = external_or_biogen(leaderboard, intervals, utility)
    count = external.index.get_level_values("task_id").nunique()
    fig = plt.figure(figsize=(8.8, max(6.3, 5.1 + 0.25 * count)), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 0.14, 1, 0.16))
    mae, rmse = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    performance, coverage = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    panel(mae, "A", "Selective abstention (MAE)", "Narrowest pred_std-scaled intervals · 95% endpoint CI")
    panel(rmse, "B", "Selective abstention (RMSE)", "Error relative to 100% throughput · 11 temporal endpoints")
    present_methods = [m for m in METHODS if m in curves.index]
    offsets = np.linspace(-0.008, 0.008, max(len(present_methods), 1))
    for ax, metric in zip((mae, rmse), ("mae", "rmse")):
        for idx, method in enumerate(present_methods):
            label, color, marker = METHODS[method]
            short_label = label.split(" [")[0]
            values = curves.loc[method, metric].reindex(THROUGHPUT)
            lo = ci_lo.loc[method, metric].reindex(THROUGHPUT)
            hi = ci_hi.loc[method, metric].reindex(THROUGHPUT)
            x_pts = np.asarray(THROUGHPUT, dtype=float)
            x_jit = np.where(x_pts < 1.0, x_pts + offsets[idx], x_pts)
            yerr = np.vstack([np.maximum(0.0, values - lo), np.maximum(0.0, hi - values)])
            ax.errorbar(x_jit, values, yerr=yerr, color=color, marker=marker, lw=1.25,
                        ms=4.2, elinewidth=0.85, capsize=1.5, alpha=0.88, label=short_label)
        ax.axhline(1, color=MUTED, ls="--", lw=0.8, zorder=0)
        ax.set(xlim=(0.45, 1.04), xticks=THROUGHPUT, xlabel="Compound throughput",
               ylabel=f"{metric.upper()} (% of full-throughput error)")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.grid(axis="y")
    if curves.empty:
        empty_panel(mae, "No complete matched throughput curves")
        empty_panel(rmse, "No complete matched throughput curves")
    else:
        legend = fig.add_subplot(grid[1, :])
        legend.set_axis_off()
        handles, labels = mae.get_legend_handles_labels()
        legend.legend(handles, labels, loc="center", ncols=min(len(handles), 6),
                      columnspacing=0.95, handletextpad=0.4)

    if is_external:
        ext_parts = [
            f"n={ext_n[t]:,} {endpoint_label(t.removeprefix('transfer_').split('_to_biogen_', 1)[-1])}"
            for t in sorted(ext_n)
        ]
        n_str = ", ".join(ext_parts) if ext_parts else "zero overlap"
        panel(performance, "C", "External ChEMBL → Biogen RMSE", f"Family-mean ensemble RMSE ({n_str})")
        panel(coverage, "D", "External transfer conformal coverage", "Standard split conformal (90% nominal target)")
    else:
        panel(performance, "C", "Biogen internal RMSE", "Matched random and scaffold ensembles")
        panel(coverage, "D", "Biogen internal conformal coverage", "Standard split conformal (90% nominal target)")
    if external.empty:
        empty_panel(performance, "No transfer or paired Biogen evaluations")
        empty_panel(coverage, "No transfer or paired Biogen evaluations")
    else:
        ext_legend = fig.add_subplot(grid[3, :])
        ext_legend.set_axis_off()
        plot_external(performance, coverage, external, is_external, ext_legend)
    return fig


def plot_external(performance, coverage, results, is_external, legend_ax=None):
    if is_external:
        pairs = list(dict.fromkeys((t, r) for t, r, _ in results.index))
        labels = [endpoint_label(task.removeprefix("transfer_").split("_to_biogen_", 1)[-1])
                  for task, _ in pairs]
        if len(set(labels)) < len(labels):
            labels = [f"{label} · {endpoint_label(regime.removeprefix('transfer_'))}"
                      for label, (_, regime) in zip(labels, pairs)]
        families = [f for f in FAMILIES if f in results.index.get_level_values("model_family")]
        offsets = np.linspace(-0.24, 0.24, max(len(families), 1))
        fam_style = dict(zip(FAMILIES, FAMILY_STYLES))
        groups = []
        for fam, offset in zip(families, offsets):
            sub = results.xs(fam, level="model_family").reindex(pairs)
            color, marker = fam_style[fam]
            groups.append((FAMILIES[fam], sub, color, marker, offset))
    else:
        labels = [endpoint_label(task) for task in results.index.get_level_values("task_id").unique()]
        groups = [(REGIME_LABELS[regime], results.xs(regime, level="regime"), color, marker, offset)
                  for regime, (color, marker), offset in zip(REGIMES[:2], REGIME_STYLES, (-0.15, 0.15))]
    y = np.arange(len(labels))
    for ax, metric in zip((performance, coverage), ("rmse", "coverage")):
        for label, values, color, marker, offset in groups:
            ax.scatter(values[metric], y + offset, s=36, color=color, marker=marker, label=label, zorder=3)
        if results[metric].isna().all():
            ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_yticks(y, labels if ax is performance else [""] * len(y))
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.grid(axis="y")
    performance.set_xlabel("Test RMSE (endpoint units)")
    vals = results["rmse"].dropna()
    if not vals.empty and is_external:
        pad = max(0.02, 0.12 * (vals.max() - vals.min()))
        performance.set_xlim(max(0.0, vals.min() - pad), vals.max() + pad)
    else:
        maximum = results["rmse"].max()
        performance.set_xlim(0, 1.10 * maximum if maximum > 0 else 1)
    coverage.set_xlabel("Overall empirical coverage")
    coverage_axis(coverage, results["coverage"], direction="x")
    if legend_ax is not None:
        handles, leg_labels = performance.get_legend_handles_labels()
        if handles:
            legend_ax.legend(handles, leg_labels, loc="center", ncols=min(len(handles), 7),
                             columnspacing=1.0, handletextpad=0.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Split manifest from step 02")
    parser.add_argument("--analysis-dir", type=Path, required=True, help="Analysis tables from step 08")
    parser.add_argument("--transfer-analysis-dir", type=Path,
                        help="Optional separate Step 08 tables for external transfer")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG and PDF figures")
    args = parser.parse_args()
    if args.transfer_analysis_dir is not None and not args.transfer_analysis_dir.is_dir():
        parser.error("--transfer-analysis-dir must be an existing directory")
    configure_plots()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    directory = args.analysis_dir
    transfer_dir = args.transfer_analysis_dir
    wrapper_keys = [*RUN, "prediction", "method", "embedding_space", "score", "gamma"]
    leaderboard = read_analysis_table(directory, "leaderboard_summary",
                                      [*RUN, "prediction", "n_test", "rmse", "r2"], transfer_dir, RUN)
    leaderboard = leaderboard[leaderboard["prediction"].eq("ensemble")]
    inversion = read_csv(directory, "leaderboard_inversion",
                         ["task_id", "regime_from", "regime_to", "ranking_basis", "kendall_tau"])
    brittleness = read_csv(directory, "recipe_brittleness", [
        "task_id", "regime_from", "regime_to", "ranking_basis", "recipe", "mean_relative_rmse_degradation",
    ])
    optional = [column for metric, aliases in INTERVAL_ALIASES.items() for column in (metric, *aliases)]
    intervals = read_analysis_table(directory, "conformal_results_per_run",
                                    [*wrapper_keys, *COVERAGE, WIDTH], transfer_dir, wrapper_keys, optional)
    utility = read_analysis_table(directory, "abstention_utility", [*wrapper_keys, "throughput", "mae", "rmse"],
                                   transfer_dir, [*wrapper_keys, "throughput"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for draw, inputs, name in (
        (figure_shift, (manifest, leaderboard, inversion), "fig1_shift_ladder_and_leaderboard_inversion"),
        (figure_recipes, (leaderboard, brittleness), "fig2_adaptation_recipe_brittleness"),
        (figure_conformal, (intervals,), "fig3_conformal_recovery_and_efficiency"),
        (figure_utility, (leaderboard, intervals, utility), "fig4_drug_discovery_utility_and_transfer"),
    ):
        save(draw(*inputs), args.out_dir, name)


if __name__ == "__main__":
    main()
