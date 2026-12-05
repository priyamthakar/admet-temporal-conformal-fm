#!/usr/bin/env python3
"""Analyze saved ADMET predictions and evaluate conformal intervals on CPU.

Density-ratio weighting cross-fits clipped test/calibration density ratios
using unlabeled covariates and includes the test atom at infinity. The exact
likelihood-ratio guarantee assumes known, unclipped weights.
Mahalanobis weighting uses an empirical radial shift-similarity kernel.
"""

import argparse
import gc
import json
import re
import warnings
from bisect import bisect_left, insort
from collections import deque
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from common import SEEDS, compute_metrics, standardize_features_fit_transform
from scipy.linalg import solve_triangular
from scipy.stats import kendalltau, rankdata, spearmanr, wilcoxon
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ALPHA = 0.10
EPS = 1e-6
REGIMES = ("random", "scaffold", "temporal")
RUN_KEYS = ["model_family", "recipe", "task_id", "regime", "prediction", "seed"]
METHOD_KEYS = ["method", "embedding_space", "score", "gamma", "aci_feedback", "is_chronological_aci"]
BASELINES = ("standard_split", "tanimoto_mondrian")
FM_FAMILIES = {"chemberta2", "molformer_xl", "minimol", "unimol2"}
ACI_METHODS = ("online_aci", "online_aci_batched")
DENSITY_FOLDS = 5
WIDTH_METRICS = ("mean_interval_width", "mean_interval_width_normalized", "winkler_score")
METRICS = [
    "coverage", "ood_bin_coverage", "worst_tanimoto_tertile_cov_gap",
    *WIDTH_METRICS, "mean_ess", "unbounded_interval_frac",
]
INVERSION_COLUMNS = [
    "task_id", "regime_from", "regime_to", "ranking_basis", "seed", "n_models",
    "kendall_tau", "spearman_rho", "winner_from", "winner_to",
    "top1_retained", "top3_overlap", "top3_overlap_fraction",
]
BRITTLENESS_COLUMNS = [
    "task_id", "regime_from", "regime_to", "ranking_basis", "seed", "recipe",
    "n_models", "mean_rank_delta", "mean_relative_rmse_degradation",
]


def prediction_splits(path, split, required_seeds):
    predictions = pd.read_parquet(path)
    missing = [f"pred_seed{seed}" for seed in required_seeds if f"pred_seed{seed}" not in predictions]
    if missing:
        raise ValueError(f"{path} is missing required seed columns: {', '.join(missing)}")
    seeds = sorted(
        (int(match[1]), column)
        for column in predictions
        if (match := re.fullmatch(r"pred_seed(\d+)", column))
    )
    if not seeds:
        raise ValueError(f"{path} contains no pred_seed columns")
    seed_columns = [column for _, column in seeds]
    finite = np.isfinite(predictions[seed_columns].to_numpy(dtype=float, na_value=np.nan))
    bad_seeds = [column for column, valid in zip(seed_columns, finite.all(axis=0)) if not valid]
    if bad_seeds:
        raise ValueError(f"{path} contains nonfinite seed predictions: {', '.join(bad_seeds)}")
    frames = {}
    for name in ("cal", "test"):
        expected = split[split["split"] == name].set_index("mol_id")
        frame = predictions[predictions["split"] == name].set_index("mol_id")
        if not frame.index.is_unique or set(frame.index) != set(expected.index) or frame.empty:
            raise ValueError(f"{path} does not match the {name} molecule IDs in the split file")
        frame = frame.reindex(expected.index)
        if not np.isfinite(frame[["pred_mean", "pred_std", "y_true"]].to_numpy(dtype=float)).all():
            raise ValueError(f"{path} contains nonfinite {name} labels or predictions")
        if (frame["pred_std"] < 0).any() or not np.allclose(frame["y_true"], expected["y"]):
            raise ValueError(f"{path} contains invalid scales or inconsistent {name} labels")
        frames[name] = frame.assign(
            year=expected["year"], max_tanimoto_train=expected["max_tanimoto_train"],
            document_chembl_id=expected.get("document_chembl_id", ""),
        )
    return frames["cal"], frames["test"], [*seeds, (None, "pred_mean")]


def ranked_quantile(sorted_scores, alpha):
    n = len(sorted_scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return sorted_scores[rank - 1] if rank <= n else np.inf


def tanimoto_bins(cal, test):
    cal_sim = cal["max_tanimoto_train"].to_numpy()
    test_sim = test["max_tanimoto_train"].to_numpy()
    if not np.isfinite(cal_sim).all() or not np.isfinite(test_sim).all():
        raise ValueError("Tanimoto binning requires finite cal and test similarities")
    cuts = np.quantile(cal_sim, [1 / 3, 2 / 3])
    return (
        np.searchsorted(cuts, cal_sim, side="left"),
        np.searchsorted(cuts, test_sim, side="left"),
        cuts,
    )


def publication_years(frame):
    years = frame["year"].to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(years), years, np.inf)


def chronological_order(frame):
    # Missing years sort last and ties use the global molecule ID.
    return np.lexsort((frame.index.to_numpy(), publication_years(frame)))


def aci_batches(test, order):
    years = publication_years(test)
    documents = test["document_chembl_id"].astype("string").str.strip().fillna("")
    batches = {}
    for index in order:
        document = documents.iat[index]
        key = ("document", document) if document else ("year", years[index])
        batches.setdefault(key, []).append(index)
    # Use the latest observed year when a document has conflicting years.
    ordered = sorted(batches.values(), key=lambda batch: (years[batch].max(), test.index[batch].min()))
    feedback = "document_batched" if documents.ne("").any() else "year_batched"
    return [np.asarray(batch) for batch in ordered], feedback


def rolling_aci(cal_scores, test_scores, cal_order, batches, gamma, window):
    history = deque(cal_scores[cal_order][-window:])
    sorted_scores = sorted(history)
    radii = np.empty(len(test_scores))
    alpha_t = ALPHA
    for batch in batches:
        radius = ranked_quantile(sorted_scores, alpha_t)
        radii[batch] = radius
        # Release labels together and take one update using the batch error rate.
        released = np.atleast_1d(test_scores[batch])
        alpha_t = np.clip(alpha_t + gamma * (ALPHA - np.mean(released > radius)), 0.005, 0.50)
        for score in released:
            if len(history) == window:
                sorted_scores.pop(bisect_left(sorted_scores, history.popleft()))
            history.append(score)
            insort(sorted_scores, score)
    return radii


def read_features(path):
    with np.load(path, allow_pickle=False) as archive:
        features = archive["X"]
        ids = pd.Index(archive["mol_id"] if "mol_id" in archive else np.arange(len(features)))
    if features.ndim != 2 or len(features) != len(ids) or not ids.is_unique:
        raise ValueError(f"{path} requires a two-dimensional X and unique mol_id values")
    return features, ids


def select_features(artifact, ids, path):
    features, feature_ids = artifact
    positions = feature_ids.get_indexer(ids)
    if (positions < 0).any():
        raise ValueError(f"{path} is missing {(positions < 0).sum()} split molecule embeddings")
    return features[positions]


def transform_features(fit, evaluate, pca_dim):
    fit, evaluate = standardize_features_fit_transform(fit, evaluate)
    if pca_dim is not None:
        n_components = min(pca_dim, fit.shape[0] - 1, fit.shape[1])
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
        fit = pca.fit_transform(fit)
        evaluate = pca.transform(evaluate)
    return fit, evaluate


def mahalanobis_weights(train, cal_test, n_cal, pca_dim):
    """Build an empirical radial Mahalanobis shift-similarity kernel."""
    train, cal_test = transform_features(train, cal_test, pca_dim)
    covariance = LedoitWolf(assume_centered=True).fit(train - train.mean(axis=0))
    # A small isotropic ridge also covers an entirely constant embedding.
    matrix = covariance.covariance_ + EPS * np.eye(train.shape[1])
    chol = np.linalg.cholesky(matrix)
    whitened = solve_triangular(chol, (cal_test - train.mean(axis=0)).T, lower=True)
    distances = np.linalg.norm(whitened, axis=0)
    cal_distance, test_distance = np.split(distances, [n_cal])
    q25, q75 = np.quantile(cal_distance, [0.25, 0.75])
    return cal_distance, test_distance, max(q75 - q25, EPS)


def density_ratio_weights(cal_test, n_cal, pca_dim, weight_clip):
    """Estimate test/calibration density odds out of fold for both cohorts."""
    n_test = len(cal_test) - n_cal
    if min(n_cal, n_test) < DENSITY_FOLDS:
        raise ValueError(
            f"{DENSITY_FOLDS}-fold density-ratio weighting requires at least {DENSITY_FOLDS} "
            f"rows per cohort (cal={n_cal}, test={n_test})"
        )
    domains = np.r_[np.zeros(n_cal, dtype=int), np.ones(n_test, dtype=int)]
    folds = StratifiedKFold(n_splits=DENSITY_FOLDS, shuffle=True, random_state=0)
    log_ratios = np.empty(len(domains))
    for fit_idx, held_out in folds.split(cal_test, domains):
        fit, evaluate = transform_features(cal_test[fit_idx], cal_test[held_out], pca_dim)
        fit_domains = domains[fit_idx]
        domain = LogisticRegression(C=1.0, max_iter=1000).fit(fit, fit_domains)
        n_fit_cal, n_fit_test = np.bincount(fit_domains)
        log_ratios[held_out] = domain.decision_function(evaluate) + np.log(n_fit_cal / n_fit_test)
    log_clip = np.log(weight_clip)
    clipped = np.abs(log_ratios) > log_clip
    ratios = np.exp(np.clip(log_ratios, -log_clip, log_clip))
    cal_weight, test_weight = np.split(ratios, [n_cal])
    return cal_weight, test_weight, clipped.mean()


def density_ratio_radii(scores, weights):
    cal_weight, test_weight, clipped_fraction = weights
    order = np.argsort(scores, kind="stable")
    cumulative = np.cumsum(cal_weight[order])
    threshold = (1 - ALPHA) * (cumulative[-1] + test_weight)
    ranks = np.searchsorted(cumulative, threshold, side="left")
    radii = np.r_[scores[order], np.inf][ranks]
    ess = cumulative[-1] ** 2 / np.square(cal_weight).sum()
    return radii, ess, clipped_fraction


def mahalanobis_radii(score_sets, weights):
    """Weight scores by similarity in radial distance from the training center."""
    cal_distance, test_distance, bandwidth = weights
    order = np.argsort(score_sets, axis=1, kind="stable")
    sorted_scores = np.column_stack(
        [np.take_along_axis(score_sets, order, axis=1), np.full(len(score_sets), np.inf)]
    )
    radii = np.empty((len(score_sets), len(test_distance)))
    ess = np.empty(len(test_distance))
    batch_size = max(1, min(256, 1_000_000 // len(cal_distance)))
    for start in range(0, len(test_distance), batch_size):
        batch = slice(start, start + batch_size)
        kernel = np.exp(-np.abs(test_distance[batch, None] - cal_distance) / bandwidth)
        total = kernel.sum(axis=1)
        squared = np.einsum("ij,ij->i", kernel, kernel)
        ess[batch] = np.divide(total**2, squared, out=np.zeros_like(total), where=squared > 0)
        # The test point has kernel weight 1 at its own shift score.
        threshold = (1 - ALPHA) * (total + 1)
        for i, indices in enumerate(order):
            cumulative = np.cumsum(kernel[:, indices], axis=1)
            ranks = (cumulative < threshold[:, None]).sum(axis=1)
            radii[i, batch] = sorted_scores[i, ranks]
    return radii, float(np.mean(ess))


def embedding_spaces(key, ids, n_train, n_cal, artifacts, args, cache):
    model, recipe, task, regime = key
    frozen, fine_tuned, descriptors = artifacts
    spaces = {}
    if model in frozen:
        spaces[f"frozen:{model}"] = (frozen[model], None)
    if recipe in ("ecfp_rdkit", "dmpnn", "dmpnn_rdkit") or model not in frozen:
        spaces.update({f"frozen:{name}": (path, None) for name, path in frozen.items()})
        if descriptors:
            spaces["ecfp_rdkit_pca"] = (descriptors, args.pca_dim)
    ft_path = fine_tuned.get("__".join(key))
    if ft_path is not None:
        spaces[f"fine_tuned:{model}:{recipe}"] = (ft_path, None)
    available = {}
    for space, (source, pca_dim) in spaces.items():
        if space not in cache:
            if isinstance(source, tuple):
                ecfp, rdkit = (select_features(read_features(path), ids, path) for path in source)
                features = np.column_stack([np.unpackbits(ecfp, axis=1).astype(np.float32), rdkit.astype(np.float32)])
                del ecfp, rdkit
            else:
                features = select_features(read_features(source), ids, source)
            train, cal_test = np.split(features, [n_train])
            try:
                density = density_ratio_weights(cal_test, n_cal, pca_dim, args.weight_clip)
            except ValueError as exc:
                raise ValueError(f"{task}/{regime}/{space}: {exc}") from exc
            mahal = mahalanobis_weights(train, cal_test, n_cal, pca_dim)
            cache[space] = mahal, density
            del features, train, cal_test
            gc.collect()
        available[space] = cache[space]
    if not available:
        warnings.warn(f"{task}/{regime}/{model}/{recipe}: no embedding space available")
    return available


def interval_costs(errors, half_width):
    with np.errstate(over="ignore"):
        width = 2 * half_width
        winkler = width + (2 / ALPHA) * np.maximum(errors - half_width, 0)
    return width, winkler


def interval_metrics(errors, half_width, bins, train_sd, costs):
    covered = errors <= half_width
    bin_cov = [
        float(np.mean(covered[bins == i])) if (bins == i).any() else np.nan
        for i in range(3)
    ]
    width, winkler = costs
    finite_widths = width[np.isfinite(width)]
    finite_winkler = winkler[np.isfinite(winkler)]
    mean_width = finite_widths.mean() if len(finite_widths) else np.nan
    worst_gap = max(0, 1 - ALPHA - np.nanmin(bin_cov))
    unbounded = np.isinf(width)
    return {
        "coverage": covered.mean(),
        "ood_bin_coverage": bin_cov[0],
        "mid_bin_coverage": bin_cov[1],
        "id_bin_coverage": bin_cov[2],
        "worst_tanimoto_tertile_cov_gap": worst_gap,
        "worst_bin_coverage_gap": worst_gap,
        "mean_interval_width": mean_width,
        "mean_interval_width_normalized": mean_width / train_sd if train_sd > 0 else np.nan,
        "winkler_score": finite_winkler.mean() if len(finite_winkler) else np.nan,
        "unbounded_interval_frac": unbounded.mean(),
        "unbounded_fraction": unbounded.mean(),
        "n_unbounded_intervals": int(unbounded.sum()),
        "n_finite_intervals": len(finite_widths),
    }


def paired_interval_costs(costs, baseline_costs, train_sd):
    """Compute each delta on the same molecules with finite costs for both methods."""
    width, winkler = costs
    base_width, base_winkler = baseline_costs
    finite = np.isfinite(width) & np.isfinite(base_width) & np.isfinite(winkler) & np.isfinite(base_winkler)
    count = int(finite.sum())
    width_delta = (width[finite] - base_width[finite]).mean() if count else np.nan
    winkler_delta = (winkler[finite] - base_winkler[finite]).mean() if count else np.nan
    return {
        "n_finite_pairs": count,
        "mean_interval_width": width_delta,
        "mean_interval_width_normalized": width_delta / train_sd if train_sd > 0 else np.nan,
        "winkler_score": winkler_delta,
    }


def analyze_predictions(key, path, split, artifacts, args, cache):
    cal, test, predictors = prediction_splits(path, split, args.require_seeds)
    train = split[split["split"] == "train"]
    if len(train) < 2 or not np.isfinite(train["y"]).all():
        raise ValueError(f"{path}: expected at least two finite train labels")
    ids = np.concatenate([train["mol_id"].to_numpy(), cal.index, test.index])
    spaces = embedding_spaces(key, ids, len(train), len(cal), artifacts, args, cache)
    cal_bins, test_bins, cuts = tanimoto_bins(cal, test)
    cal_order, test_order = chronological_order(cal), chronological_order(test)
    immediate = test_order.tolist()
    batches, batched_feedback = aci_batches(test, test_order)
    labels = test["y_true"].to_numpy(dtype=float)
    train_sd = train["y"].std()
    window = args.aci_window or len(cal)
    train_years, cal_years, test_years = map(publication_years, (train, cal, test))
    is_chronological = (
        np.isfinite(test_years).all() and train_years.max() < cal_years.min()
        and cal_years.max() < test_years.min()
    )
    if np.isfinite(test_years).all():
        aci_order = "year_mol_id"
    elif np.isfinite(test_years).any():
        aci_order = "year_mol_id_missing_last"
    else:
        aci_order = "mol_id_only"
    leaderboard, intervals, utility = [], [], []
    run = dict(zip(RUN_KEYS[:4], key))
    bin_counts = {
        f"n_{split_name}_{bin_name}": int((bins == i).sum())
        for split_name, bins in (("cal", cal_bins), ("test", test_bins))
        for i, bin_name in enumerate(("ood", "mid", "id"))
    }
    prediction_runs = []
    for seed, col in predictors:
        # Keep seed IDs exact when pandas represents ensemble IDs as missing.
        identity = dict(
            run, prediction="seed" if seed is not None else "ensemble",
            seed=str(seed) if seed is not None else None,
        )
        predictions = test[col].to_numpy(dtype=float)
        errors = np.abs(labels - predictions)
        residuals = np.abs(cal["y_true"].to_numpy(dtype=float) - cal[col].to_numpy(dtype=float))
        leaderboard.append(dict(identity, n_test=len(test), **compute_metrics(labels, predictions)))
        prediction_runs.append((identity, residuals, errors))
    stack = np.array([residuals for _, residuals, _ in prediction_runs])
    for score in ("absolute", "pred_std_normalized"):
        cal_scale = cal["pred_std"].to_numpy(dtype=float) + EPS if score != "absolute" else 1.0
        test_scale = test["pred_std"].to_numpy(dtype=float) + EPS if score != "absolute" else 1.0
        scores = stack / cal_scale
        mahalanobis = {space: mahalanobis_radii(scores, weights[0]) for space, weights in spaces.items()}
        for i, (identity, _, errors) in enumerate(prediction_runs):
            cal_scores = scores[i]
            standard = ranked_quantile(np.sort(cal_scores), ALPHA)
            mondrian = np.array([
                ranked_quantile(np.sort(cal_scores[cal_bins == b]), ALPHA) for b in range(3)
            ])
            methods = [
                (BASELINES[0], "", np.nan, np.full(len(test), standard), np.nan, np.nan, ""),
                (BASELINES[1], "", np.nan, mondrian[test_bins], np.nan, np.nan, ""),
            ]
            baseline_costs = {
                method: interval_costs(errors, radii * test_scale)
                for method, _, _, radii, _, _, _ in methods
            }
            test_scores = errors / test_scale
            for gamma in (0.02, 0.05, 0.10):
                radii = rolling_aci(cal_scores, test_scores, cal_order, immediate, gamma, window)
                methods.append((ACI_METHODS[0], "", gamma, radii, np.nan, np.nan, "immediate"))
                radii = rolling_aci(cal_scores, test_scores, cal_order, batches, gamma, window)
                methods.append((ACI_METHODS[1], "", gamma, radii, np.nan, np.nan, batched_feedback))
            for space, (_, density) in spaces.items():
                radii, ess = mahalanobis[space]
                methods.append(("emb_mahalanobis_weighted", space, np.nan, radii[i], ess, np.nan, ""))
                radii, ess, clipped = density_ratio_radii(cal_scores, density)
                methods.append(("emb_density_ratio_weighted", space, np.nan, radii, ess, clipped, ""))

            for method, space, gamma, radii, ess, clipped, feedback in methods:
                half_width = radii * test_scale
                costs = interval_costs(errors, half_width)
                paired = {
                    base: paired_interval_costs(costs, reference, train_sd)
                    for base, reference in baseline_costs.items()
                }
                metadata = dict(
                    identity, method=method, embedding_space=space, score=score, gamma=gamma,
                    nominal_coverage=1 - ALPHA, n_cal=len(cal), n_test=len(test),
                    aci_feedback=feedback, is_chronological_aci=bool(feedback and is_chronological),
                )
                order = aci_order if feedback else ""
                if method == ACI_METHODS[1]:
                    order = "batch_year_then_mol_id"
                intervals.append(dict(
                    metadata, **interval_metrics(errors, half_width, test_bins, train_sd, costs),
                    **bin_counts, mean_ess=ess, weight_clipped_fraction=clipped,
                    y_std_train=train_sd, tanimoto_cut_low=cuts[0], tanimoto_cut_high=cuts[1],
                    aci_order=order, aci_window=window if feedback else np.nan,
                    n_finite_pairs=paired[BASELINES[0]]["n_finite_pairs"],
                    **{f"_{base}_{metric}": value for base, metrics in paired.items()
                       for metric, value in metrics.items()},
                ))
                width = costs[0]
                constant = np.all(width == width[0])
                if not constant:
                    by_width = np.lexsort((test.index.to_numpy(), width))
                for percentage in (50, 70, 85, 100):
                    n_retained = (percentage * len(test) + 99) // 100
                    retained = errors if constant else errors[by_width[:n_retained]]
                    utility.append(dict(
                        metadata, throughput=percentage / 100, actual_throughput=n_retained / len(test),
                        n_retained=n_retained, mae=retained.mean(),
                        rmse=np.sqrt(np.mean(retained**2)),
                    ))
    return leaderboard, intervals, utility


def ranking_diagnostics(leaderboard):
    eligible = leaderboard[
        leaderboard["task_id"].str.startswith("chembl_") & leaderboard["regime"].isin(REGIMES)
    ]
    model_keys = ["model_family", "recipe"]
    inversions, brittleness, changes = [], [], []
    for task, rows in eligible.groupby("task_id"):
        if set(rows["regime"]) != set(REGIMES):
            continue
        seed_rows = rows[rows["prediction"] == "seed"]
        seed_matrix = seed_rows.pivot(index=[*model_keys, "seed"], columns="regime", values="rmse")
        seed_matrix = seed_matrix.reindex(columns=REGIMES).dropna()
        mean_seed = seed_matrix.groupby(level=model_keys).mean()
        ensemble = rows[rows["prediction"] == "ensemble"].pivot(
            index=model_keys, columns="regime", values="rmse"
        ).reindex(columns=REGIMES).dropna()
        roster = mean_seed.index.intersection(ensemble.index)
        bases = [
            ("seed_mean_rmse", None, mean_seed.loc[roster]),
            ("ensemble_rmse", None, ensemble.loc[roster]),
        ]
        for seed, block in seed_matrix.groupby(level="seed"):
            block = block.droplevel("seed")
            bases.append(("seed_rmse", seed, block.loc[block.index.intersection(roster)]))
        for basis, seed, values in bases:
            if values.empty:
                continue
            for left, right in combinations(REGIMES, 2):
                identity = {
                    "task_id": task, "regime_from": left, "regime_to": right,
                    "ranking_basis": basis, "seed": seed,
                }
                a, b = values[left], values[right]
                ranks_a, ranks_b = rankdata(a), rankdata(b)
                varies = len(a) > 1 and a.nunique() > 1 and b.nunique() > 1
                order_a = a.sort_values(kind="stable").index
                order_b = b.sort_values(kind="stable").index
                k = min(3, len(a))
                overlap = len(order_a[:k].intersection(order_b[:k]))
                inversions.append(dict(
                    identity, n_models=len(a),
                    kendall_tau=kendalltau(ranks_a, ranks_b).statistic if varies else np.nan,
                    spearman_rho=spearmanr(ranks_a, ranks_b).statistic if varies else np.nan,
                    winner_from="__".join(order_a[0]), winner_to="__".join(order_b[0]),
                    top1_retained=int(order_a[0] == order_b[0]),
                    top3_overlap=overlap, top3_overlap_fraction=overlap / k,
                ))
                delta = b - a
                relative = delta / a.where(a > 0)
                model_changes = pd.DataFrame({
                    "rank_delta": ranks_b - ranks_a, "rmse_delta": delta, "relative_rmse": relative,
                })
                for recipe, recipe_rows in model_changes.groupby(level="recipe"):
                    brittleness.append(dict(
                        identity, recipe=recipe, n_models=len(recipe_rows),
                        mean_rank_delta=recipe_rows["rank_delta"].mean(),
                        mean_relative_rmse_degradation=recipe_rows["relative_rmse"].mean(),
                    ))
                if basis != "seed_mean_rmse":
                    for (model, recipe), change in model_changes.iterrows():
                        changes.append(dict(identity, model_family=model, recipe=recipe, **change))
    return (
        pd.DataFrame(inversions, columns=INVERSION_COLUMNS),
        pd.DataFrame(brittleness, columns=BRITTLENESS_COLUMNS),
        pd.DataFrame(changes),
    )


def infer(values, metric, rng, n_boot, paired=True):
    # Models within the same endpoint and seed are averaged before inference.
    # The signed-rank test uses endpoint means to avoid pseudoreplication.
    finite = values.loc[np.isfinite(values[metric]), ["task_id", "seed", metric]]
    cells = finite.groupby(["task_id", "seed"], dropna=False)[metric].mean()
    clusters = [cluster.to_numpy() for _, cluster in cells.groupby(level="task_id")]
    result = {
        "n_input_rows": len(values), "n_finite_rows": len(finite),
        "n_endpoints": len(clusters), "n_endpoint_seed_cells": len(cells),
        "mean": None, "bootstrap_ci95": None,
    }
    if paired:
        result.update(wilcoxon_statistic=None, wilcoxon_pvalue=None)
    if not clusters:
        return result
    means = np.array([cell.mean() for cell in clusters])
    if paired:
        statistic, pvalue = wilcoxon(means) if np.any(means != 0) else (0.0, 1.0)
        result.update(wilcoxon_statistic=float(statistic), wilcoxon_pvalue=float(pvalue))
    n_endpoints = len(clusters)
    selected = rng.integers(n_endpoints, size=(n_boot, n_endpoints))
    draws = np.empty(selected.shape)
    for i, cells in enumerate(clusters):
        mask = selected == i
        indices = rng.integers(len(cells), size=(mask.sum(), len(cells)))
        draws[mask] = cells[indices].mean(axis=1)
    result.update(
        mean=float(means.mean()),
        bootstrap_ci95=np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
    )
    return result


def grouped_inference(frame, keys, metrics, rng, n_boot, paired=True):
    if frame.empty:
        return []
    records = []
    for group, rows in frame.groupby(keys, dropna=False, sort=True):
        identity = group_identity(keys, group)
        for metric in metrics:
            records.append(dict(identity, metric=metric, **infer(rows, metric, rng, n_boot, paired)))
    return records


def group_identity(keys, group):
    return {
        key: None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
        for key, value in zip(keys, group)
    }


def conformal_tests(intervals, rng, n_boot):
    # Compare like-for-like scores, prediction seeds, models, endpoints and regimes.
    keys = RUN_KEYS + ["score"]
    metrics = [metric for metric in METRICS if metric != "mean_ess"]
    count_columns = ["n_unbounded_intervals", "n_test"]
    group_keys = ["regime", "prediction", *METHOD_KEYS]
    comparisons = []
    candidates = intervals[~intervals["method"].isin(BASELINES)]
    for baseline in BASELINES:
        reference = intervals[intervals["method"] == baseline][keys + metrics + count_columns]
        merged = candidates.merge(reference, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
        for metric in metrics:
            if metric in WIDTH_METRICS:
                merged[metric] = merged[f"_{baseline}_{metric}"]
            else:
                merged[metric] -= merged[f"{metric}_baseline"]
        for group, rows in merged.groupby(group_keys, dropna=False, sort=True):
            identity = group_identity(group_keys, group)
            counts = {
                "unbounded_interval_frac": float(rows["n_unbounded_intervals"].sum() / rows["n_test"].sum()),
                "baseline_unbounded_interval_frac": float(
                    rows["n_unbounded_intervals_baseline"].sum() / rows["n_test_baseline"].sum()
                ),
            }
            pair_counts = rows[f"_{baseline}_n_finite_pairs"]
            for metric in metrics:
                finite = np.isfinite(rows[metric])
                comparisons.append(dict(
                    identity, **counts, baseline=baseline, metric=metric,
                    n_finite_pairs=int(pair_counts[finite].sum()),
                    **infer(rows, metric, rng, n_boot),
                ))
    return comparisons


def with_legacy_aci_alias(frame):
    # Step 10 reads the chronological immediate-feedback rows under this name.
    immediate = frame[frame["method"].eq(ACI_METHODS[0]) & frame["is_chronological_aci"]]
    return pd.concat([frame, immediate.assign(method="rolling_aci", method_alias_of=ACI_METHODS[0])],
                     ignore_index=True)


def write_results(args, leaderboard, intervals, utility):
    inversion, brittleness, changes = ranking_diagnostics(leaderboard)
    rng = np.random.default_rng(args.bootstrap_seed)
    regime_keys = ["regime_from", "regime_to", "ranking_basis"]
    aggregate = intervals[
        ~intervals["method"].isin(ACI_METHODS) | intervals["is_chronological_aci"]
    ]
    stats = {
        "metadata": {
            "alpha": ALPHA,
            "bootstrap_replicates": args.bootstrap_reps,
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap": "Percentile CI, resampling endpoints and then paired seeds within each selected endpoint.",
            "wilcoxon": "Two-sided signed-rank on endpoint mean paired deltas; p-values are unadjusted.",
            "conformal_delta": "Candidate minus baseline for the same run and residual score. Width and Winkler deltas use only molecules finite for both methods.",
            "finite_intervals": "Width and Winkler CSV means use finite values. Unbounded fractions use all test intervals and are pooled by test interval count in summaries and comparisons.",
            "n_finite_pairs": "Number of test molecules with finite width and Winkler score for both the candidate and its baseline, pooled across runs contributing to the metric. CSV counts use standard_split as the baseline.",
            "worst_tanimoto_tertile_cov_gap": "Largest shortfall from nominal coverage across the three prespecified Tanimoto tertiles defined on calibration, omitting empty test bins.",
            "ranking_roster": "Models with seed and ensemble RMSE for all three regimes; per-seed rows use the seed-matched subset.",
            "ties": "Average ranks for correlation and rank deltas; top-k ties resolve by model family and recipe.",
            "required_seeds": args.require_seeds,
            "density_ratio": "Clipped test/calibration density odds from 5 stratified folds. Preprocessing and logistic regression fit on each fold's unlabeled fitting covariates, with fold-specific prior correction. The weighted quantile includes the test atom at infinity.",
            "mahalanobis": "Empirical radial Mahalanobis shift-similarity kernel using distances from the training center.",
            "fine_tuned_embeddings": "The training pipeline exports seed 0 embeddings, shared across prediction seeds.",
            "aci": "Immediate feedback uses year and molecule-ID order. Batched feedback releases whole documents, with a year batch for rows lacking a document and one final batch for undated rows lacking a document. Each batch updates alpha once using its mean error rate.",
            "aci_chronology": "Only ACI runs with finite years and strictly successive train, calibration and test years enter aggregate tables and comparisons. Ordering within a publication year uses molecule IDs. The per-run and abstention tables include a rolling_aci alias for chronological online_aci rows for step 10.",
            "abstention": "For constant widths, every throughput uses full-test MAE and the square root of full-test mean squared error.",
        },
        "leaderboard_stability": grouped_inference(
            inversion[inversion["ranking_basis"] != "seed_mean_rmse"], regime_keys,
            ["kendall_tau", "spearman_rho", "top1_retained", "top3_overlap_fraction"],
            rng, args.bootstrap_reps, paired=False,
        ),
        "leaderboard_shift": grouped_inference(
            changes, [*regime_keys, "model_family", "recipe"], ["rmse_delta", "relative_rmse"],
            rng, args.bootstrap_reps,
        ),
        "recipe_brittleness": grouped_inference(
            brittleness[brittleness["ranking_basis"] != "seed_mean_rmse"], [*regime_keys, "recipe"],
            ["mean_rank_delta", "mean_relative_rmse_degradation"], rng, args.bootstrap_reps,
        ),
        "conformal_comparisons": conformal_tests(aggregate, rng, args.bootstrap_reps),
    }
    summary = aggregate.groupby(
        ["regime", "prediction", *METHOD_KEYS], dropna=False, as_index=False,
    ).agg(
        n_runs=("task_id", "size"),
        n_endpoints=("task_id", "nunique"),
        n_test=("n_test", "sum"),
        n_unbounded_intervals=("n_unbounded_intervals", "sum"),
        n_finite_intervals=("n_finite_intervals", "sum"),
        n_finite_pairs=("n_finite_pairs", "sum"),
        **{metric: (metric, "mean") for metric in [
            *[metric for metric in METRICS if metric != "unbounded_interval_frac"],
            "nominal_coverage", "mid_bin_coverage", "id_bin_coverage", "weight_clipped_fraction",
            "worst_bin_coverage_gap",
        ]},
    )
    summary["unbounded_interval_frac"] = summary["n_unbounded_intervals"] / summary["n_test"]
    summary["unbounded_fraction"] = summary["unbounded_interval_frac"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "leaderboard_summary": leaderboard,
        "leaderboard_inversion": inversion,
        "recipe_brittleness": brittleness,
        "conformal_results_per_run": with_legacy_aci_alias(intervals.loc[:, ~intervals.columns.str.startswith("_")]),
        "conformal_summary_by_method": summary,
    }
    if utility is not None:
        tables["abstention_utility"] = with_legacy_aci_alias(utility)
    for filename, table in tables.items():
        table.to_csv(args.out_dir / f"{filename}.csv", index=False)
    (args.out_dir / "statistical_tests.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def parse_seeds(value):
    try:
        seeds = [int(seed) for seed in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of seed IDs") from exc
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Seed IDs must be unique and nonnegative")
    return sorted(seeds)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing splits/ and descriptors")
    parser.add_argument("--transfer-pred-dir", type=Path, help="Additional directory with external transfer predictions")
    parser.add_argument("--transfer-data-dir", type=Path, help="Directory containing external transfer splits/")
    parser.add_argument("--emb-dir", type=Path, help="Frozen NPZ directory (default: sibling embeddings/)")
    parser.add_argument("--ft-emb-dir", type=Path, help="Fine-tuned NPZ directory (default: sibling ft_embeddings/)")
    inventory = parser.add_mutually_exclusive_group()
    inventory.add_argument(
        "--require-fm-embeddings", action="store_true", default=None,
        help="Require matching FM NPZ files (default: enabled when the frozen directory exists)",
    )
    inventory.add_argument(
        "--allow-missing-embeddings", action="store_false", dest="require_fm_embeddings",
        help="Allow available embeddings or descriptors when expected FM artifacts are missing",
    )
    parser.add_argument(
        "--require-seeds", type=parse_seeds, default=SEEDS, metavar="0,1,2,3,4",
        help="Required prediction seed IDs (default: 0,1,2,3,4)",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--weight-clip", type=float, default=20.0, help="Clip density ratios to [1/clip, clip]")
    parser.add_argument("--aci-window", type=int, help="Rolling window length (default: full calibration size)")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="Maximum numerical library CPU threads")
    args = parser.parse_args()
    positive = [args.pca_dim, args.bootstrap_reps, args.threads]
    if args.aci_window is not None:
        positive.append(args.aci_window)
    if min(positive) < 1 or args.bootstrap_seed < 0 or not np.isfinite(args.weight_clip) or args.weight_clip < 1:
        parser.error("Expected positive sizes, a nonnegative bootstrap seed, and a finite weight clip >= 1")
    args.data_dir = args.data_dir.resolve()
    args.emb_dir = args.emb_dir or args.data_dir.parent / "embeddings"
    args.ft_emb_dir = args.ft_emb_dir or args.data_dir.parent / "ft_embeddings"
    if args.require_fm_embeddings is None:
        args.require_fm_embeddings = args.emb_dir.exists()
    return args


def prediction_groups(args):
    paths = {path.resolve() for path in args.pred_dir.glob("*.parquet")}
    if args.transfer_pred_dir is not None:
        external = {path.resolve() for path in args.transfer_pred_dir.glob("*__transfer_*__external.parquet")}
        if not external:
            raise FileNotFoundError(f"No external transfer predictions in {args.transfer_pred_dir}")
        paths.update(external)
    if not paths:
        raise FileNotFoundError(f"No prediction parquets in {args.pred_dir}")
    groups = {}
    seen = {}
    for path in sorted(paths):
        key = tuple(path.stem.split("__"))
        if len(key) != 4 or not all(key):
            raise ValueError(f"Invalid prediction parquet name: {path.name}")
        if key in seen:
            raise ValueError(f"Duplicate predictions for {path.stem}: {seen[key]} and {path}")
        seen[key] = path
        groups.setdefault(key[2:], []).append((key, path))
    return groups


def embedding_inventory(args, groups):
    frozen, fine_tuned = (
        {path.stem: path for path in sorted(directory.glob("*.npz")) if path.is_file()}
        for directory in (args.emb_dir, args.ft_emb_dir)
    )
    print(f"Discovered {len(frozen)} frozen .npz files in {args.emb_dir}", flush=True)
    print(f"Discovered {len(fine_tuned)} fine-tuned .npz files in {args.ft_emb_dir}", flush=True)
    if args.require_fm_embeddings:
        missing = set()
        if not frozen:
            missing.add(f"at least one frozen .npz in {args.emb_dir}")
        for jobs in groups.values():
            for key, _ in jobs:
                model, recipe = key[:2]
                is_fine_tuned_fm = recipe in ("lora", "full_ft")
                is_fm = model in FM_FAMILIES or recipe.startswith("frozen_") or is_fine_tuned_fm
                if is_fm and model not in frozen:
                    missing.add(str(args.emb_dir / f"{model}.npz"))
                if is_fine_tuned_fm and "__".join(key) not in fine_tuned:
                    missing.add(str(args.ft_emb_dir / ("__".join(key) + ".npz")))
        if missing:
            raise FileNotFoundError("Missing required FM embeddings:\n  " + "\n  ".join(sorted(missing)))
    return frozen, fine_tuned


def split_path_for(args, task, regime, jobs):
    relative = Path("splits") / f"{task}__{regime}.parquet"
    if regime != "external" or not task.startswith("transfer_"):
        return args.data_dir / relative
    if args.transfer_data_dir is not None:
        return args.transfer_data_dir / relative
    roots = dict.fromkeys([args.data_dir, *(path.parent for _, path in jobs)])
    for root in roots:
        if (root / relative).is_file():
            return root / relative
    raise FileNotFoundError(f"No external split {relative} in {', '.join(map(str, roots))}; use --transfer-data-dir")


def descriptor_paths(*roots):
    for root in roots:
        paths = (root / "ecfp4_2048.npz", root / "rdkit2d.npz")
        if all(path.is_file() for path in paths):
            return paths
    return None


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    groups = prediction_groups(args)
    frozen, fine_tuned = embedding_inventory(args, groups)
    leaderboard, interval_frames = [], []
    utility_csv = args.out_dir / "abstention_utility.csv"
    if utility_csv.exists():
        utility_csv.unlink()
    utility_cols = None
    with threadpool_limits(limits=args.threads):
        for (task, regime), jobs in sorted(groups.items()):
            split_path = split_path_for(args, task, regime, jobs)
            split = pd.read_parquet(split_path)
            if split["mol_id"].isna().any() or split["mol_id"].duplicated().any():
                raise ValueError(f"{split_path}: expected unique, nonmissing molecule IDs")
            artifacts = frozen, fine_tuned, descriptor_paths(split_path.parent.parent, args.data_dir)
            cache = {}
            split_intervals, split_utility = [], []
            for key, path in jobs:
                print(f"Analyzing {path.stem}", flush=True)
                scores, conformal, abstention = analyze_predictions(key, path, split, artifacts, args, cache)
                leaderboard.extend(scores)
                split_intervals.extend(conformal)
                split_utility.extend(abstention)
            if split_intervals:
                interval_frames.append(pd.DataFrame(split_intervals))
            if split_utility:
                util_df = with_legacy_aci_alias(pd.DataFrame(split_utility))
                if utility_cols is None:
                    utility_cols = list(util_df.columns)
                    util_df.to_csv(utility_csv, mode="w", header=True, index=False)
                else:
                    util_df.reindex(columns=utility_cols).to_csv(utility_csv, mode="a", header=False, index=False)
                del util_df
            del split_intervals, split_utility
            cache.clear()
            gc.collect()
    intervals_df = pd.concat(interval_frames, ignore_index=True) if interval_frames else pd.DataFrame()
    del interval_frames
    gc.collect()
    write_results(args, pd.DataFrame(leaderboard), intervals_df, None)


if __name__ == "__main__":
    main()
