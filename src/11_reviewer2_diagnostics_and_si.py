#!/usr/bin/env python3
"""
Phase 1 Reviewer #2 supplemental diagnostics and machine-readable SI tables.

Generates strictly from existing curated splits, saved prediction parquets, and
Step 08 analysis outputs (no retraining, no Step 08 recomputation):
  - outputs/analysis/reviewer2_supplemental_checks.json
  - outputs/si/table_S1_dataset_provenance.csv
  - outputs/si/table_S2_model_matrix_and_hparams.csv
  - outputs/si/table_S3_full_per_endpoint_metrics.csv
  - outputs/si/table_S3b_temporal_r2_decomposition.csv
  - outputs/si/table_S4_conformal_deployment_stratified.csv
"""
import importlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "outputs" / "data"
EMB_DIR = PROJECT_ROOT / "outputs" / "embeddings"
FT_EMB_DIR = PROJECT_ROOT / "outputs" / "ft_embeddings"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
SI_DIR = PROJECT_ROOT / "outputs" / "si"

REGIMES = ("random", "scaffold", "temporal")
NOMINAL_COV = 0.90
BOOT_REPS = 4000
BOOT_SEED = 42

METHOD_META = {
    "standard_split": ("Inductive (Train+Cal)", "Standard split conformal"),
    "tanimoto_mondrian": ("Inductive (Train+Cal)", "Tanimoto-similarity Mondrian conformal"),
    "emb_mahalanobis_weighted": ("Inductive (Train+Cal)", "Embedding-Mahalanobis weighted conformal"),
    "emb_density_ratio_weighted": ("Transductive (Unlabeled Target)", "Cross-fitted density-ratio weighted conformal"),
    "online_aci_batched": ("Sequential Document-Batched Feedback", "Document-batched adaptive conformal inference"),
    "online_aci": ("Sequential Immediate Feedback (Upper Bound)", "Immediate online adaptive conformal inference"),
}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8", newline="") as tmp:
            tmp_path = Path(tmp.name)
            frame.to_csv(tmp, index=False)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = BOOT_REPS, seed: int = BOOT_SEED) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(lo), float(hi)]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, cand)
        adj[idx] = running_max
    return [float(x) for x in adj]


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_i, idx in enumerate(order):
        rank = m - rev_i
        cand = min(1.0, (m / rank) * float(pvals[idx]))
        running_min = min(running_min, cand)
        adj[idx] = running_min
    return [float(x) for x in adj]


def safe_wilcoxon(vals: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or np.all(arr == 0):
        return 0.0, 1.0
    stat, p = wilcoxon(arr)
    return float(stat), float(p)


def compute_within_endpoint_family_tau(leaderboard: pd.DataFrame) -> dict:
    rows = leaderboard[(leaderboard["prediction"] == "ensemble") & leaderboard["task_id"].str.startswith("chembl_")].copy()
    model_rmse = rows.pivot(index=["task_id", "model_family", "recipe"], columns="regime", values="rmse")
    model_rmse = model_rmse.reindex(columns=REGIMES).dropna()
    family_rmse = model_rmse.groupby(level=["task_id", "model_family"]).mean()
    endpoint_ranks = family_rmse.groupby(level="task_id").rank()

    pairs = {}
    for left, right in combinations(REGIMES, 2):
        per_ep = {}
        for task_id, grp in endpoint_ranks.groupby(level="task_id"):
            if len(grp) > 1:
                per_ep[str(task_id)] = float(kendalltau(grp[left], grp[right]).statistic)
        vals = np.array(list(per_ep.values()), dtype=np.float64)
        q25, q75 = np.quantile(vals, [0.25, 0.75])
        pairs[f"{left}->{right}"] = {
            "n_endpoints": int(len(vals)),
            "median": float(np.median(vals)),
            "mean": float(np.mean(vals)),
            "iqr": [float(q25), float(q75)],
            "bootstrap_ci95_mean": bootstrap_mean_ci(vals),
            "per_endpoint": per_ep,
        }
    return pairs


def compute_metrics_and_r2_oos(manifest: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    split_paths = sorted((DATA_DIR / "splits").glob("*.parquet"))
    split_cache = {}
    split_stats = {}
    for sp in split_paths:
        task_id, regime = sp.stem.split("__")
        sdf = pd.read_parquet(sp, columns=["mol_id", "split", "y"])
        tr = sdf[sdf["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        te = sdf[sdf["split"] == "test"]["y"].to_numpy(dtype=np.float64)
        y_tr_mu = float(np.mean(tr))
        y_tr_sd = float(np.std(tr, ddof=0))
        y_te_mu = float(np.mean(te))
        y_te_sd = float(np.std(te, ddof=0))
        mse_tr_mean = float(np.mean((te - y_tr_mu) ** 2))
        var_te = float(np.var(te, ddof=0))
        split_cache[(task_id, regime)] = (sdf, mse_tr_mean, y_tr_mu, y_tr_sd, y_te_mu, y_te_sd)
        split_stats[(task_id, regime)] = {
            "n_train": int((sdf["split"] == "train").sum()),
            "n_cal": int((sdf["split"] == "cal").sum()),
            "n_test": int((sdf["split"] == "test").sum()),
            "y_train_mean": y_tr_mu,
            "y_train_std": y_tr_sd,
            "y_test_mean": y_te_mu,
            "y_test_std": y_te_sd,
            "mean_shift": float(y_te_mu - y_tr_mu),
            "std_ratio": float(y_te_sd / y_tr_sd) if y_tr_sd > 1e-12 else float("nan"),
            "mse_train_mean": mse_tr_mean,
            "rmse_train_mean": float(np.sqrt(mse_tr_mean)),
            "r2_train_mean_vs_oracle_test": float(1.0 - mse_tr_mean / var_te) if var_te > 1e-12 else float("nan"),
        }

    rows = []
    for pp in sorted(PRED_DIR.glob("*.parquet")):
        fam, rec, task_id, regime = pp.stem.split("__")
        _, mse_tr_mean, y_tr_mu, _, y_te_mu, y_te_sd = split_cache[(task_id, regime)]
        pdf = pd.read_parquet(pp, columns=["split", "y_true", "pred_mean"])
        te = pdf[pdf["split"] == "test"]
        yt = te["y_true"].to_numpy(dtype=np.float64)
        yp = te["pred_mean"].to_numpy(dtype=np.float64)
        diff = yp - yt
        mse = float(np.mean(diff ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(diff)))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - np.sum(diff ** 2) / ss_tot) if ss_tot > 1e-12 else float("nan")
        r2_oos = float(1.0 - mse / mse_tr_mean) if mse_tr_mean > 1e-12 else float("nan")
        sp = float(spearmanr(yt, yp).statistic) if len(yt) > 2 and np.std(yp) > 1e-12 else float("nan")
        pe = float(pearsonr(yt, yp).statistic) if len(yt) > 2 and np.std(yp) > 1e-12 else float("nan")
        rows.append({
            "task_id": task_id,
            "regime": regime,
            "model_family": fam,
            "recipe": rec,
            "n_test": int(len(yt)),
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "r2_oos": r2_oos,
            "pearson": pe,
            "spearman": sp,
            "y_train_mean": y_tr_mu,
            "y_test_mean": y_te_mu,
            "y_test_std": y_te_sd,
            "rmse_train_mean_baseline": float(np.sqrt(mse_tr_mean)),
        })

    table_s3 = pd.DataFrame(rows).sort_values(["task_id", "regime", "rmse", "model_family", "recipe"]).reset_index(drop=True)
    if len(table_s3) != 781:
        raise RuntimeError(f"Expected 781 rows in Table S3, got {len(table_s3)}")
    if table_s3[["rmse", "r2_oos"]].isna().any().any():
        raise RuntimeError("Unexpected NaNs in Table S3 rmse or r2_oos")

    # Build ChEMBL strict temporal R2_OOS decomposition
    chembl_temp = table_s3[table_s3["task_id"].str.startswith("chembl_") & (table_s3["regime"] == "temporal")]
    per_ep_summary = {}
    s3b_rows = []
    for task_id, grp in chembl_temp.groupby("task_id", sort=True):
        st = split_stats[(task_id, "temporal")]
        grp_sorted = grp.sort_values("rmse", kind="stable")
        best = grp_sorted.iloc[0]
        med_r2 = float(grp["r2"].median())
        med_r2_oos = float(grp["r2_oos"].median())
        med_sp = float(grp["spearman"].median())
        if med_sp < 0:
            mech = "Mechanism B: Counter-screen floor / concept shift (negative Spearman rho)"
        elif float(best["r2"]) < 0 and float(best["r2_oos"]) > 0:
            mech = "Mechanism A: Marginal potency/variance shift vs oracle test mean (positive R2_OOS & rho)"
        else:
            mech = "Positive standard R2 and R2_OOS"

        ep_rec = {
            **st,
            "n_models": int(len(grp)),
            "best_model_by_rmse": f"{best['model_family']}__{best['recipe']}",
            "best_rmse": float(best["rmse"]),
            "best_r2": float(best["r2"]),
            "best_r2_oos": float(best["r2_oos"]),
            "best_spearman": float(best["spearman"]),
            "median_r2": med_r2,
            "median_r2_oos": med_r2_oos,
            "median_spearman": med_sp,
            "mechanism_class": mech,
        }
        per_ep_summary[str(task_id)] = ep_rec
        s3b_rows.append({"task_id": task_id, **ep_rec})

    table_s3b = pd.DataFrame(s3b_rows).sort_values("task_id").reset_index(drop=True)
    return per_ep_summary, table_s3, table_s3b


def compute_positive_rho_sensitivity(
    leaderboard: pd.DataFrame, inversion: pd.DataFrame, brittleness: pd.DataFrame
) -> dict:
    excluded = ["chembl_CYP2C19_pIC50", "chembl_CYP2D6_pIC50"]
    inv_sub = inversion[
        (inversion["ranking_basis"] == "ensemble_rmse")
        & inversion["task_id"].str.startswith("chembl_")
        & ~inversion["task_id"].isin(excluded)
    ].copy()
    stability_all_matched = {}
    for (r_from, r_to), grp in inv_sub.groupby(["regime_from", "regime_to"], sort=True):
        key = f"{r_from}->{r_to}"
        stability_all_matched[key] = {"n_endpoints": int(grp["task_id"].nunique())}
        for metric in ("kendall_tau", "spearman_rho", "top1_retained", "top3_overlap_fraction"):
            vals = grp[metric].to_numpy(dtype=np.float64)
            stability_all_matched[key][metric] = {
                "mean": float(np.mean(vals)),
                "bootstrap_ci95": bootstrap_mean_ci(vals),
            }

    # Fixed 16-model roster (exclude unimol2 lora/full_ft so all 9 tasks share identical 16 models)
    lb_sub = leaderboard[
        (leaderboard["prediction"] == "ensemble")
        & leaderboard["task_id"].str.startswith("chembl_")
        & ~leaderboard["task_id"].isin(excluded)
        & ~((leaderboard["model_family"] == "unimol2") & leaderboard["recipe"].isin(["lora", "full_ft"]))
    ].copy()
    fixed16_rows = []
    for task_id, tgrp in lb_sub.groupby("task_id", sort=True):
        mat = tgrp.pivot(index=["model_family", "recipe"], columns="regime", values="rmse").reindex(columns=REGIMES).dropna()
        for r_from, r_to in combinations(REGIMES, 2):
            a, b = mat[r_from], mat[r_to]
            ra, rb = rankdata(a), rankdata(b)
            oa = a.sort_values(kind="stable").index
            ob = b.sort_values(kind="stable").index
            fixed16_rows.append({
                "task_id": task_id,
                "pair": f"{r_from}->{r_to}",
                "n_models": len(mat),
                "kendall_tau": float(kendalltau(ra, rb).statistic),
                "spearman_rho": float(spearmanr(ra, rb).statistic),
                "top1_retained": int(oa[0] == ob[0]),
                "top3_overlap_fraction": float(len(oa[:3].intersection(ob[:3])) / 3.0),
            })
    f16_df = pd.DataFrame(fixed16_rows)
    stability_fixed16 = {}
    for pair, grp in f16_df.groupby("pair", sort=True):
        stability_fixed16[pair] = {"n_endpoints": int(grp["task_id"].nunique()), "n_models": int(grp["n_models"].iloc[0])}
        for metric in ("kendall_tau", "spearman_rho", "top1_retained", "top3_overlap_fraction"):
            vals = grp[metric].to_numpy(dtype=np.float64)
            stability_fixed16[pair][metric] = {
                "mean": float(np.mean(vals)),
                "bootstrap_ci95": bootstrap_mean_ci(vals),
            }

    brit_sub = brittleness[
        (brittleness["ranking_basis"] == "ensemble_rmse")
        & (brittleness["regime_from"] == "random")
        & (brittleness["regime_to"] == "temporal")
        & brittleness["task_id"].str.startswith("chembl_")
        & ~brittleness["task_id"].isin(excluded)
    ].copy()
    recipe_summary = {}
    for recipe, grp in brit_sub.groupby("recipe", sort=True):
        rd = grp["mean_rank_delta"].to_numpy(dtype=np.float64)
        deg = grp["mean_relative_rmse_degradation"].to_numpy(dtype=np.float64)
        _, p_rd = safe_wilcoxon(rd)
        _, p_deg = safe_wilcoxon(deg)
        recipe_summary[str(recipe)] = {
            "n_endpoints": int(len(grp)),
            "mean_rank_delta": float(np.mean(rd)),
            "rank_delta_ci95": bootstrap_mean_ci(rd),
            "rank_delta_wilcoxon_p": p_rd,
            "mean_relative_rmse_degradation": float(np.mean(deg)),
            "rel_rmse_deg_ci95": bootstrap_mean_ci(deg),
            "rel_rmse_deg_wilcoxon_p": p_deg,
        }

    return {
        "excluded_negative_rho_endpoints": excluded,
        "n_endpoints": 9,
        "leaderboard_stability_all_matched": stability_all_matched,
        "leaderboard_stability_fixed16": stability_fixed16,
        "recipe_brittleness_random_to_temporal": recipe_summary,
    }


def compute_per_endpoint_calibration_error(cpr: pd.DataFrame) -> dict:
    sub = cpr[
        (cpr["prediction"] == "ensemble")
        & (cpr["score"] == "pred_std_normalized")
        & cpr["task_id"].str.startswith("chembl_")
        & (cpr["regime"] == "temporal")
        & cpr["method_alias_of"].isna()
    ].copy()
    gamma = sub["gamma"].to_numpy(dtype=float, na_value=np.nan)
    keep_aci = (~sub["method"].isin(["online_aci", "online_aci_batched"])) | np.isclose(gamma, 0.05) | (
        sub["method"].eq("online_aci_batched") & sub["gamma"].isna()
    )
    sub = sub[keep_aci & sub["method"].isin(METHOD_META.keys())].copy()

    # Exact matched_wrappers logic from 10_make_jcim_figures.py
    run_keys = ["task_id", "regime", "model_family", "recipe"]
    cells = sub.groupby([*run_keys, "method"], as_index=False)["coverage"].mean()
    method_counts = cells.groupby(run_keys)["method"].transform("size")
    matched = cells[method_counts == len(METHOD_META)].copy()

    ep_cov = matched.groupby(["task_id", "method"], as_index=False)["coverage"].mean()
    ep_cov["abs_err"] = np.abs(ep_cov["coverage"] - NOMINAL_COV)
    piv_cov = ep_cov.pivot(index="task_id", columns="method", values="coverage")
    piv_err = ep_cov.pivot(index="task_id", columns="method", values="abs_err")

    per_method = {}
    base_err = piv_err["standard_split"]
    for method in METHOD_META:
        c = piv_cov[method]
        e = piv_err[method]
        rec = {
            "n_endpoints": int(len(c)),
            "n_matched_runs_total": int(len(matched[matched["method"] == method])),
            "mean_cov": float(c.mean()),
            "min_cov": float(c.min()),
            "max_cov": float(c.max()),
            "mean_abs_err": float(e.mean()),
            "median_abs_err": float(e.median()),
            "abs_err_ci95": bootstrap_mean_ci(e.to_numpy()),
            "per_endpoint_coverage": {str(k): float(v) for k, v in c.items()},
            "per_endpoint_abs_err": {str(k): float(v) for k, v in e.items()},
        }
        if method != "standard_split":
            delta = (e - base_err).to_numpy(dtype=np.float64)
            stat, pval = safe_wilcoxon(delta)
            rec["delta_abs_err_vs_standard"] = {
                "mean": float(np.mean(delta)),
                "bootstrap_ci95": bootstrap_mean_ci(delta),
                "wilcoxon_statistic": stat,
                "wilcoxon_pvalue": pval,
            }
        per_method[method] = rec
    return per_method


def compute_paired_frozen_vs_ft(cpr: pd.DataFrame) -> dict:
    sub = cpr[
        (cpr["prediction"] == "ensemble")
        & (cpr["score"] == "pred_std_normalized")
        & cpr["task_id"].str.startswith("chembl_")
        & (cpr["regime"] == "temporal")
        & cpr["method_alias_of"].isna()
    ].copy()
    space = sub["embedding_space"].fillna("")
    frozen = sub[space.eq("frozen:" + sub["model_family"])].copy()
    tuned = sub[space.eq("fine_tuned:" + sub["model_family"] + ":" + sub["recipe"])].copy()
    keys = ["task_id", "regime", "model_family", "recipe", "method"]
    metrics = ["ood_bin_coverage", "coverage", "winkler_score", "worst_tanimoto_tertile_cov_gap"]
    paired = frozen[[*keys, *metrics]].merge(tuned[[*keys, *metrics]], on=keys, suffixes=("_frozen", "_tuned"))

    summary = {}
    for method, grp in paired.groupby("method", sort=True):
        rec = {
            "n_paired_runs": int(len(grp)),
            "n_endpoints": int(grp["task_id"].nunique()),
            "metrics": {},
        }
        for m in metrics:
            ep = grp.groupby("task_id")[[f"{m}_frozen", f"{m}_tuned"]].mean()
            delta = (ep[f"{m}_tuned"] - ep[f"{m}_frozen"]).to_numpy(dtype=np.float64)
            stat, pval = safe_wilcoxon(delta)
            rec["metrics"][m] = {
                "frozen_endpoint_mean": float(ep[f"{m}_frozen"].mean()),
                "fine_tuned_endpoint_mean": float(ep[f"{m}_tuned"].mean()),
                "delta_tuned_minus_frozen_mean": float(np.mean(delta)),
                "bootstrap_ci95": bootstrap_mean_ci(delta),
                "wilcoxon_statistic": stat,
                "wilcoxon_pvalue": pval,
            }
        summary[str(method)] = rec
    return summary


def compute_primary_multiplicity(st: dict, cal_err: dict, paired_ft: dict) -> dict:
    tests = []

    # Family A: 7 adaptation recipes on Random -> Temporal rank shift
    rb = [
        r
        for r in st["recipe_brittleness"]
        if r.get("regime_from") == "random"
        and r.get("regime_to") == "temporal"
        and r.get("ranking_basis") == "ensemble_rmse"
        and r.get("metric") == "mean_rank_delta"
    ]
    for r in sorted(rb, key=lambda x: x["recipe"]):
        tests.append({
            "family": "A_recipe_temporal_rank_shift",
            "hypothesis": f"{r['recipe']} mean_rank_delta (random->temporal)",
            "n_endpoints": int(r["n_endpoints"]),
            "estimate": float(r["mean"]),
            "ci95": [float(x) for x in r["bootstrap_ci95"]],
            "raw_wilcoxon_p": float(r["wilcoxon_pvalue"]),
        })

    # Family B1-B3: Mahalanobis vs Mondrian / Standard across 4 frozen FM spaces
    cc = st["conformal_comparisons"]
    frozen_fms = ["frozen:chemberta2", "frozen:molformer_xl", "frozen:minimol", "frozen:unimol2"]
    lookup = {
        (r.get("regime"), r.get("prediction"), r.get("score"), r.get("method"), r.get("baseline"), r.get("embedding_space"), r.get("metric")): r
        for r in cc
    }
    for fam_name, baseline, metric in [
        ("B1_mahalanobis_vs_mondrian_winkler", "tanimoto_mondrian", "winkler_score"),
        ("B2_mahalanobis_vs_mondrian_worst_gap", "tanimoto_mondrian", "worst_tanimoto_tertile_cov_gap"),
        ("B3_mahalanobis_vs_standard_worst_gap", "standard_split", "worst_tanimoto_tertile_cov_gap"),
    ]:
        for space in frozen_fms:
            r = lookup[("temporal", "ensemble", "pred_std_normalized", "emb_mahalanobis_weighted", baseline, space, metric)]
            tests.append({
                "family": fam_name,
                "hypothesis": f"mahalanobis({space}) vs {baseline} on {metric}",
                "n_endpoints": int(r["n_endpoints"]),
                "estimate": float(r["mean"]),
                "ci95": [float(x) for x in r["bootstrap_ci95"]],
                "raw_wilcoxon_p": float(r["wilcoxon_pvalue"]),
            })

    # Family B4: ACI vs Standard split on per-endpoint |cov_e - 0.90|
    for method in ["online_aci_batched", "online_aci"]:
        d = cal_err[method]["delta_abs_err_vs_standard"]
        tests.append({
            "family": "B4_aci_vs_standard_abs_cov_err",
            "hypothesis": f"{method} vs standard_split on per-endpoint |cov_e - 0.90|",
            "n_endpoints": int(cal_err[method]["n_endpoints"]),
            "estimate": float(d["mean"]),
            "ci95": d["bootstrap_ci95"],
            "raw_wilcoxon_p": float(d["wilcoxon_pvalue"]),
        })

    # Family B5: Paired Fine-Tuned vs Frozen on OOD tertile coverage
    for method in ["emb_mahalanobis_weighted", "emb_density_ratio_weighted"]:
        m = paired_ft[method]["metrics"]["ood_bin_coverage"]
        tests.append({
            "family": "B5_ft_vs_frozen_ood_cov",
            "hypothesis": f"{method} fine_tuned vs frozen ood_bin_coverage",
            "n_endpoints": int(paired_ft[method]["n_endpoints"]),
            "estimate": float(m["delta_tuned_minus_frozen_mean"]),
            "ci95": m["bootstrap_ci95"],
            "raw_wilcoxon_p": float(m["wilcoxon_pvalue"]),
        })

    # Within-family adjustments
    by_fam: dict[str, list[int]] = {}
    for i, t in enumerate(tests):
        by_fam.setdefault(t["family"], []).append(i)
    for idxs in by_fam.values():
        pvals = [tests[i]["raw_wilcoxon_p"] for i in idxs]
        ph = holm_bonferroni(pvals)
        qb = benjamini_hochberg(pvals)
        for pos, i in enumerate(idxs):
            tests[i]["p_holm_family"] = ph[pos]
            tests[i]["q_bh_family"] = qb[pos]

    # Global adjustments across all 23 primary tests
    all_p = [t["raw_wilcoxon_p"] for t in tests]
    ph_all = holm_bonferroni(all_p)
    qb_all = benjamini_hochberg(all_p)
    for i, t in enumerate(tests):
        t["p_holm_global"] = ph_all[i]
        t["q_bh_global"] = qb_all[i]

    return {"n_primary_tests": len(tests), "tests": tests}


def build_table_s1(manifest: dict) -> pd.DataFrame:
    fetch_mod = importlib.import_module("01_fetch_chembl_api")
    endpoints_cfg = fetch_mod.ENDPOINTS
    units_map = {
        "hERG_pIC50": ("pIC50", "target_chembl_id=CHEMBL240; IC50 '='; confidence_score>=8"),
        "CYP3A4_pIC50": ("pIC50", "target_chembl_id=CHEMBL340; IC50 '='; confidence_score>=8"),
        "CYP2D6_pIC50": ("pIC50", "target_chembl_id=CHEMBL289; IC50 '='; confidence_score>=8"),
        "CYP2C9_pIC50": ("pIC50", "target_chembl_id=CHEMBL3397; IC50 '='; confidence_score>=8"),
        "CYP1A2_pIC50": ("pIC50", "target_chembl_id=CHEMBL3356; IC50 '='; confidence_score>=8"),
        "CYP2C19_pIC50": ("pIC50", "target_chembl_id=CHEMBL3622; IC50 '='; confidence_score>=8"),
        "ABCB1_Pgp_pIC50": ("pIC50", "target_chembl_id=CHEMBL4302; IC50 '='; confidence_score>=8"),
        "LogD": ("LogD", "standard_type in {LogD, LogD7.4}; '='"),
        "Solubility": ("log10(uM)", "standard_type=Solubility; '='; nM/uM harmonized to log10(uM)"),
        "Caco2_Papp": ("log10(10^-6 cm/s)", "standard_type=Papp; assay_type=A; Caco-2 A->B (excl. pure B->A)"),
        "PPB_Fu": ("log10(% unbound)", "standard_type in {PPB, Fu}; assay_type=A; human; fu%=100-PPB% floored at 0.05%"),
    }
    biogen_units = {
        "biogen_HLM_CLint": "log10(mL/min/kg)",
        "biogen_RLM_CLint": "log10(mL/min/kg)",
        "biogen_MDR1_MDCK_ER": "log10(efflux ratio B-A/A-B)",
        "biogen_Solubility": "log10(ug/mL)",
        "biogen_PPB_Human": "log10(% unbound)",
        "biogen_PPB_Rat": "log10(% unbound)",
    }

    tasks = manifest["tasks"]
    splits = manifest["splits"]
    rows = []

    for split_key, srec in sorted(splits.items()):
        tid = srec["task_id"]
        reg = srec["regime"]
        trec = tasks[tid]
        if tid.startswith("chembl_"):
            ep = tid.removeprefix("chembl_")
            cfg = endpoints_cfg[ep]
            target = cfg["params"].get("target_chembl_id", "Assay/Property")
            units, qfilt = units_map[ep]
            t1 = trec["temporal_train_le"]
            cal_r = trec["temporal_cal_range"]
            t2g = trec["temporal_test_ge"]
            cutoff_note = (
                "Adaptive temporal cutoff (minimum-support rule)"
                if (t1, t2g) != (2021, 2024)
                else "Standard cutoff (<=2021 / 2022-2023 / >=2024)"
            )
            if ep in ("LogD", "PPB_Fu"):
                cutoff_note += "; algebraically harmonized ChEMBL tags"
            rows.append({
                "dataset_group": "ChEMBL 37",
                "task_id": tid,
                "target_chembl_id_or_source": target,
                "assay_query_filter": qfilt,
                "units": units,
                "license": trec["license"],
                "raw_rows": trec["filter_counts"]["raw_rows"],
                "n_dropped_discordant_asof_gt1": trec["n_dropped_discordant_asof_gt1"],
                "n_total": trec["n_total"],
                "temporal_train_le": t1,
                "temporal_cal_range": f"{cal_r[0]}-{cal_r[1]}",
                "temporal_test_ge": t2g,
                "regime": reg,
                "n_train": srec["n_train"],
                "n_cal": srec["n_cal"],
                "n_test": srec["n_test"],
                "median_max_tan_cal": srec["median_max_tan_cal"],
                "median_max_tan_test": srec["median_max_tan_test"],
                "notes": cutoff_note,
            })
        else:
            rows.append({
                "dataset_group": "Biogen Internal",
                "task_id": tid,
                "target_chembl_id_or_source": trec["source"],
                "assay_query_filter": trec["original_column"],
                "units": biogen_units[tid],
                "license": trec["license"],
                "raw_rows": "",
                "n_dropped_discordant_asof_gt1": "",
                "n_total": trec["n_total"],
                "temporal_train_le": "",
                "temporal_cal_range": "",
                "temporal_test_ge": "",
                "regime": reg,
                "n_train": srec["n_train"],
                "n_cal": srec["n_cal"],
                "n_test": srec["n_test"],
                "median_max_tan_cal": srec["median_max_tan_cal"],
                "median_max_tan_test": srec["median_max_tan_test"],
                "notes": "Fang et al. JCIM 2023 internal Random/Scaffold split",
            })

    # Add the 2 zero-overlap External Transfer splits
    ext_specs = [
        (
            "transfer_chembl_Solubility_to_biogen_Solubility",
            "chembl_Solubility -> biogen_Solubility",
            "log10(uM)",
            "CC BY-SA 3.0 / CC BY 4.0",
            "Biogen Solubility converted via y + 3 - log10(MW); 22 overlap rows dropped vs ChEMBL train+cal (0 overlap vs ChEMBL test).",
        ),
        (
            "transfer_chembl_PPB_Fu_to_biogen_PPB_Human",
            "chembl_PPB_Fu -> biogen_PPB_Human",
            "log10(% unbound)",
            "CC BY-SA 3.0 / CC BY 4.0",
            "11 overlap rows dropped vs ChEMBL train+cal (n=183); 1 compound RZVAJINKPMORJF appears in ChEMBL 2024-2025 test (n=182 sensitivity verified in ppb_external_overlap_sensitivity.json).",
        ),
    ]
    for tid, src_desc, units, lic, note in ext_specs:
        sp = DATA_DIR / "splits" / f"{tid}__external.parquet"
        df = pd.read_parquet(sp, columns=["split", "max_tanimoto_train"])
        cal = df[df["split"] == "cal"]["max_tanimoto_train"]
        test = df[df["split"] == "test"]["max_tanimoto_train"]
        rows.append({
            "dataset_group": "External Transfer",
            "task_id": tid,
            "target_chembl_id_or_source": src_desc,
            "assay_query_filter": "Zero InChIKey-14 overlap vs ChEMBL train+cal",
            "units": units,
            "license": lic,
            "raw_rows": "",
            "n_dropped_discordant_asof_gt1": "",
            "n_total": int(len(df)),
            "temporal_train_le": 2021,
            "temporal_cal_range": "2022-2023",
            "temporal_test_ge": "Biogen external",
            "regime": "external",
            "n_train": int((df["split"] == "train").sum()),
            "n_cal": int(len(cal)),
            "n_test": int(len(test)),
            "median_max_tan_cal": round(float(cal.median()), 4),
            "median_max_tan_test": round(float(test.median()), 4),
            "notes": note,
        })

    # Explicit record of pre-specified gate exclusion for ChEMBL HLM_CLint
    rows.append({
        "dataset_group": "ChEMBL 37 (Gate Excluded)",
        "task_id": "chembl_HLM_CLint",
        "target_chembl_id_or_source": "Human liver microsomes (assay_type=A)",
        "assay_query_filter": "standard_type=CL; standard_units=uL.min-1.mg-1; human microsomes",
        "units": "log10(uL/min/mg)",
        "license": "CC BY-SA 3.0",
        "raw_rows": "",
        "n_dropped_discordant_asof_gt1": "",
        "n_total": "<800 or n_test<60",
        "temporal_train_le": "",
        "temporal_cal_range": "",
        "temporal_test_ge": "",
        "regime": "excluded_by_gate",
        "n_train": 0,
        "n_cal": 0,
        "n_test": 0,
        "median_max_tan_cal": "",
        "median_max_tan_test": "",
        "notes": "Excluded by pre-specified N>=800, n_cal>=60, n_test>=60 gate (02_curate_and_split.py); microsomal clearance covered by Biogen HLM_CLint (N=3,085) & RLM_CLint (N=3,052).",
    })
    return pd.DataFrame(rows)


def build_table_s2() -> pd.DataFrame:
    # Count exact prediction parquets and ft_embeddings on disk per (family, recipe)
    pred_counts: dict[tuple[str, str], int] = {}
    for pp in PRED_DIR.glob("*.parquet"):
        fam, rec, _, _ = pp.stem.split("__")
        pred_counts[(fam, rec)] = pred_counts.get((fam, rec), 0) + 1

    ft_counts: dict[tuple[str, str], int] = {}
    for ep in FT_EMB_DIR.glob("*.npz"):
        fam, rec, _, _ = ep.stem.split("__")
        ft_counts[(fam, rec)] = ft_counts.get((fam, rec), 0) + 1

    specs = [
        ("lgbm", "ecfp_rdkit", "Tabular (ECFP4 + RDKit 2D)", "lightgbm (PyPI)", "MIT", "2264 (2048+216)", "GBDT", "n_estimators<=2000, lr=0.03, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, max_bin=63, early_stop=60", "Full 47/47"),
        ("catboost", "ecfp_rdkit", "Tabular (ECFP4 + RDKit 2D)", "catboost (PyPI)", "Apache-2.0", "2264 (2048+216)", "GBDT", "iterations<=2000, lr=0.04, depth=6, l2_leaf_reg=3.0, border_count=128, early_stop=80", "Full 47/47"),
        ("chemprop_v2", "dmpnn", "2D Molecular Graph", "chemprop==2.2.4", "MIT", "300 (hidden)", "~0.5M", "Adam + NoamLR (2-epoch warmup), max_epochs=50, batch_size=128, patience=10", "Full 47/47 + seed-0 embeddings"),
        ("chemprop_v2", "dmpnn_rdkit", "2D Graph + RDKit 2D", "chemprop==2.2.4", "MIT", "300 + 216 (300d predictor latent cached in ft_embeddings)", "~0.6M", "Adam + NoamLR (2-epoch warmup), max_epochs=50, batch_size=128, patience=10", "Full 47/47 + seed-0 embeddings"),
        ("chemberta2", "frozen_mlp", "1D SMILES Transformer", "DeepChem/ChemBERTa-77M-MTR", "MIT", "384", "3.28M backbone (frozen, no pooler) + 0.33M head", "AdamW (lr=1e-3, wd=1e-2) + CosineAnnealingLR, max_epochs=80, patience=12, batch_size<=512", "Full 47/47"),
        ("chemberta2", "frozen_fusion_lgbm", "1D SMILES + RDKit 2D", "DeepChem/ChemBERTa-77M-MTR + LightGBM", "MIT", "600 (384+216)", "Frozen + GBDT", "n_estimators<=2000, lr=0.03, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, max_bin=63, early_stop=60", "Full 47/47"),
        ("chemberta2", "lora", "1D SMILES Transformer", "DeepChem/ChemBERTa-77M-MTR + PEFT", "MIT", "384", "r=16, alpha=32 QKV LoRA + head", "AdamW (lr=3e-4, wd=1e-2) + 10% linear warmup + cosine decay, max_epochs=30, patience=5, bs=64", "Full 47/47 + seed-0 embeddings"),
        ("chemberta2", "full_ft", "1D SMILES Transformer", "DeepChem/ChemBERTa-77M-MTR", "MIT", "384", "3.28M trainable", "AdamW (backbone 3e-5, head 3e-4, wd=1e-2) + 10% warmup + cosine decay, max_epochs=20, patience=5, bs=64", "Full 47/47 + seed-0 embeddings"),
        ("molformer_xl", "frozen_mlp", "1D SMILES Transformer", "ibm/MoLFormer-XL-both-10pct", "Apache-2.0", "768", "44.4M backbone (frozen) + 0.53M head", "AdamW (lr=1e-3, wd=1e-2) + CosineAnnealingLR, max_epochs=80, patience=12, batch_size<=512", "Full 47/47"),
        ("molformer_xl", "frozen_fusion_lgbm", "1D SMILES + RDKit 2D", "ibm/MoLFormer-XL-both-10pct + LightGBM", "Apache-2.0 / MIT", "984 (768+216)", "Frozen + GBDT", "n_estimators<=2000, lr=0.03, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, max_bin=63, early_stop=60", "Full 47/47"),
        ("molformer_xl", "lora", "1D SMILES Transformer", "ibm/MoLFormer-XL-both-10pct + PEFT", "Apache-2.0", "768", "r=16, alpha=32 QKV LoRA + head", "AdamW (lr=3e-4, wd=1e-2) + 10% linear warmup + cosine decay, max_epochs=30, patience=5, bs=64", "Full 47/47 + seed-0 embeddings"),
        ("molformer_xl", "full_ft", "1D SMILES Transformer", "ibm/MoLFormer-XL-both-10pct", "Apache-2.0", "768", "44.4M trainable", "AdamW (backbone 2e-5, head 3e-4, wd=1e-2) + 10% warmup + cosine decay, max_epochs=20, patience=5, bs=64", "Full 47/47 + seed-0 embeddings"),
        ("minimol", "frozen_mlp", "2D Graph Foundation (MPNN++)", "graphcore-research/minimol (graphium==2.4.7)", "MIT", "512", "~10M backbone (frozen) + 0.40M head", "AdamW (lr=1e-3, wd=1e-2) + CosineAnnealingLR, max_epochs=80, patience=12, batch_size<=512", "Frozen-only scope (47/47)"),
        ("minimol", "frozen_fusion_lgbm", "2D Graph FM + RDKit 2D", "graphcore-research/minimol + LightGBM", "MIT", "728 (512+216)", "Frozen + GBDT", "n_estimators<=2000, lr=0.03, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, max_bin=63, early_stop=60", "Frozen-only scope (47/47)"),
        ("unimol2", "frozen_mlp", "3D Conformer Transformer", "unimol_tools==0.1.6 (84M)", "MIT", "768", "84M backbone (frozen) + 0.53M head", "AdamW (lr=1e-3, wd=1e-2) + CosineAnnealingLR, max_epochs=80, patience=12, batch_size<=512", "Full 47/47"),
        ("unimol2", "frozen_fusion_lgbm", "3D Conformer FM + RDKit 2D", "unimol_tools==0.1.6 (84M) + LightGBM", "MIT", "984 (768+216)", "Frozen + GBDT", "n_estimators<=2000, lr=0.03, num_leaves=31, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, max_bin=63, early_stop=60", "Full 47/47"),
        ("unimol2", "lora", "3D Conformer Transformer", "unimol_tools==0.1.6 (84M) + PEFT", "MIT", "768", "r=16, alpha=32 linear_q/k/v/o LoRA + head", "Constant-LR AdamW (lr=3e-4, wd=1e-2, no warmup/cosine), max_epochs=25, patience=5, bs=64 CLI (default 32, MAX_BATCH_PAIRS micro-batched)", "Compute-bounded subset: 4 ChEMBL triplets + Biogen HLM + MDR1 random (roster-invariant per roster_sensitivity_unimol2.json)"),
        ("unimol2", "full_ft", "3D Conformer Transformer", "unimol_tools==0.1.6 (84M)", "MIT", "768", "84M trainable", "Constant-LR AdamW (backbone 5e-5, head 3e-4, wd=1e-2, no warmup/cosine), max_epochs=20, patience=5, bs=64 CLI (default 32, MAX_BATCH_PAIRS micro-batched)", "Compute-bounded subset: 4 ChEMBL triplets + Biogen HLM (roster-invariant per roster_sensitivity_unimol2.json)"),
    ]

    rows = []
    for fam, rec, mod, ckpt, lic, dim, params, opt, scope in specs:
        n_sp = pred_counts.get((fam, rec), 0)
        rows.append({
            "model_family": fam,
            "recipe": rec,
            "modality": mod,
            "checkpoint_or_package": ckpt,
            "license": lic,
            "repr_dim": dim,
            "approx_params": params,
            "optimizer_and_lr_schedule": opt,
            "seeds": "0,1,2,3,4 (5 seeds)",
            "splits_completed": n_sp,
            "total_model_fits": n_sp * 5,
            "ft_npz_count": ft_counts.get((fam, rec), 0),
            "scope_notes": scope,
        })
    df = pd.DataFrame(rows)
    if df["splits_completed"].sum() != 781 or df["ft_npz_count"].sum() != 311:
        raise RuntimeError(f"Inventory mismatch: preds={df['splits_completed'].sum()}, ft={df['ft_npz_count'].sum()}")
    return df


def build_table_s4(
    csm: pd.DataFrame, cpr: pd.DataFrame, st: dict, cal_err: dict, mult: dict
) -> pd.DataFrame:
    # Build p-value lookup from statistical_tests.json (ensemble, temporal)
    cc = st["conformal_comparisons"]
    p_lookup = {}
    for r in cc:
        if r.get("prediction") == "ensemble" and r.get("regime") in ("temporal", "external"):
            k = (
                r.get("regime"),
                r.get("score"),
                r.get("method"),
                str(r.get("embedding_space") or ""),
                r.get("gamma"),
                r.get("baseline"),
                r.get("metric"),
            )
            p_lookup[k] = (r.get("mean"), r.get("wilcoxon_pvalue"))

    # Also lookup multiplicity adjusted p-values for primary rows
    mult_map = {t["hypothesis"]: (t["p_holm_family"], t["q_bh_family"], t["p_holm_global"], t["q_bh_global"]) for t in mult["tests"]}

    # Compute mean_abs_endpoint_cov_err directly from conformal_results_per_run.csv for all ChEMBL temporal & external ensemble rows
    cpr_ens = cpr[
        (cpr["prediction"] == "ensemble")
        & cpr["regime"].isin(["temporal", "external"])
        & cpr["method_alias_of"].isna()
    ].copy()
    cpr_ens["emb_clean"] = cpr_ens["embedding_space"].fillna("")
    # Filter to valid chronological ACI for temporal rows
    valid_aci = (~cpr_ens["method"].isin(["online_aci", "online_aci_batched"])) | cpr_ens["is_chronological_aci"]
    cpr_ens = cpr_ens[valid_aci]
    cpr_ens["gamma_key"] = cpr_ens["gamma"].map(lambda v: None if pd.isna(v) else float(v))
    ep_cov_tbl = cpr_ens.groupby(
        ["regime", "score", "method", "emb_clean", "gamma_key", "task_id"], dropna=False, as_index=False
    )["coverage"].mean()
    ep_cov_tbl["abs_err"] = np.abs(ep_cov_tbl["coverage"] - NOMINAL_COV)
    abs_err_series = ep_cov_tbl.groupby(
        ["regime", "score", "method", "emb_clean", "gamma_key"], dropna=False
    )["abs_err"].mean()
    abs_err_mean = {
        (reg_, sc_, m_, emb_, None if pd.isna(gk_) else float(gk_)): float(val_)
        for (reg_, sc_, m_, emb_, gk_), val_ in abs_err_series.items()
    }

    sub = csm[(csm["prediction"] == "ensemble") & csm["regime"].isin(["temporal", "external"])].copy()
    rows = []
    for _, r in sub.iterrows():
        m = str(r["method"])
        if m not in METHOD_META:
            continue
        reg = str(r["regime"])
        sc = str(r["score"])
        emb = "" if pd.isna(r["embedding_space"]) else str(r["embedding_space"])
        gam = None if pd.isna(r["gamma"]) else float(r["gamma"])
        dep_reg, desc = METHOD_META[m]
        mae_cov = abs_err_mean.get((reg, sc, m, emb, gam), np.nan)

        def get_cmp(baseline: str, metric: str):
            val = p_lookup.get((reg, sc, m, emb, gam, baseline, metric))
            if val is None:
                return np.nan, np.nan
            return float(val[0]), float(val[1])

        dw_std, pw_std = get_cmp("standard_split", "winkler_score")
        dw_mon, pw_mon = get_cmp("tanimoto_mondrian", "winkler_score")
        dgap_mon, pgap_mon = get_cmp("tanimoto_mondrian", "worst_tanimoto_tertile_cov_gap")

        # Attach primary multiplicity info when row matches a primary hypothesis
        p_holm_fam = q_bh_fam = np.nan
        if reg == "temporal" and sc == "pred_std_normalized" and m == "emb_mahalanobis_weighted" and emb.startswith("frozen:"):
            hyp = f"mahalanobis({emb}) vs tanimoto_mondrian on winkler_score"
            if hyp in mult_map:
                p_holm_fam, q_bh_fam = mult_map[hyp][0], mult_map[hyp][1]
        elif reg == "temporal" and sc == "pred_std_normalized" and m in ("online_aci", "online_aci_batched") and gam == 0.05:
            hyp = f"{m} vs standard_split on per-endpoint |cov_e - 0.90|"
            if hyp in mult_map:
                p_holm_fam, q_bh_fam = mult_map[hyp][0], mult_map[hyp][1]

        rows.append({
            "regime": reg,
            "deployment_regime": dep_reg,
            "score": sc,
            "method": m,
            "method_label": desc,
            "embedding_space": emb if emb else "N/A",
            "gamma": "" if gam is None else gam,
            "n_runs": int(r["n_runs"]),
            "n_endpoints": int(r["n_endpoints"]),
            "coverage": float(r["coverage"]),
            "ood_bin_coverage": float(r["ood_bin_coverage"]),
            "mean_abs_endpoint_cov_err": float(mae_cov) if np.isfinite(mae_cov) else np.nan,
            "worst_tanimoto_tertile_cov_gap": float(r["worst_tanimoto_tertile_cov_gap"]),
            "mean_interval_width_normalized": float(r["mean_interval_width_normalized"]),
            "winkler_score": float(r["winkler_score"]),
            "mean_ess": float(r["mean_ess"]) if pd.notna(r["mean_ess"]) else np.nan,
            "weight_clipped_fraction": float(r["weight_clipped_fraction"]) if pd.notna(r["weight_clipped_fraction"]) else np.nan,
            "unbounded_interval_frac": float(r["unbounded_interval_frac"]),
            "delta_winkler_vs_standard": dw_std,
            "p_winkler_vs_standard": pw_std,
            "delta_winkler_vs_mondrian": dw_mon,
            "p_winkler_vs_mondrian": pw_mon,
            "delta_worst_gap_vs_mondrian": dgap_mon,
            "p_worst_gap_vs_mondrian": pgap_mon,
            "primary_p_holm_family": p_holm_fam,
            "primary_q_bh_family": q_bh_fam,
        })

    order_dep = {
        "Inductive (Train+Cal)": 0,
        "Transductive (Unlabeled Target)": 1,
        "Sequential Document-Batched Feedback": 2,
        "Sequential Immediate Feedback (Upper Bound)": 3,
    }
    df = pd.DataFrame(rows)
    df["_ord"] = df["deployment_regime"].map(order_dep)
    df = df.sort_values(["regime", "score", "_ord", "method", "embedding_space", "gamma"]).drop(columns=["_ord"]).reset_index(drop=True)
    return df


def main() -> None:
    manifest = json.loads((DATA_DIR / "splits_manifest.json").read_text(encoding="utf-8"))
    st = json.loads((ANALYSIS_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    lb = pd.read_csv(ANALYSIS_DIR / "leaderboard_summary.csv")
    inv = pd.read_csv(ANALYSIS_DIR / "leaderboard_inversion.csv")
    brit = pd.read_csv(ANALYSIS_DIR / "recipe_brittleness.csv")
    cpr = pd.read_csv(ANALYSIS_DIR / "conformal_results_per_run.csv", low_memory=False)
    csm = pd.read_csv(ANALYSIS_DIR / "conformal_summary_by_method.csv")

    within_family_tau = compute_within_endpoint_family_tau(lb)
    per_ep_r2_oos, table_s3, table_s3b = compute_metrics_and_r2_oos(manifest)
    pos_rho_sens = compute_positive_rho_sensitivity(lb, inv, brit)
    cal_err_tests = compute_per_endpoint_calibration_error(cpr)
    paired_ft_summary = compute_paired_frozen_vs_ft(cpr)
    multiplicity = compute_primary_multiplicity(st, cal_err_tests, paired_ft_summary)

    supplemental = {
        "within_endpoint_family_tau": within_family_tau,
        "per_endpoint_r2_oos_and_rho": per_ep_r2_oos,
        "positive_rho_9endpoint_sensitivity": pos_rho_sens,
        "per_endpoint_calibration_error_tests": cal_err_tests,
        "paired_frozen_vs_ft_summary": paired_ft_summary,
        "primary_hypothesis_multiplicity": multiplicity,
    }
    atomic_write_text(ANALYSIS_DIR / "reviewer2_supplemental_checks.json", json.dumps(supplemental, indent=2, allow_nan=False) + "\n")

    table_s1 = build_table_s1(manifest)
    table_s2 = build_table_s2()
    table_s4 = build_table_s4(csm, cpr, st, cal_err_tests, multiplicity)

    atomic_write_csv(SI_DIR / "table_S1_dataset_provenance.csv", table_s1)
    atomic_write_csv(SI_DIR / "table_S2_model_matrix_and_hparams.csv", table_s2)
    atomic_write_csv(SI_DIR / "table_S3_full_per_endpoint_metrics.csv", table_s3)
    atomic_write_csv(SI_DIR / "table_S3b_temporal_r2_decomposition.csv", table_s3b)
    atomic_write_csv(SI_DIR / "table_S4_conformal_deployment_stratified.csv", table_s4)

    print("Within-endpoint family tau medians:", {k: round(v["median"], 4) for k, v in within_family_tau.items()})
    print("9-ep positive-rho stability (all matched):", {
        k: round(v["kendall_tau"]["mean"], 4) for k, v in pos_rho_sens["leaderboard_stability_all_matched"].items()
    })
    print("Per-endpoint |cov_e - 0.90|:", {k: round(v["mean_abs_err"], 4) for k, v in cal_err_tests.items()})
    print("SI table row counts:", {
        "S1": len(table_s1),
        "S2": len(table_s2),
        "S3": len(table_s3),
        "S3b": len(table_s3b),
        "S4": len(table_s4),
    })


if __name__ == "__main__":
    main()
