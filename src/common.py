#!/usr/bin/env python3
"""
Shared utilities for Project 2 (Temporal Leaderboard Stability & Shift-Aware Conformal ADMET).
Guarantees identical internal train_fit/train_val splits (strictly inside `train`),
zero leakage from `cal`/`test`, unified metrics, and atomic resume-safe output writing.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SEEDS = [0, 1, 2, 3, 4]


def make_internal_train_val_mask(train_df: pd.DataFrame, regime: str, val_frac: float = 0.15, seed: int = 12345) -> np.ndarray:
    """
    Returns boolean mask of length len(train_df) where True = internal validation (`train_val`)
    and False = model fitting (`train_fit`). Strictly carved inside `train` so `cal` and `test`
    are NEVER touched during training, hyperparameter selection, or early stopping.
    """
    n = len(train_df)
    n_val = max(30, int(round(n * val_frac)))
    val_mask = np.zeros(n, dtype=bool)

    if regime == "temporal" and train_df["year"].notna().all():
        # Latest chronological rows strictly inside train
        order = np.argsort(train_df["year"].values, kind="mergesort")
        val_mask[order[-n_val:]] = True
        return val_mask

    if regime == "scaffold":
        groups = defaultdict(list)
        for i, scaf in enumerate(train_df["murcko_scaffold"].values):
            groups[scaf].append(i)
        # Smallest scaffolds go to internal val (mirrors train -> scaffold shift)
        ordered = sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
        c = 0
        for _, idxs in ordered:
            if c >= n_val:
                break
            val_mask[idxs] = True
            c += len(idxs)
        return val_mask

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=n_val, replace=False)
    val_mask[idx] = True
    return val_mask


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    sp = float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 2 and np.std(y_pred) > 1e-12 else float("nan")
    pe = float(pearsonr(y_true, y_pred).statistic) if len(y_true) > 2 and np.std(y_pred) > 1e-12 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": sp, "pearson": pe}


def standardize_features_fit_transform(X_fit: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Median-impute NaNs and z-score standardize strictly using X_fit statistics."""
    X_fit = np.asarray(X_fit, dtype=np.float32)
    med = np.nanmedian(X_fit, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    def _clean(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32).copy()
        bad = ~np.isfinite(a)
        if bad.any():
            a[bad] = np.take(med, np.where(bad)[1])
        return a

    c_fit = _clean(X_fit)
    mu = c_fit.mean(axis=0)
    sd = c_fit.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)

    out = [np.clip((c_fit - mu) / sd, -10.0, 10.0)]
    for arr in others:
        c = _clean(arr)
        out.append(np.clip((c - mu) / sd, -10.0, 10.0))
    return tuple(out)


def save_predictions_atomic(
    out_path: Path,
    df_eval: pd.DataFrame,
    preds_by_seed: dict[int, np.ndarray],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Save per-molecule predictions for (train_val, cal, test) atomically and return
    full per-seed & ensemble metrics summary.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = df_eval[["mol_id", "inchikey14", "split", "year", "y", "max_tanimoto_train", "top5_tanimoto_train"]].copy()
    out = out.rename(columns={"y": "y_true"})
    mat = []
    for s in sorted(preds_by_seed.keys()):
        col = f"pred_seed{s}"
        arr = np.asarray(preds_by_seed[s], dtype=np.float32)
        out[col] = arr
        mat.append(arr)
    mat_arr = np.vstack(mat)  # (S, N)
    out["pred_mean"] = mat_arr.mean(axis=0).astype(np.float32)
    out["pred_std"] = mat_arr.std(axis=0, ddof=1).astype(np.float32) if mat_arr.shape[0] > 1 else np.zeros(mat_arr.shape[1], dtype=np.float32)

    # Compute metrics summary per split
    summary = dict(meta)
    summary["n_seeds"] = len(preds_by_seed)
    for sp in ["train_val", "cal", "test"]:
        sub = out[out["split"] == sp]
        if len(sub) == 0:
            continue
        seed_metrics = [compute_metrics(sub["y_true"].values, sub[f"pred_seed{s}"].values) for s in sorted(preds_by_seed.keys())]
        ens_metrics = compute_metrics(sub["y_true"].values, sub["pred_mean"].values)
        summary[f"{sp}_rmse_mean"] = float(np.mean([m["rmse"] for m in seed_metrics]))
        summary[f"{sp}_rmse_std"] = float(np.std([m["rmse"] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else 0.0
        summary[f"{sp}_mae_mean"] = float(np.mean([m["mae"] for m in seed_metrics]))
        summary[f"{sp}_r2_mean"] = float(np.mean([m["r2"] for m in seed_metrics]))
        summary[f"{sp}_spearman_mean"] = float(np.mean([m["spearman"] for m in seed_metrics]))
        summary[f"{sp}_ens_rmse"] = ens_metrics["rmse"]
        summary[f"{sp}_ens_r2"] = ens_metrics["r2"]
        summary[f"{sp}_ens_spearman"] = ens_metrics["spearman"]

    # Write JSON atomically BEFORE publishing Parquet (the resume marker)
    import tempfile
    meta_path = out_path.with_suffix(".json")
    with tempfile.NamedTemporaryFile("w", dir=out_path.parent, suffix=".json.tmp", delete=False) as jf:
        jf.write(json.dumps(summary, indent=2))
        tmp_json = Path(jf.name)
    tmp_json.replace(meta_path)

    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".parquet.tmp", delete=False) as pf:
        tmp_pq = Path(pf.name)
    try:
        out.to_parquet(tmp_pq, index=False)
        tmp_pq.replace(out_path)
    finally:
        tmp_pq.unlink(missing_ok=True)
    return summary


def list_all_splits(data_dir: Path) -> list[tuple[str, str, Path]]:
    splits = []
    for p in sorted((data_dir / "splits").glob("*.parquet")):
        stem = p.stem
        task_id, regime = stem.rsplit("__", 1)
        splits.append((task_id, regime, p))
    return splits
