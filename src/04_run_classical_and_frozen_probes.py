#!/usr/bin/env python3
"""
Run:
  1. Classical baselines: LightGBM & CatBoost on ECFP4 + RDKit 2D descriptors (5 seeds)
  2. Foundation-model Frozen MLP probes (GPU) on each available embedding file (5 seeds)
  3. Foundation-model Frozen + RDKit 2D Descriptor Fusion (LightGBM, 5 seeds)

All early stopping uses strictly internal train_val carved from `train`. `cal` and `test`
are never touched during training or selection.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None
from torch.utils.data import DataLoader, TensorDataset

from common import (
    SEEDS,
    list_all_splits,
    make_internal_train_val_mask,
    save_predictions_atomic,
    standardize_features_fit_transform,
)


class FrozenMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_mlp_seed(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_eval: np.ndarray,
    seed: int,
    device: str = "cuda",
    max_epochs: int = 80,
    patience: int = 12,
    lr: float = 1e-3,
    batch_size: int = 512,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    y_mu = float(np.mean(y_tr))
    y_sd = float(np.std(y_tr)) if np.std(y_tr) > 1e-6 else 1.0
    y_tr_z = ((y_tr - y_mu) / y_sd).astype(np.float32)
    y_va_z = ((y_va - y_mu) / y_sd).astype(np.float32)

    t_tr_x = torch.from_numpy(X_tr).to(device)
    t_tr_y = torch.from_numpy(y_tr_z).to(device)
    t_va_x = torch.from_numpy(X_va).to(device)
    t_va_y = torch.from_numpy(y_va_z).to(device)
    t_ev_x = torch.from_numpy(X_eval).to(device)
    n_tr = t_tr_x.shape[0]
    bs = min(batch_size, max(64, n_tr // 8))

    model = FrozenMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    bad = 0

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(t_tr_x[idx]), t_tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(t_va_x), t_va_y).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, len(X_eval), 4096):
            preds.append(model(t_ev_x[s : s + 4096]).cpu().numpy())
    pred_z = np.concatenate(preds)
    return (pred_z * y_sd + y_mu).astype(np.float32)


def run_lgbm_seed(X_tr, y_tr, X_va, y_va, X_eval, seed: int, n_jobs: int = 1) -> np.ndarray:
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.4,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        max_bin=63,
        force_col_wise=True,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    return model.predict(X_eval).astype(np.float32)


def run_catboost_seed(X_tr, y_tr, X_va, y_va, X_eval, seed: int, threads: int = 12) -> np.ndarray:
    use_gpu = torch.cuda.is_available()
    kwargs = dict(
        iterations=2000,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=3.0,
        border_count=128,
        random_seed=seed,
        verbose=0,
    )
    if use_gpu:
        kwargs["task_type"] = "GPU"
        kwargs["gpu_ram_part"] = 0.15
    else:
        kwargs["thread_count"] = threads
    model = CatBoostRegressor(**kwargs)
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
    return model.predict(X_eval).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["all", "classical", "catboost_gpu", "lgbm", "frozen", "frozen_mlp", "frozen_fusion"], default="all")
    ap.add_argument("--fms", default="", help="Comma-separated FM embedding stems (default: all found)")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load global features once
    ecfp_pack = np.load(data_dir / "ecfp4_2048.npz")["X"]
    ecfp_all = np.unpackbits(ecfp_pack, axis=1).astype(np.float32)
    rd2d_all = np.load(data_dir / "rdkit2d.npz")["X"].astype(np.float32)
    splits = list_all_splits(data_dir)

    # 1. Classical GBDTs
    if args.mode in ("all", "classical", "catboost_gpu", "lgbm"):
        for task_id, regime, sp_path in splits:
            sdf = pd.read_parquet(sp_path)
            tr_df = sdf[sdf["split"] == "train"].reset_index(drop=True)
            val_mask = make_internal_train_val_mask(tr_df, regime)
            fit_df = tr_df[~val_mask].reset_index(drop=True)
            va_df = tr_df[val_mask].copy()
            va_df["split"] = "train_val"
            cal_te_df = sdf[sdf["split"].isin(["cal", "test"])].copy()
            eval_df = pd.concat([va_df, cal_te_df], ignore_index=True)

            rd_fit, rd_va, rd_ev = standardize_features_fit_transform(
                rd2d_all[fit_df["mol_id"].values],
                rd2d_all[va_df["mol_id"].values],
                rd2d_all[eval_df["mol_id"].values],
            )
            X_fit = np.hstack([ecfp_all[fit_df["mol_id"].values], rd_fit])
            X_va = np.hstack([ecfp_all[va_df["mol_id"].values], rd_va])
            X_ev = np.hstack([ecfp_all[eval_df["mol_id"].values], rd_ev])
            y_fit = fit_df["y"].values
            y_va = va_df["y"].values

            models_to_run = []
            if args.mode in ("all", "classical", "catboost_gpu"):
                models_to_run.append(("catboost", lambda s: run_catboost_seed(X_fit, y_fit, X_va, y_va, X_ev, s, args.threads)))
            if args.mode in ("all", "classical", "lgbm"):
                models_to_run.append(("lgbm", lambda s: run_lgbm_seed(X_fit, y_fit, X_va, y_va, X_ev, s, args.threads)))

            for model_name, fn in models_to_run:
                out_p = out_dir / f"{model_name}__ecfp_rdkit__{task_id}__{regime}.parquet"
                if out_p.exists():
                    continue
                t0 = time.time()
                preds = {s: fn(s) for s in SEEDS}
                summary = save_predictions_atomic(
                    out_p,
                    eval_df,
                    preds,
                    {"model_family": model_name, "recipe": "ecfp_rdkit", "task_id": task_id, "regime": regime, "sec": round(time.time() - t0, 1)},
                )
                print(
                    f"[{model_name:8s}|ecfp_rdkit] {task_id:22s} {regime:8s} | "
                    f"test RMSE={summary['test_rmse_mean']:.4f} R2={summary['test_r2_mean']:.3f} ({summary['sec']}s)",
                    flush=True,
                )

    # 2. Frozen FM probes + RDKit descriptor fusion
    if args.mode in ("all", "frozen", "frozen_mlp", "frozen_fusion"):
        emb_files = sorted(emb_dir.glob("*.npz"))
        if args.fms:
            allow = set(args.fms.split(","))
            emb_files = [p for p in emb_files if p.stem in allow]

        for emb_path in emb_files:
            fm_name = emb_path.stem
            E_all = np.load(emb_path)["X"].astype(np.float32)
            print(f"=== Running Frozen Probes ({args.mode}) for {fm_name} {E_all.shape} ===", flush=True)

            for task_id, regime, sp_path in splits:
                sdf = pd.read_parquet(sp_path)
                tr_df = sdf[sdf["split"] == "train"].reset_index(drop=True)
                val_mask = make_internal_train_val_mask(tr_df, regime)
                fit_df = tr_df[~val_mask].reset_index(drop=True)
                va_df = tr_df[val_mask].copy()
                va_df["split"] = "train_val"
                cal_te_df = sdf[sdf["split"].isin(["cal", "test"])].copy()
                eval_df = pd.concat([va_df, cal_te_df], ignore_index=True)

                e_fit, e_va, e_ev = standardize_features_fit_transform(
                    E_all[fit_df["mol_id"].values],
                    E_all[va_df["mol_id"].values],
                    E_all[eval_df["mol_id"].values],
                )
                y_fit = fit_df["y"].values
                y_va = va_df["y"].values

                # Recipe A: Frozen MLP probe
                out_mlp = out_dir / f"{fm_name}__frozen_mlp__{task_id}__{regime}.parquet"
                if args.mode in ("all", "frozen", "frozen_mlp") and not out_mlp.exists():
                    t0 = time.time()
                    preds = {s: train_mlp_seed(e_fit, y_fit, e_va, y_va, e_ev, s, device=device) for s in SEEDS}
                    summary = save_predictions_atomic(
                        out_mlp,
                        eval_df,
                        preds,
                        {"model_family": fm_name, "recipe": "frozen_mlp", "task_id": task_id, "regime": regime, "sec": round(time.time() - t0, 1)},
                    )
                    print(
                        f"[{fm_name:12s}|frozen_mlp  ] {task_id:22s} {regime:8s} | "
                        f"test RMSE={summary['test_rmse_mean']:.4f} R2={summary['test_r2_mean']:.3f} ({summary['sec']}s)",
                        flush=True,
                    )

                # Recipe B: Frozen FM + RDKit 2D Descriptor Fusion (LightGBM)
                out_fus = out_dir / f"{fm_name}__frozen_fusion_lgbm__{task_id}__{regime}.parquet"
                if args.mode in ("all", "frozen", "frozen_fusion") and not out_fus.exists():
                    t0 = time.time()
                    rd_fit, rd_va, rd_ev = standardize_features_fit_transform(
                        rd2d_all[fit_df["mol_id"].values],
                        rd2d_all[va_df["mol_id"].values],
                        rd2d_all[eval_df["mol_id"].values],
                    )
                    Xf_fit = np.hstack([e_fit, rd_fit])
                    Xf_va = np.hstack([e_va, rd_va])
                    Xf_ev = np.hstack([e_ev, rd_ev])
                    preds = {s: run_lgbm_seed(Xf_fit, y_fit, Xf_va, y_va, Xf_ev, s, args.threads) for s in SEEDS}
                    summary = save_predictions_atomic(
                        out_fus,
                        eval_df,
                        preds,
                        {"model_family": fm_name, "recipe": "frozen_fusion_lgbm", "task_id": task_id, "regime": regime, "sec": round(time.time() - t0, 1)},
                    )
                    print(
                        f"[{fm_name:12s}|frozen_fus  ] {task_id:22s} {regime:8s} | "
                        f"test RMSE={summary['test_rmse_mean']:.4f} R2={summary['test_r2_mean']:.3f} ({summary['sec']}s)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
