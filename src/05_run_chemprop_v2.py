#!/usr/bin/env python3
"""Run Chemprop v2 D-MPNN regression on the curated Project 2 splits."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN
from common import (
    SEEDS,
    list_all_splits,
    make_internal_train_val_mask,
    save_predictions_atomic,
    standardize_features_fit_transform,
)
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

RECIPES = ("dmpnn", "dmpnn_rdkit")


def make_dataset(
    df: pd.DataFrame,
    featurizer: SimpleMoleculeMolGraphFeaturizer,
    descriptors: np.ndarray | None = None,
    targets: np.ndarray | None = None,
) -> MoleculeDataset:
    # from_smi forwards x_d to the MoleculeDatapoint constructor in Chemprop 2.2.4.
    points = [
        MoleculeDatapoint.from_smi(
            smi,
            y=None if targets is None else targets[i],
            x_d=None if descriptors is None else descriptors[i],
        )
        for i, smi in enumerate(df["canonical_smiles"])
    ]
    return MoleculeDataset(points, featurizer)


@torch.inference_mode()
def infer(
    model: MPNN, loader: DataLoader, device: torch.device, with_embeddings: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    preds = []
    embeddings = []
    for bmg, v_d, x_d, *_ in loader:
        bmg.to(device)
        v_d = None if v_d is None else v_d.to(device)
        x_d = None if x_d is None else x_d.to(device)
        fingerprint = model.fingerprint(bmg, v_d, x_d)
        preds.append(model.predictor(fingerprint).flatten().cpu().numpy())
        if with_embeddings:
            # Equivalent to model.encoding(..., i=-1), reusing the graph forward pass.
            hidden = model.predictor.encode(fingerprint, -1)
            embeddings.append(hidden.to(device="cpu", dtype=torch.float16).numpy())
    return np.concatenate(preds), np.concatenate(
        embeddings
    ) if with_embeddings else None


def train_seed(
    fit_ds: MoleculeDataset,
    val_loader: DataLoader,
    eval_loader: DataLoader,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    pl.seed_everything(seed, workers=True)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "drop_last": False,
    }
    fit_loader = build_dataloader(
        fit_ds,
        shuffle=True,
        seed=seed,
        persistent_workers=args.num_workers > 0,
        **loader_kwargs,
    )
    atom_dim, bond_dim = fit_ds.featurizer.shape
    mp = BondMessagePassing(d_v=atom_dim, d_e=bond_dim)
    predictor = RegressionFFN(input_dim=mp.output_dim + fit_ds.d_xd, n_layers=1)
    model = MPNN(
        mp,
        MeanAggregation(),
        predictor,
        warmup_epochs=min(2, args.max_epochs - 1),
    )

    with TemporaryDirectory(prefix="chemprop-v2-") as checkpoint_dir:
        checkpoint = ModelCheckpoint(
            dirpath=checkpoint_dir,
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_weights_only=True,
        )
        trainer = pl.Trainer(
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            max_epochs=args.max_epochs,
            callbacks=[
                EarlyStopping(monitor="val_loss", mode="min", patience=10),
                checkpoint,
            ],
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, train_dataloaders=fit_loader, val_dataloaders=val_loader)
        if not checkpoint.best_model_path or not torch.isfinite(
            checkpoint.best_model_score
        ):
            raise RuntimeError(
                f"Chemprop seed {seed} produced no finite validation checkpoint"
            )
        # The checkpoint was written by this trainer and includes Chemprop hyperparameters.
        state = torch.load(
            checkpoint.best_model_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(state["state_dict"])

    model.to(device).eval()
    preds, eval_embeddings = infer(
        model, eval_loader, device, with_embeddings=seed == 0
    )
    embeddings = None
    if seed == 0:
        fit_inference_loader = build_dataloader(fit_ds, shuffle=False, **loader_kwargs)
        _, fit_embeddings = infer(
            model, fit_inference_loader, device, with_embeddings=True
        )
        embeddings = np.concatenate([fit_embeddings, eval_embeddings])
    model.cpu()
    return preds, embeddings


def save_embeddings_atomic(
    path: Path, fit_df: pd.DataFrame, eval_df: pd.DataFrame, X: np.ndarray
):
    rows = pd.concat([fit_df, eval_df], ignore_index=True)
    split = rows["split"].replace({"train_val": "train"}).to_numpy(dtype=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        np.savez_compressed(staged, mol_id=rows["mol_id"].to_numpy(), split=split, X=X)
        staged.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ft-emb-dir", type=Path, required=True)
    ap.add_argument("--recipes", default="dmpnn,dmpnn_rdkit")
    ap.add_argument(
        "--tasks", default="", help="Comma-separated task IDs (default: all)"
    )
    ap.add_argument(
        "--regimes", default="", help="Comma-separated regimes (default: all)"
    )
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    recipes = tuple(dict.fromkeys(recipe.strip() for recipe in args.recipes.split(",")))
    if set(recipes) - set(RECIPES):
        ap.error("--recipes must be a comma-separated selection of dmpnn,dmpnn_rdkit")
    if args.max_epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        ap.error(
            "--max-epochs and --batch-size must be positive and --num-workers nonnegative"
        )
    tasks = {task.strip() for task in args.tasks.split(",") if task.strip()}
    regimes = {regime.strip() for regime in args.regimes.split(",") if regime.strip()}

    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    rdkit_all = None
    for task_id, regime, split_path in list_all_splits(args.data_dir):
        if (tasks and task_id not in tasks) or (regimes and regime not in regimes):
            continue
        outputs = {
            recipe: args.out_dir / f"chemprop_v2__{recipe}__{task_id}__{regime}.parquet"
            for recipe in recipes
        }
        pending = {
            recipe: path for recipe, path in outputs.items() if not path.exists()
        }
        if not pending:
            continue

        sdf = pd.read_parquet(split_path)
        tr_df = sdf.loc[sdf["split"] == "train"].reset_index(drop=True)
        if len(tr_df) <= 30:
            raise ValueError(
                f"{split_path.name} needs more than 30 train rows for the internal split"
            )
        val_mask = make_internal_train_val_mask(tr_df, regime)
        fit_df = tr_df.loc[~val_mask].reset_index(drop=True)
        val_df = tr_df.loc[val_mask].copy()
        if fit_df.empty or val_df.empty:
            raise ValueError(
                f"{split_path.name} produced an empty internal fit or validation split"
            )
        val_df["split"] = "train_val"
        eval_df = pd.concat(
            [val_df, sdf.loc[sdf["split"].isin(["cal", "test"])]], ignore_index=True
        )

        y_fit = fit_df["y"].to_numpy(dtype=np.float64)
        y_mu, y_sd = float(y_fit.mean()), float(y_fit.std())
        if y_sd <= 1e-6:
            y_sd = 1.0
        fit_y = ((y_fit - y_mu) / y_sd).astype(np.float32).reshape(-1, 1)
        val_y = (
            ((val_df["y"].to_numpy(dtype=np.float64) - y_mu) / y_sd)
            .astype(np.float32)
            .reshape(-1, 1)
        )

        loader_kwargs = {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "drop_last": False,
        }
        for recipe, out_path in pending.items():
            start = time.monotonic()
            rd_fit = rd_val = rd_eval = None
            if recipe == "dmpnn_rdkit":
                if rdkit_all is None:
                    with np.load(args.data_dir / "rdkit2d.npz") as pack:
                        rdkit_all = pack["X"].astype(np.float32)
                rd_fit, rd_eval = standardize_features_fit_transform(
                    rdkit_all[fit_df["mol_id"].to_numpy()],
                    rdkit_all[eval_df["mol_id"].to_numpy()],
                )
                rd_val = rd_eval[: len(val_df)]

            fit_ds = make_dataset(fit_df, featurizer, rd_fit, fit_y)
            val_ds = make_dataset(val_df, featurizer, rd_val, val_y)
            eval_ds = make_dataset(eval_df, featurizer, rd_eval)
            val_loader = build_dataloader(
                val_ds,
                shuffle=False,
                persistent_workers=args.num_workers > 0,
                **loader_kwargs,
            )
            eval_loader = build_dataloader(eval_ds, shuffle=False, **loader_kwargs)
            preds = {}
            embeddings = None
            for seed in SEEDS:
                print(
                    f"[chemprop_v2|{recipe}] {task_id} {regime} seed={seed}", flush=True
                )
                pred_z, seed_embeddings = train_seed(
                    fit_ds, val_loader, eval_loader, seed, args, device
                )
                preds[seed] = (pred_z * y_sd + y_mu).astype(np.float32)
                if not np.isfinite(preds[seed]).all():
                    raise RuntimeError(
                        f"{out_path.stem} seed {seed} produced nonfinite predictions"
                    )
                if seed == 0:
                    embeddings = seed_embeddings

            emb_path = args.ft_emb_dir / f"{out_path.stem}.npz"
            save_embeddings_atomic(emb_path, fit_df, eval_df, embeddings)
            meta = {
                "model_family": "chemprop_v2",
                "recipe": recipe,
                "task_id": task_id,
                "regime": regime,
                "sec": round(time.monotonic() - start, 1),
            }
            # Publish the parquet last so it marks completion for all three files.
            args.out_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.out_dir) as staging_dir:
                staged = Path(staging_dir) / out_path.name
                summary = save_predictions_atomic(staged, eval_df, preds, meta)
                staged.with_suffix(".json").replace(out_path.with_suffix(".json"))
                staged.replace(out_path)
            if "test_rmse_mean" in summary:
                print(
                    f"[chemprop_v2|{recipe}] {task_id} {regime} | "
                    f"test RMSE={summary['test_rmse_mean']:.4f} "
                    f"R2={summary['test_r2_mean']:.3f} ({summary['sec']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
