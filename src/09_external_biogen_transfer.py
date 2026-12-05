#!/usr/bin/env python3
"""Evaluate zero-overlap ChEMBL 37 to Biogen transfer.

Use the shared prediction and curated data directories for both steps:

  python src/09_external_biogen_transfer.py --data-dir outputs/data --emb-dir outputs/embeddings --out-dir outputs/predictions
  python src/08_conformal_and_analysis.py --data-dir outputs/data --emb-dir outputs/embeddings --pred-dir outputs/predictions --out-dir outputs/analysis

External splits are published under DATA_DIR/splits. To keep them elsewhere,
use --split-out-dir outputs/transfer_data/splits in Step 09 and add
--transfer-data-dir outputs/transfer_data in Step 08.
With --include-ft, Step 09 writes embeddings to the sibling ft_embeddings/
directory by default. Pass the same --ft-emb-dir to both steps to override it.
"""

import argparse
import importlib
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import (
    SEEDS,
    make_internal_train_val_mask,
    save_predictions_atomic,
    standardize_features_fit_transform,
)

PAIRS = (
    ("chembl_Solubility", "biogen_Solubility"),
    ("chembl_PPB_Fu", "biogen_PPB_Human"),
)
FROZEN_MODELS = ("chemberta2", "molformer_xl", "minimol", "unimol2")
FT_MODELS = ("chemberta2", "molformer_xl")
REGIME = "external"


def prepare_transfer(data_dir, source, target, packed_ecfp, select_features):
    splits = data_dir / "splits"
    source_frame = pd.read_parquet(splits / f"{source}__temporal.parquet")
    source_frame = source_frame[source_frame["split"].isin(["train", "cal"])]
    incoming = pd.read_parquet(splits / f"{target}__random.parquet")
    for name, frame in ((source, source_frame), (target, incoming)):
        keys = frame["inchikey14"]
        if keys.isna().any() or keys.duplicated().any():
            raise ValueError(f"{name} must have unique, nonmissing InChIKey-14 values")
        if not np.isfinite(frame["y"].to_numpy(dtype=float)).all():
            raise ValueError(f"{name} contains missing or nonfinite labels")

    train = source_frame[source_frame["split"] == "train"]
    cal = source_frame[source_frame["split"] == "cal"]
    if len(train) <= 30 or cal.empty:
        raise ValueError(
            f"{source} needs more than 30 training rows and a calibration cohort"
        )
    if (
        train["year"].isna().any()
        or not train["year"].le(2021).all()
        or not cal["year"].isin([2022, 2023]).all()
    ):
        raise ValueError(
            f"{source} needs the canonical temporal split (train through 2021, cal in 2022–2023)"
        )

    source_keys = set(source_frame["inchikey14"])
    test = incoming.loc[~incoming["inchikey14"].isin(source_keys)].copy()
    assert source_keys.isdisjoint(test["inchikey14"])
    if test.empty:
        raise ValueError(f"{target} has no Biogen rows after overlap filtering")
    test["split"] = "test"

    if source == "chembl_Solubility":
        molecules = pd.read_parquet(
            data_dir / "molecules.parquet", columns=["mol_id", "mw"]
        )
        mw = molecules.set_index("mol_id", verify_integrity=True)["mw"].reindex(
            test["mol_id"]
        )
        mw = mw.to_numpy(dtype=np.float64)
        if not np.isfinite(mw).all() or (mw <= 0).any():
            raise ValueError(
                f"{target} requires finite positive molecular weights for all transfer rows"
            )
        test["y"] = test["y"].to_numpy(dtype=np.float64) + 3.0 - np.log10(mw)
        units = "log10(uM)"
    else:
        units = "log10(% unbound)"
        for name, frame in ((source, source_frame), (target, incoming)):
            lo, hi = frame["y"].min(), frame["y"].max()
            # Positive unbound percentages are at most 100; Biogen has no curation floor.
            if hi > 2.0 + 1e-6 or (name == source and lo < np.log10(0.05) - 1e-6):
                raise ValueError(
                    f"{name} has an invalid {units} range [{lo:.6g}, {hi:.6g}]"
                )
            print(f"[{name}] {units} range [{lo:.6g}, {hi:.6g}]", flush=True)

    ids = pd.concat([train["mol_id"], test["mol_id"]], ignore_index=True)
    ecfp = np.unpackbits(
        select_features(packed_ecfp, ids, data_dir / "ecfp4_2048.npz"), axis=1
    )
    curation = importlib.import_module("02_curate_and_split")
    test["max_tanimoto_train"], test["top5_tanimoto_train"] = (
        curation.compute_tanimoto_to_train(
            ecfp, np.arange(len(train)), np.arange(len(train), len(ids))
        )
    )
    # Carry v2 stereo-stripped SMILES and document/assay provenance through unchanged.
    transfer = pd.concat([train, cal, test], ignore_index=True)
    if transfer["mol_id"].isna().any() or transfer["mol_id"].duplicated().any():
        raise ValueError(
            "External split must have unique, nonmissing global molecule IDs"
        )
    metadata = {
        "source_task": source,
        "target_task": target,
        "target_units": units,
        "n_overlap_dropped": len(incoming) - len(test),
        "n_train": len(train),
        "n_cal": len(cal),
        "n_test": len(test),
    }
    return transfer, metadata


def publish_split(transfer, split_path):
    split_path.parent.mkdir(parents=True, exist_ok=True)
    if split_path.exists():
        if not pd.read_parquet(split_path).equals(transfer):
            raise ValueError(
                f"Existing transfer split differs from the input data: {split_path}"
            )
        return
    with TemporaryDirectory(dir=split_path.parent) as staging:
        staged_split = Path(staging) / split_path.name
        transfer.to_parquet(staged_split, index=False)
        staged_split.replace(split_path)


def save_ensemble(path, eval_frame, train_seed, metadata):
    started = time.perf_counter()
    predictions = {seed: train_seed(seed) for seed in SEEDS}
    for seed, values in predictions.items():
        if values.shape != (len(eval_frame),) or not np.isfinite(values).all():
            raise ValueError(
                f"{path.stem} seed {seed} has invalid evaluation predictions"
            )
    family, recipe, task, regime = path.stem.split("__")
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        summary = save_predictions_atomic(
            staged,
            eval_frame,
            predictions,
            dict(
                metadata,
                model_family=family,
                recipe=recipe,
                task_id=task,
                regime=regime,
                sec=round(time.perf_counter() - started, 1),
            ),
        )
        # The parquet is the completion marker, so publish the JSON first.
        staged.with_suffix(".json").replace(path.with_suffix(".json"))
        staged.replace(path)
    print(
        f"[{path.stem}] test RMSE={summary['test_ens_rmse']:.4f} ({summary['sec']}s)",
        flush=True,
    )


def lightgbm_device(threads):
    import lightgbm as lgb
    import torch

    devices = ("cuda", "gpu") if torch.cuda.is_available() else ("gpu",)
    # GPU support depends on the installed LightGBM build as well as the hardware.
    rng = np.random.default_rng(0)
    probe = rng.random((64, 8))
    for device in devices:
        try:
            lgb.LGBMRegressor(
                device_type=device,
                n_estimators=1,
                n_jobs=threads,
                min_child_samples=2,
                verbose=-1,
            ).fit(probe, probe[:, 0])
        except lgb.basic.LightGBMError:
            continue
        return device
    return "cpu"


def train_lgbm_seed(X_fit, y_fit, X_val, y_val, X_eval, seed, threads, device):
    import lightgbm as lgb

    if device == "cpu":
        probes = importlib.import_module("04_run_classical_and_frozen_probes")
        return probes.run_lgbm_seed(X_fit, y_fit, X_val, y_val, X_eval, seed, n_jobs=threads)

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
        n_jobs=threads,
        device_type=device,
        verbose=-1,
    )
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    return model.predict(X_eval).astype(np.float32)


def train_catboost_seed(X_fit, y_fit, X_val, y_val, X_eval, seed, threads):
    import torch
    from catboost import CatBoostRegressor

    device = (
        {"task_type": "GPU", "gpu_ram_part": 0.15}
        if torch.cuda.is_available()
        else {"thread_count": threads}
    )
    model = CatBoostRegressor(
        iterations=2000,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=seed,
        border_count=128,
        verbose=0,
        **device,
    )
    model.fit(X_fit, y_fit, eval_set=(X_val, y_val), early_stopping_rounds=80, verbose=False)
    return model.predict(X_eval).astype(np.float32)


def run_probes(args, transfer, metadata, pending, packed_ecfp, analysis, lgbm_backend):
    import torch

    torch.set_num_threads(args.threads)
    probes = importlib.import_module("04_run_classical_and_frozen_probes")
    train = transfer[transfer["split"] == "train"]
    val_mask = make_internal_train_val_mask(train, REGIME)
    fit = train[~val_mask]
    val = train[val_mask].assign(split="train_val")
    eval_frame = pd.concat(
        [val, transfer[transfer["split"].isin(["cal", "test"])]], ignore_index=True
    )
    y_fit, y_val = fit["y"].to_numpy(), val["y"].to_numpy()
    frames = (fit, val, eval_frame)

    def features(artifact, path):
        return tuple(
            analysis.select_features(artifact, frame["mol_id"], path)
            for frame in frames
        )

    def run(path, trainer, matrices):
        X_fit, X_val, X_eval = matrices
        save_ensemble(
            path,
            eval_frame,
            partial(trainer, X_fit, y_fit, X_val, y_val, X_eval),
            metadata,
        )

    descriptor_path = args.data_dir / "rdkit2d.npz"
    descriptors = standardize_features_fit_transform(
        *features(analysis.read_features(descriptor_path), descriptor_path)
    )
    classical = [
        (family, path)
        for (family, recipe), path in pending.items()
        if recipe == "ecfp_rdkit"
    ]
    if classical:
        ecfp_parts = features(packed_ecfp, args.data_dir / "ecfp4_2048.npz")
        matrices = tuple(
            np.column_stack([np.unpackbits(x, axis=1), rd])
            for x, rd in zip(ecfp_parts, descriptors)
        )
        trainers = {
            "lgbm": partial(train_lgbm_seed, threads=args.threads, device=lgbm_backend),
            "catboost": partial(train_catboost_seed, threads=args.threads),
        }
        for family, path in classical:
            run(path, trainers[family], matrices)
        del matrices

    for fm in FROZEN_MODELS:
        mlp = pending.get((fm, "frozen_mlp"))
        fusion = pending.get((fm, "frozen_fusion_lgbm"))
        if mlp is None and fusion is None:
            continue
        path = args.emb_dir / f"{fm}.npz"
        embeddings = standardize_features_fit_transform(
            *features(analysis.read_features(path), path)
        )
        if mlp is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            run(mlp, partial(probes.train_mlp_seed, device=device), embeddings)
        if fusion is not None:
            matrices = tuple(
                np.column_stack([e, rd]) for e, rd in zip(embeddings, descriptors)
            )
            run(fusion, partial(probes.run_lgbm_seed, n_jobs=args.threads), matrices)
            del matrices


def run_finetuning(args, task, split_path, pending):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Fine-tuning requires a CUDA device with bfloat16 support")
    finetune = importlib.import_module("06_run_fm_finetune")
    defaults = SimpleNamespace(
        ft_emb_dir=args.ft_emb_dir,
        batch_size=64,
        max_epochs_lora=30,
        max_epochs_ft=20,
        patience=5,
    )
    for fm in FT_MODELS:
        jobs = [
            (recipe, path) for (family, recipe), path in pending.items() if family == fm
        ]
        if jobs:
            checkpoint, kwargs, _ = finetune.MODELS[fm]
            tokenizer = finetune.AutoTokenizer.from_pretrained(
                checkpoint, trust_remote_code=kwargs.get("trust_remote_code", False)
            )
            finetune.run_split(
                defaults, tokenizer, fm, task, REGIME, split_path, jobs, SEEDS
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Prediction parquet directory")
    parser.add_argument("--split-out-dir", type=Path, help="External split directory (default: DATA_DIR/splits)")
    parser.add_argument("--include-ft", action="store_true")
    parser.add_argument("--gpu-only", action="store_true", help="Run only GPU frozen_mlp and FT recipes (skip CPU trees)")
    parser.add_argument("--ft-emb-dir", type=Path, help="Fine-tuned embeddings (default: sibling of OUT_DIR)")
    parser.add_argument("--allow-missing-embs", action="store_true", help="Skip missing FM embedding files instead of failing fast")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.split_out_dir = args.split_out_dir or args.data_dir / "splits"
    args.ft_emb_dir = args.ft_emb_dir or args.out_dir.parent / "ft_embeddings"
    if args.out_dir.resolve() in (args.data_dir.resolve(), args.split_out_dir.resolve()):
        parser.error("--out-dir must be separate from the curated data and split directories")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    probe_recipes = [] if args.gpu_only else [(family, "ecfp_rdkit") for family in ("lgbm", "catboost")]
    missing_embs = [fm for fm in FROZEN_MODELS if not (args.emb_dir / f"{fm}.npz").is_file()]
    if missing_embs and not args.allow_missing_embs:
        raise FileNotFoundError(
            f"Missing required FM embeddings in {args.emb_dir}: {', '.join(missing_embs)} "
            "(pass --allow-missing-embs to override)"
        )
    for fm in FROZEN_MODELS:
        if (args.emb_dir / f"{fm}.npz").is_file():
            fm_recs = ("frozen_mlp",) if args.gpu_only else ("frozen_mlp", "frozen_fusion_lgbm")
            probe_recipes.extend((fm, recipe) for recipe in fm_recs)
    ft_recipes = (
        [(fm, recipe) for fm in FT_MODELS for recipe in ("lora", "full_ft")]
        if args.include_ft
        else []
    )

    def pending_outputs(recipes, task):
        outputs = {
            (fm, recipe): args.out_dir / f"{fm}__{recipe}__{task}__{REGIME}.parquet"
            for fm, recipe in recipes
        }
        return {key: path for key, path in outputs.items() if not path.exists()}

    analysis = packed_ecfp = lgbm_backend = None
    with threadpool_limits(limits=args.threads):
        for source, target in PAIRS:
            task = f"transfer_{source}_to_{target}"
            probes = pending_outputs(probe_recipes, task)
            ft = pending_outputs(ft_recipes, task)
            split_path = args.split_out_dir / f"{task}__{REGIME}.parquet"
            if not probes and not ft and split_path.is_file():
                continue
            if analysis is None:
                analysis = importlib.import_module("08_conformal_and_analysis")
                packed_ecfp = analysis.read_features(args.data_dir / "ecfp4_2048.npz")
                if packed_ecfp[0].shape[1] != 256 or packed_ecfp[0].dtype != np.uint8:
                    raise ValueError(
                        "ecfp4_2048.npz must contain packed 2048-bit fingerprints"
                    )
            transfer, metadata = prepare_transfer(
                args.data_dir, source, target, packed_ecfp, analysis.select_features
            )
            publish_split(transfer, split_path)
            print(
                f"[{task}] {metadata['n_test']} external rows, {metadata['n_overlap_dropped']} removed for overlap",
                flush=True,
            )
            if probes:
                if ("lgbm", "ecfp_rdkit") in probes and lgbm_backend is None:
                    lgbm_backend = lightgbm_device(args.threads)
                run_probes(
                    args,
                    transfer,
                    metadata,
                    probes,
                    packed_ecfp,
                    analysis,
                    lgbm_backend,
                )
            if ft:
                run_finetuning(args, task, split_path, ft)


if __name__ == "__main__":
    main()
