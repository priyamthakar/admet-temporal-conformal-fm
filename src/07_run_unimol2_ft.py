#!/usr/bin/env python3
"""Fine-tune Uni-Mol2 84M with a shared conformer cache and train-only validation."""

import argparse
import inspect
import pickle
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from common import SEEDS, list_all_splits, make_internal_train_val_mask, save_predictions_atomic


MODEL_SIZE = "84m"
RECIPE_EPOCHS = {"lora": 25, "full_ft": 20}
PATIENCE = 5
HEAD_LR = 3e-4
BACKBONE_LR = 5e-5
CONFORMER_CHUNK_SIZE = 4000
FEATURE_PARAMS = {"data_type": "molecule", "remove_hs": False, "max_atoms": 256}
FEATURE_KEYS = {
    "atom_feat", "atom_mask", "edge_feat", "shortest_path", "degree", "pair_type",
    "attn_bias", "src_tokens", "src_coord",
}
# Bound padded atom pairs per forward since Uni-Mol2 expands each pair
# into a large outer product. The optimizer still uses the full CLI batch size.
MAX_BATCH_PAIRS = 32 * 64**2


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
            yield tmp
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def generate_conformers(smiles):
    from unimol_tools.data.conformer import UniMolV2Feature

    # In 0.1.6 DataHub routes Uni-Mol2 to UniMolV2Feature, while
    # ConformerGen produces Uni-Mol v1 inputs. Match UniMolRepr's settings.
    inspect.signature(UniMolV2Feature).bind(**FEATURE_PARAMS)
    conformer = UniMolV2Feature(**FEATURE_PARAMS)
    features = []
    np.random.seed(42)  # Uni-Mol2 uses NumPy when cropping large molecules.
    for start in range(0, len(smiles), CONFORMER_CHUNK_SIZE):
        end = min(start + CONFORMER_CHUNK_SIZE, len(smiles))
        chunk, _ = conformer.transform(smiles[start:end])
        if len(chunk) != end - start or any(feature.keys() != FEATURE_KEYS for feature in chunk):
            raise ValueError(f"Invalid Uni-Mol2 conformers for mol_id range [{start}, {end})")
        features.extend(chunk)
        print(f"[CONF] {end}/{len(smiles)} molecules", flush=True)
    return features


def load_conformer_cache(data_dir, path):
    molecules = pd.read_parquet(
        data_dir / "molecules.parquet", columns=["mol_id", "canonical_smiles"]
    ).sort_values("mol_id")
    mol_ids = molecules["mol_id"].to_numpy()
    if not len(mol_ids) or not np.array_equal(mol_ids, np.arange(len(mol_ids))):
        raise ValueError("molecules.parquet must have one row per consecutive mol_id starting at 0")
    smiles = molecules["canonical_smiles"].tolist()
    metadata = {
        "unimol_tools": "0.1.6",
        "model_name": "unimolv2",
        "params": FEATURE_PARAMS,
        "smiles_by_mol_id": smiles,
        "chunk_size": CONFORMER_CHUNK_SIZE,
    }
    chunk_dir = path.parent / f"{path.stem}_chunks"

    if not path.exists():
        from filelock import FileLock
        from unimol_tools.data.conformer import UniMolV2Feature

        path.parent.mkdir(parents=True, exist_ok=True)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{path}.lock"):
            if not path.exists():
                inspect.signature(UniMolV2Feature).bind(**FEATURE_PARAMS)
                conformer = UniMolV2Feature(**FEATURE_PARAMS)
                chunk_names = []
                features = []
                for ci, start in enumerate(range(0, len(smiles), CONFORMER_CHUNK_SIZE)):
                    end = min(start + CONFORMER_CHUNK_SIZE, len(smiles))
                    cname = f"chunk_{ci:04d}.pkl"
                    cpath = chunk_dir / cname
                    if cpath.exists():
                        with cpath.open("rb") as cfh:
                            chunk = pickle.load(cfh)
                        if len(chunk) == end - start and all(f.keys() == FEATURE_KEYS for f in chunk):
                            features.extend(chunk)
                            chunk_names.append(cname)
                            print(f"[CONF-CACHED] {end}/{len(smiles)} molecules", flush=True)
                            continue
                    np.random.seed(42 + ci)
                    chunk, _ = conformer.transform(smiles[start:end])
                    if len(chunk) != end - start or any(f.keys() != FEATURE_KEYS for f in chunk):
                        raise ValueError(f"Invalid Uni-Mol2 conformers for mol_id range [{start}, {end})")
                    # Convert arrays cleanly to contiguous numpy to keep pickle tiny and segfault-free
                    clean_chunk = [{k: np.asarray(v) for k, v in feat.items()} for feat in chunk]
                    with atomic_file(cpath) as cfh:
                        pickle.dump(clean_chunk, cfh, protocol=pickle.HIGHEST_PROTOCOL)
                    features.extend(clean_chunk)
                    chunk_names.append(cname)
                    print(f"[CONF] {end}/{len(smiles)} molecules (saved {cname})", flush=True)

                with atomic_file(path) as fh:
                    pickle.dump(
                        {"metadata": metadata, "chunk_dir": str(chunk_dir), "chunk_names": chunk_names},
                        fh,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                print(f"[CACHE] Saved {len(features)} molecules across {len(chunk_names)} chunks -> {path}", flush=True)
                return features

    with path.open("rb") as fh:
        cached = pickle.load(fh)
    if not isinstance(cached, dict) or cached.get("metadata") != metadata:
        raise ValueError(f"{path} does not match molecules.parquet or the conformer settings")
    if "chunk_names" in cached:
        cdir = Path(cached["chunk_dir"])
        features = []
        for cname in cached["chunk_names"]:
            with (cdir / cname).open("rb") as cfh:
                features.extend(pickle.load(cfh))
    else:
        features = cached["features"]
    if len(features) != len(smiles) or any(feature.keys() != FEATURE_KEYS for feature in features):
        raise ValueError(f"Expected one Uni-Mol2 feature dictionary per mol_id in {path}")
    print(f"[CACHE] Verified {len(features)} molecules in {path}", flush=True)
    return features


def make_model(recipe=None):
    from unimol_tools.models.unimolv2 import UniMolV2Model

    model = UniMolV2Model(output_dim=1, model_size=MODEL_SIZE).float()
    if recipe == "lora":
        from peft import LoraConfig, get_peft_model

        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["linear_q", "linear_k", "linear_v", "linear_o"],
                modules_to_save=["classification_head"],
            ),
        )
        # The adapters live in the underlying modules. Call their Uni-Mol2
        # forward directly so PEFT never adds text-model kwargs.
        model = peft_model.get_base_model()
    return model.to("cuda")


def atom_bounded_batches(samples):
    start = 0
    max_atoms = 0
    for i, (feature, _) in enumerate(samples):
        atoms = len(feature["src_tokens"]) + 1
        padded_atoms = max(max_atoms, atoms)
        if i > start and (i - start + 1) * padded_atoms**2 > MAX_BATCH_PAIRS:
            yield samples[start:i]
            start = i
            max_atoms = atoms
        else:
            max_atoms = padded_atoms
    yield samples[start:]


def batches(cache, mol_ids, batch_size, targets=None):
    order = np.arange(len(mol_ids)) if targets is None else torch.randperm(len(mol_ids)).numpy()
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        yield [
            (cache[mol_ids[i]], 0.0 if targets is None else targets[i])
            for i in indices
        ]


def forward_batch(model, samples, bf16, return_repr=False):
    batch, labels = model.batch_collate_fn(samples)
    batch = {name: tensor.to("cuda") for name, tensor in batch.items()}
    # Keep the model and geometric inputs in FP32. Autocast eligible CUDA ops.
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        output = model(**batch, return_repr=return_repr, return_atomic_reprs=False)
    return output if return_repr else output.squeeze(-1), labels


@torch.inference_mode()
def infer(model, cache, mol_ids, batch_size, bf16, repr_dtype=None):
    model.eval()
    results = []
    for batch in batches(cache, mol_ids, batch_size):
        for samples in atom_bounded_batches(batch):
            output, _ = forward_batch(model, samples, bf16, return_repr=repr_dtype is not None)
            results.append(output.to(device="cpu", dtype=repr_dtype or torch.float32).numpy())
    result = np.concatenate(results)
    expected_shape = (len(mol_ids), 768) if repr_dtype is not None else (len(mol_ids),)
    if result.shape != expected_shape or not np.isfinite(result).all():
        raise RuntimeError(f"Expected finite Uni-Mol2 output of shape {expected_shape}, got {result.shape}")
    return result


def fit_model(model, recipe, cache, fit_ids, y_fit, val_ids, y_val, batch_size, bf16):
    if recipe == "lora":
        groups = [param for param in model.parameters() if param.requires_grad]
    else:
        head = list(model.classification_head.parameters())
        head_ids = {id(param) for param in head}
        groups = [
            {"params": [param for param in model.parameters() if id(param) not in head_ids],
             "lr": BACKBONE_LR},
            {"params": head, "lr": HEAD_LR},
        ]
    optimizer = torch.optim.AdamW(groups, lr=HEAD_LR, weight_decay=1e-2)

    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, RECIPE_EPOCHS[recipe] + 1):
        model.train()
        for batch in batches(cache, fit_ids, batch_size, targets=y_fit):
            optimizer.zero_grad(set_to_none=True)
            for samples in atom_bounded_batches(batch):
                output, labels = forward_batch(model, samples, bf16)
                targets = labels.to(device=output.device, dtype=torch.float32)
                loss = F.mse_loss(output.float(), targets, reduction="sum") / len(batch)
                loss.backward()
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        preds = infer(model, cache, val_ids, batch_size, bf16)
        val_loss = float(np.mean((preds.astype(np.float64) - y_val) ** 2))
        print(f"  epoch={epoch} train_val_mse={val_loss:.6g}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().to(device="cpu", copy=True)
                for name, value in model.state_dict().items()
            }
        if epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Training ended without a finite internal validation loss")
    model.load_state_dict(best_state)
    return best_epoch


def save_frozen_embeddings(path, cache, batch_size, bf16):
    mol_ids = np.arange(len(cache), dtype=np.int64)
    model = make_model()
    try:
        embeddings = infer(model, cache, mol_ids, batch_size, bf16, repr_dtype=torch.float32)
        with atomic_file(path) as fh:
            np.savez_compressed(fh, mol_id=mol_ids, X=embeddings)
    finally:
        del model
        torch.cuda.empty_cache()
    print(f"[DONE] {path}: shape={embeddings.shape}", flush=True)


def run_split(args, cache, task_id, regime, split_path, pending, bf16):
    sdf = pd.read_parquet(split_path)
    tr_df = sdf[sdf["split"] == "train"].reset_index(drop=True)
    if len(tr_df) <= 30:
        raise ValueError(f"{split_path} has too few train rows for the internal validation split")
    val_mask = make_internal_train_val_mask(tr_df, regime)
    fit_df = tr_df[~val_mask]
    val_df = tr_df[val_mask].copy()
    if fit_df.empty or val_df.empty:
        raise ValueError(f"{split_path} requires nonempty train_fit and train_val partitions")

    fit_ids = fit_df["mol_id"].to_numpy(dtype=np.int64)
    val_ids = val_df["mol_id"].to_numpy(dtype=np.int64)
    y_fit = fit_df["y"].to_numpy(dtype=np.float64)
    y_val = val_df["y"].to_numpy(dtype=np.float64)
    if not np.isfinite(y_fit).all() or not np.isfinite(y_val).all():
        raise ValueError(f"{split_path} contains non-finite training targets")
    y_mu, y_sd = float(y_fit.mean()), float(y_fit.std())
    if y_sd <= 1e-6:
        y_sd = 1.0
    y_fit = ((y_fit - y_mu) / y_sd).astype(np.float32)
    y_val = ((y_val - y_mu) / y_sd).astype(np.float32)
    val_df["split"] = "train_val"

    for recipe, out_path in pending:
        start = time.perf_counter()
        preds_by_seed = {}
        best_epochs = {}
        for seed in args.seeds:
            print(f"[FIT] {out_path.stem} seed={seed}", flush=True)
            torch.manual_seed(seed)
            model = make_model(recipe)
            try:
                best_epochs[seed] = fit_model(
                    model, recipe, cache, fit_ids, y_fit, val_ids, y_val, args.batch_size, bf16
                )
                eval_df = pd.concat([val_df, sdf[sdf["split"].isin(["cal", "test"])]], ignore_index=True)
                eval_ids = eval_df["mol_id"].to_numpy(dtype=np.int64)
                preds_by_seed[seed] = infer(model, cache, eval_ids, args.batch_size, bf16) * y_sd + y_mu
                if seed == 0:
                    all_ids = sdf["mol_id"].to_numpy(dtype=np.int64)
                    embeddings = infer(
                        model, cache, all_ids, args.batch_size, bf16, repr_dtype=torch.float16
                    )
                    with atomic_file(args.ft_emb_dir / f"{out_path.stem}.npz") as fh:
                        np.savez(fh, mol_id=all_ids, split=sdf["split"].to_numpy(dtype=str), X=embeddings)
            finally:
                del model
                torch.cuda.empty_cache()
            print(f"  seed={seed} best_epoch={best_epochs[seed]}", flush=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_path.parent) as staging_dir:
            staged_path = Path(staging_dir) / out_path.name
            save_predictions_atomic(
                staged_path,
                eval_df,
                preds_by_seed,
                {
                    "model_family": "unimol2",
                    "model_size": MODEL_SIZE,
                    "recipe": recipe,
                    "task_id": task_id,
                    "regime": regime,
                    "best_epochs": best_epochs,
                    "sec": round(time.perf_counter() - start, 1),
                },
            )
            # The parquet is the resume marker. Publish it after the companion files.
            staged_path.with_suffix(".json").replace(out_path.with_suffix(".json"))
            staged_path.replace(out_path)
        print(f"[DONE] {out_path}", flush=True)


def comma_list(value):
    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--conf-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--ft-emb-dir", type=Path)
    parser.add_argument("--recipes", type=comma_list, default=",".join(RECIPE_EPOCHS))
    parser.add_argument("--tasks", type=comma_list, default="", help="Comma-separated task IDs (default: all)")
    parser.add_argument("--regimes", type=comma_list, default="", help="Comma-separated regimes (default: all)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=comma_list, default=",".join(map(str, SEEDS)))
    parser.add_argument("--build-cache-only", action="store_true")
    parser.add_argument("--also-save-frozen-emb", type=Path)
    args = parser.parse_args()

    if not args.recipes or set(args.recipes).difference(RECIPE_EPOCHS):
        parser.error(f"--recipes must select from {', '.join(RECIPE_EPOCHS)}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        args.seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
    except ValueError:
        parser.error("--seeds must be a comma-separated list of integers")
    if not args.seeds or any(seed < 0 or seed >= 2**64 for seed in args.seeds):
        parser.error("--seeds must contain unsigned 64-bit integers")

    jobs = []
    if not args.build_cache_only:
        if args.out_dir is None or (0 in args.seeds and args.ft_emb_dir is None):
            parser.error("training requires --out-dir and seed 0 also requires --ft-emb-dir")
        splits = [
            (task, regime, path)
            for task, regime, path in list_all_splits(args.data_dir)
            if (not args.tasks or task in args.tasks) and (not args.regimes or regime in args.regimes)
        ]
        if not splits:
            parser.error(f"no matching splits in {args.data_dir / 'splits'}")
        for task, regime, split_path in splits:
            pending = []
            for recipe in args.recipes:
                path = args.out_dir / f"unimol2__{recipe}__{task}__{regime}.parquet"
                if path.exists():
                    print(f"[SKIP] {path} already exists", flush=True)
                else:
                    pending.append((recipe, path))
            if pending:
                jobs.append((task, regime, split_path, pending))

    frozen_path = args.also_save_frozen_emb
    save_frozen = frozen_path is not None and not frozen_path.exists()
    if not (args.build_cache_only or jobs or save_frozen):
        return
    cache = load_conformer_cache(args.data_dir, args.conf_cache)

    if jobs or save_frozen:
        if not torch.cuda.is_available():
            raise RuntimeError("Uni-Mol2 model execution requires CUDA")
        bf16 = torch.cuda.is_bf16_supported()
        if save_frozen:
            save_frozen_embeddings(frozen_path, cache, args.batch_size, bf16)
        for task, regime, split_path, pending in jobs:
            run_split(args, cache, task, regime, split_path, pending, bf16)


if __name__ == "__main__":
    main()
