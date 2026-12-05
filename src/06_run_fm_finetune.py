#!/usr/bin/env python3
"""Fit SMILES foundation models using validation carved strictly from train."""

import argparse
import math
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from common import SEEDS, list_all_splits, make_internal_train_val_mask, save_predictions_atomic


MODELS = {
    "chemberta2": ("DeepChem/ChemBERTa-77M-MTR", {"add_pooling_layer": False}, 3e-5),
    "molformer_xl": (
        "ibm/MoLFormer-XL-both-10pct",
        {"trust_remote_code": True, "deterministic_eval": True, "add_pooling_layer": False},
        2e-5,
    ),
}
RECIPES = ("lora", "full_ft")
HEAD_LR = 3e-4
QKV_NAMES = {"query", "key", "value", "q_proj", "k_proj", "v_proj", "query_key_value", "qkv"}


def attention_projection_pattern(backbone):
    """Match exact paths of the attention projections present in this checkpoint."""
    paths = []
    for name, layer in backbone.named_modules():
        parents, _, leaf = name.rpartition(".")
        if (
            isinstance(layer, nn.Linear)
            and leaf in QKV_NAMES
            and any("attention" in part or "attn" in part for part in parents.split("."))
        ):
            paths.append(re.escape(name))
    if not paths:
        raise ValueError(f"No linear QKV projections found in {type(backbone).__name__}")
    return "(?:" + "|".join(paths) + ")"


class SmilesRegressor(nn.Module):
    def __init__(self, model_name, recipe):
        super().__init__()
        checkpoint, model_kwargs, _ = MODELS[model_name]
        backbone = AutoModel.from_pretrained(checkpoint, dtype=torch.float32, **model_kwargs)
        hidden_size = backbone.config.hidden_size
        if recipe == "lora":
            backbone = get_peft_model(
                backbone,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.1,
                    target_modules=attention_projection_pattern(backbone),
                ),
            )
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))

    def forward(self, batch, penultimate=False):
        outputs = self.backbone(**batch, output_hidden_states=penultimate, return_dict=True)
        states = outputs.hidden_states[-2] if penultimate else outputs.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (states * mask.to(states.dtype)).sum(dim=1, dtype=torch.float32)
        pooled = pooled / mask.sum(dim=1).clamp_min(1)
        if penultimate:
            return pooled
        return self.head(pooled).squeeze(-1)


def tokenize_split(tokenizer, smiles):
    unique_smiles = smiles.unique().tolist()
    token_ids = tokenizer(
        unique_smiles, truncation=True, max_length=256, padding=False
    )["input_ids"]
    return dict(zip(unique_smiles, token_ids, strict=True))


def make_loader(tokenizer, token_cache, frame, batch_size, targets=None, shuffle=False):
    rows = [{"input_ids": token_cache[smiles]} for smiles in frame["canonical_smiles"]]
    if targets is not None:
        rows = list(zip(rows, targets, strict=True))

    def collate_fn(examples):
        labels = None
        if targets is not None:
            examples, labels = zip(*examples, strict=True)
            labels = torch.tensor(labels, dtype=torch.float32)
        batch = tokenizer.pad(
            list(examples), padding=True, pad_to_multiple_of=8,
            return_attention_mask=True, return_tensors="pt",
        )
        # A plain dict lets DataLoader pin the tensors alongside the labels.
        return dict(batch), labels

    return DataLoader(
        rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, pin_memory=True
    )


def to_cuda(batch):
    return {name: tensor.to("cuda", non_blocking=True) for name, tensor in batch.items()}


@torch.no_grad()
def validation_mse(model, loader):
    model.eval()
    squared_error = torch.zeros((), device="cuda")
    for batch, targets in loader:
        targets = targets.to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(to_cuda(batch))
        squared_error += nn.functional.mse_loss(preds.float(), targets, reduction="sum")
    return squared_error.item() / len(loader.dataset)


def fit_model(model, model_name, recipe, train_loader, val_loader, max_epochs, patience):
    parameters = [param for param in model.parameters() if param.requires_grad]
    if recipe == "lora":
        groups = parameters
    else:
        groups = [
            {"params": model.backbone.parameters(), "lr": MODELS[model_name][2]},
            {"params": model.head.parameters(), "lr": HEAD_LR},
        ]
    optimizer = torch.optim.AdamW(groups, lr=HEAD_LR, weight_decay=1e-2)
    steps = len(train_loader) * max_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * steps), num_training_steps=steps
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch, targets in train_loader:
            targets = targets.to("cuda", non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.mse_loss(model(to_cuda(batch)), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()

        optimizer.zero_grad(set_to_none=True)
        val_loss = validation_mse(model, val_loader)
        if math.isfinite(val_loss) and val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            # MoLFormer redraws its attention feature maps in train mode. Keep
            # their buffers as well as the learned weights for eval and restore.
            best_state = {
                name: value.detach().to(device="cpu", copy=True)
                for name, value in model.state_dict().items()
            }
        if epoch - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training ended without a finite internal validation loss")
    model.load_state_dict(best_state)
    return best_epoch


@torch.inference_mode()
def infer(model, loader, penultimate=False):
    model.eval()
    dtype = torch.float16 if penultimate else torch.float32
    results = []
    for batch, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            output = model(to_cuda(batch), penultimate=penultimate)
        results.append(output.to(device="cpu", dtype=dtype).numpy())
    result = np.concatenate(results)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite values in fine-tuned model output")
    return result


def save_embeddings_atomic(path, frame, embeddings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
            np.savez(
                tmp, mol_id=frame["mol_id"].to_numpy(dtype=np.int64),
                split=frame["split"].to_numpy(dtype=str), X=embeddings,
            )
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run_split(args, tokenizer, model_name, task_id, regime, split_path, pending, seeds):
    sdf = pd.read_parquet(split_path)
    tr_df = sdf[sdf["split"] == "train"].reset_index(drop=True)
    if len(tr_df) <= 30:
        raise ValueError(f"{split_path} has too few training rows for internal validation")
    val_mask = make_internal_train_val_mask(tr_df, regime)
    fit_df = tr_df[~val_mask]
    va_df = tr_df[val_mask].copy()
    if fit_df.empty or va_df.empty:
        raise ValueError(f"{split_path} requires nonempty train_fit and train_val partitions")
    va_df["split"] = "train_val"
    eval_df = pd.concat([va_df, sdf[sdf["split"].isin(["cal", "test"])]], ignore_index=True)

    y_fit = fit_df["y"].to_numpy(dtype=np.float64)
    y_mu, y_sd = float(y_fit.mean()), float(y_fit.std())
    if y_sd <= 1e-6:
        y_sd = 1.0
    y_fit_z = ((y_fit - y_mu) / y_sd).astype(np.float32)
    y_val_z = ((va_df["y"].to_numpy(dtype=np.float64) - y_mu) / y_sd).astype(np.float32)

    # Stateless, per-SMILES tokenization is shared across recipes and seeds.
    # During fitting only the train_fit and train_val loaders are consumed.
    cache = tokenize_split(tokenizer, sdf["canonical_smiles"])
    train_loader = make_loader(tokenizer, cache, fit_df, args.batch_size, y_fit_z, shuffle=True)
    val_loader = make_loader(tokenizer, cache, va_df, args.batch_size, y_val_z)
    eval_loader = make_loader(tokenizer, cache, eval_df, args.batch_size)
    all_loader = make_loader(tokenizer, cache, sdf, args.batch_size) if 0 in seeds else None

    for recipe, out_path in pending:
        start = time.perf_counter()
        max_epochs = args.max_epochs_lora if recipe == "lora" else args.max_epochs_ft
        preds_by_seed = {}
        best_epochs = {}
        for seed in seeds:
            torch.manual_seed(seed)
            model = SmilesRegressor(model_name, recipe)
            try:
                model.to("cuda")
                best_epochs[seed] = fit_model(
                    model, model_name, recipe, train_loader, val_loader, max_epochs, args.patience
                )
                preds_by_seed[seed] = infer(model, eval_loader) * y_sd + y_mu
                if seed == 0:
                    embeddings = infer(model, all_loader, penultimate=True)
                    save_embeddings_atomic(args.ft_emb_dir / f"{out_path.stem}.npz", sdf, embeddings)
            finally:
                del model
                torch.cuda.empty_cache()
            print(f"[{out_path.stem}] seed={seed} best_epoch={best_epochs[seed]}", flush=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_path.parent) as staging_dir:
            staged_path = Path(staging_dir) / out_path.name
            save_predictions_atomic(
                staged_path,
                eval_df,
                preds_by_seed,
                {
                    "model_family": model_name,
                    "recipe": recipe,
                    "task_id": task_id,
                    "regime": regime,
                    "best_epochs": best_epochs,
                    "sec": round(time.perf_counter() - start, 1),
                },
            )
            # Publish the resume marker only after the JSON and seed-0 NPZ are ready.
            staged_path.with_suffix(".json").replace(out_path.with_suffix(".json"))
            staged_path.replace(out_path)
        print(f"Saved {out_path}", flush=True)


def comma_list(value):
    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ft-emb-dir", type=Path, required=True)
    parser.add_argument("--models", type=comma_list, default=",".join(MODELS))
    parser.add_argument("--recipes", type=comma_list, default=",".join(RECIPES))
    parser.add_argument("--tasks", type=comma_list, default="", help="Comma-separated task IDs (default: all)")
    parser.add_argument("--regimes", type=comma_list, default="", help="Comma-separated regimes (default: all)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs-lora", type=int, default=30)
    parser.add_argument("--max-epochs-ft", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seeds", type=comma_list, default=",".join(map(str, SEEDS)))
    args = parser.parse_args()

    if not args.models or set(args.models).difference(MODELS):
        parser.error(f"--models must select from {', '.join(MODELS)}")
    if not args.recipes or set(args.recipes).difference(RECIPES):
        parser.error(f"--recipes must select from {', '.join(RECIPES)}")
    if min(args.batch_size, args.max_epochs_lora, args.max_epochs_ft, args.patience) < 1:
        parser.error("batch size, epoch limits, and patience must be positive")
    try:
        seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
    except ValueError:
        parser.error("--seeds must be a comma-separated list of integers")
    if not seeds or any(seed < 0 or seed >= 2**64 for seed in seeds):
        parser.error("--seeds must contain unsigned 64-bit integers")

    splits = [
        (task_id, regime, path)
        for task_id, regime, path in list_all_splits(args.data_dir)
        if (not args.tasks or task_id in args.tasks)
        and (not args.regimes or regime in args.regimes)
    ]
    if not splits:
        parser.error(f"no matching splits in {args.data_dir / 'splits'}")

    for model_name in args.models:
        tokenizer = None
        for task_id, regime, path in splits:
            outputs = {
                recipe: args.out_dir / f"{model_name}__{recipe}__{task_id}__{regime}.parquet"
                for recipe in args.recipes
            }
            pending = [(recipe, out_path) for recipe, out_path in outputs.items() if not out_path.exists()]
            if not pending:
                continue
            if tokenizer is None:
                if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Fine-tuning requires a CUDA device with bfloat16 support")
                checkpoint, model_kwargs, _ = MODELS[model_name]
                tokenizer = AutoTokenizer.from_pretrained(
                    checkpoint, trust_remote_code=model_kwargs.get("trust_remote_code", False)
                )
            run_split(args, tokenizer, model_name, task_id, regime, path, pending, seeds)


if __name__ == "__main__":
    main()
