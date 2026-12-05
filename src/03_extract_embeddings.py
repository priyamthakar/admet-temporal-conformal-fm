#!/usr/bin/env python3
"""
Extract frozen pretrained embeddings for all unique molecules in `molecules.parquet`
across the 4 chemical foundation models:
  - chemberta2   : DeepChem/ChemBERTa-77M-MTR (384-d)
  - molformer_xl : ibm/MoLFormer-XL-both-10pct (768-d)
  - unimol2      : Uni-Mol2 84M 3D conformer-aware foundation model (768-d)
  - minimol      : Graphcore MiniMol MPNN++ graph foundation model (512-d)

Each embedding file is saved atomically as `<out_dir>/<fm_name>.npz` with `X` (float32, [M, D])
and `mol_id` (int64, [M]). Resume-safe per model and chunk-checkpointed for 3D conformer models.
"""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def extract_hf_smiles(model_id: str, smiles: list[str], out_path: Path, batch_size: int = 256, max_len: int = 256):
    if out_path.exists():
        print(f"[SKIP] {out_path.name} already exists", flush=True)
        return
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    print(f"[EMB] Extracting {model_id} for {len(smiles)} molecules...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).cuda().eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc)
                hs = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embs.append(pooled.cpu().numpy().astype(np.float32))
            if (i // batch_size) % 40 == 0 and i > 0:
                print(f"  {model_id}: {i}/{len(smiles)} ({time.time()-t0:.1f}s)", flush=True)

    X = np.vstack(embs)
    assert X.shape[0] == len(smiles)
    tmp = out_path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, X=X, mol_id=np.arange(len(smiles), dtype=np.int64))
    tmp.replace(out_path)
    print(f"[DONE] {out_path.name}: shape={X.shape} in {time.time()-t0:.1f}s", flush=True)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def extract_unimol2(smiles: list[str], out_path: Path, chunk_size: int = 4000, model_size: str = "84m"):
    if out_path.exists():
        print(f"[SKIP] {out_path.name} already exists", flush=True)
        return
    from unimol_tools import UniMolRepr

    t0 = time.time()
    ckpt_dir = out_path.parent / f".ckpt_{out_path.stem}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[EMB] Extracting Uni-Mol2 ({model_size}) for {len(smiles)} molecules (chunks of {chunk_size})...", flush=True)
    clf = UniMolRepr(data_type="molecule", remove_hs=False, model_name="unimolv2", model_size=model_size)

    parts = []
    for ci, start in enumerate(range(0, len(smiles), chunk_size)):
        end = min(start + chunk_size, len(smiles))
        cpath = ckpt_dir / f"chunk_{ci:04d}.npy"
        if cpath.exists():
            arr = np.load(cpath)
            if arr.shape[0] == (end - start):
                parts.append(arr)
                continue
        sub = smiles[start:end]
        tc = time.time()
        reprs = clf.get_repr(sub, return_atomic_reprs=False)
        if isinstance(reprs, dict):
            arr = np.asarray(reprs["cls_repr"], dtype=np.float32)
        else:
            arr = np.asarray(reprs, dtype=np.float32)
        assert arr.shape[0] == len(sub), f"Expected {len(sub)}, got {arr.shape}"
        np.save(cpath, arr)
        parts.append(arr)
        print(f"  Uni-Mol2 chunk {ci}: {end}/{len(smiles)} shape={arr.shape} ({time.time()-tc:.1f}s)", flush=True)

    X = np.vstack(parts).astype(np.float32)
    tmp = out_path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, X=X, mol_id=np.arange(len(smiles), dtype=np.int64))
    tmp.replace(out_path)
    print(f"[DONE] {out_path.name}: shape={X.shape} in {time.time()-t0:.1f}s", flush=True)
    del clf
    gc.collect()
    torch.cuda.empty_cache()


def extract_minimol(smiles: list[str], out_path: Path, batch_size: int = 512):
    if out_path.exists():
        print(f"[SKIP] {out_path.name} already exists", flush=True)
        return
    from minimol import Minimol

    t0 = time.time()
    ckpt_dir = out_path.parent / f".ckpt_{out_path.stem}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EMB] Extracting MiniMol for {len(smiles)} molecules...", flush=True)
    model = Minimol(batch_size=batch_size)
    parts = []
    chunk = 10000
    for ci, start in enumerate(range(0, len(smiles), chunk)):
        end = min(start + chunk, len(smiles))
        cpath = ckpt_dir / f"chunk_{ci:04d}.npy"
        if cpath.exists():
            arr = np.load(cpath)
            if arr.shape[0] == (end - start):
                parts.append(arr)
                continue
        res = model(smiles[start:end])
        arr = np.stack([r.detach().cpu().numpy() if torch.is_tensor(r) else np.asarray(r) for r in res]).astype(np.float32)
        np.save(cpath, arr)
        parts.append(arr)
        print(f"  MiniMol chunk {ci}: {end}/{len(smiles)} shape={arr.shape} ({time.time()-t0:.1f}s)", flush=True)

    X = np.vstack(parts).astype(np.float32)
    tmp = out_path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, X=X, mol_id=np.arange(len(smiles), dtype=np.int64))
    tmp.replace(out_path)
    print(f"[DONE] {out_path.name}: shape={X.shape} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", default="chemberta2,molformer_xl,unimol2,minimol")
    ap.add_argument("--unimol-chunk", type=int, default=4000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mol_df = pd.read_parquet(Path(args.data_dir) / "molecules.parquet")
    smiles = mol_df["canonical_smiles"].tolist()
    print(f"Loaded {len(smiles)} canonical SMILES from molecules.parquet", flush=True)

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in wanted:
        if m == "chemberta2":
            extract_hf_smiles("DeepChem/ChemBERTa-77M-MTR", smiles, out_dir / "chemberta2.npz", batch_size=512)
        elif m == "molformer_xl":
            extract_hf_smiles("ibm/MoLFormer-XL-both-10pct", smiles, out_dir / "molformer_xl.npz", batch_size=256)
        elif m == "unimol2":
            extract_unimol2(smiles, out_dir / "unimol2.npz", chunk_size=args.unimol_chunk)
        elif m == "minimol":
            extract_minimol(smiles, out_dir / "minimol.npz")
        else:
            raise ValueError(f"Unknown model: {m}")


if __name__ == "__main__":
    main()
