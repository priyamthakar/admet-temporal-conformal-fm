#!/usr/bin/env python3
"""
Periodic private Hugging Face Hub checkpoint & output sync daemon for Project 2.
Verifies `private=True` before every upload and skips temporary/partial files.
"""
import argparse
import os
import time
from pathlib import Path

from huggingface_hub import HfApi


def sync_once(api: HfApi, repo_id: str, local_dir: Path, path_in_repo: str = "outputs") -> None:
    # Safety check: refuse to upload if repo is not private
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError(f"Refusing upload: repo {repo_id} is NOT private!")

    t0 = time.time()
    n_pred = len(list((local_dir / "predictions").glob("*.parquet"))) if (local_dir / "predictions").exists() else 0
    n_emb = len(list((local_dir / "embeddings").glob("*.npz"))) if (local_dir / "embeddings").exists() else 0
    n_ft = len(list((local_dir / "ft_embeddings").glob("*.npz"))) if (local_dir / "ft_embeddings").exists() else 0
    msg = f"Auto-sync: {n_pred} predictions, {n_emb} frozen embs, {n_ft} ft embs"

    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=msg,
        ignore_patterns=[
            "*.tmp",
            "*.tmp.*",
            "*.parquet.tmp",
            "*.npz.tmp",
            ".ckpt_*/*",
            ".ckpt_*",
            "*.log",
            "*.err",
            "__pycache__/*",
        ],
    )
    print(f"[HF-SYNC OK] {msg} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--path-in-repo", default="outputs")
    ap.add_argument("--interval-sec", type=int, default=600)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    # Ensure online mode for HF sync even if training workers use HF_HUB_OFFLINE=1
    os.environ.pop("HF_HUB_OFFLINE", None)
    api = HfApi()
    who = api.whoami()
    print(f"[HF-SYNC] Authenticated as {who['name']} -> private dataset {args.repo_id}", flush=True)

    local_dir = Path(args.local_dir)
    while True:
        try:
            sync_once(api, args.repo_id, local_dir, args.path_in_repo)
        except Exception as e:
            print(f"[HF-SYNC WARN] {type(e).__name__}: {e}", flush=True)
        if args.once:
            break
        time.sleep(args.interval_sec)


if __name__ == "__main__":
    main()
