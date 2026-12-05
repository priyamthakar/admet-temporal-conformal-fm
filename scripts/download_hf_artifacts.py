#!/usr/bin/env python3
"""
Download the complete frozen Project 2 artifact archive (~2.34 GB, 1,207 SHA-256
verified files) from Hugging Face Datasets into this repository root.

Usage:
    python scripts/download_hf_artifacts.py --verify
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "priyamthakar55/admet-temporal-conformal-fm"
REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Public Hugging Face dataset repository ID")
    ap.add_argument("--local-dir", type=Path, default=REPO_ROOT, help="Target root directory (default: repo root)")
    ap.add_argument("--verify", action="store_true", help="Run verify_release.py --full after download")
    args = ap.parse_args()

    os.environ.pop("HF_HUB_OFFLINE", None)
    allow_patterns = [
        "outputs/REPRODUCIBILITY_DIGEST.json",
        "outputs/data/**",
        "outputs/embeddings/**",
        "outputs/ft_embeddings/**",
        "outputs/predictions/**",
        "outputs/analysis/conformal_results_per_run.csv",
        "outputs/analysis/abstention_utility.csv",
    ]
    print(f"[HF] Downloading frozen archive from {args.repo_id} -> {args.local_dir}", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(args.local_dir),
        allow_patterns=allow_patterns,
    )
    print("[HF OK] Download complete.", flush=True)

    if args.verify:
        cmd = [sys.executable, str(REPO_ROOT / "verify_release.py"), "--full"]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        return int(res.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
