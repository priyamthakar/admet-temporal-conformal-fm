#!/usr/bin/env python3
"""
Verify SHA-256 integrity of the GitHub release artifacts against
outputs/REPRODUCIBILITY_DIGEST.json.

By default, verifies all 59 repository-shipped files (scripts, manifest,
compact analysis tables, SI tables, figures, and manuscript/audit docs).
Pass --full after running scripts/download_hf_artifacts.py to verify all
1,207 hashed artifacts including raw splits, embeddings, and 781 prediction runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
DIGEST_PATH = OUT_DIR / "REPRODUCIBILITY_DIGEST.json"

HF_ONLY_ANALYSIS = {
    "abstention_utility.csv",
    "conformal_results_per_run.csv",
}

SECTION_DIRS = {
    "scripts": ROOT / "src",
    "curated_data": OUT_DIR / "data",
    "splits": OUT_DIR / "data" / "splits",
    "manifests": OUT_DIR / "data",
    "frozen_embeddings": OUT_DIR / "embeddings",
    "ft_embeddings": OUT_DIR / "ft_embeddings",
    "predictions": OUT_DIR / "predictions",
    "analysis_tables": OUT_DIR / "analysis",
    "si_tables": OUT_DIR / "si",
    "figures": OUT_DIR / "figures",
    "manuscript_docs": ROOT / "work" / "jcim_manuscript",
}

STANDALONE_SECTIONS = {
    "scripts",
    "manifests",
    "analysis_tables",
    "si_tables",
    "figures",
    "manuscript_docs",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(full: bool = False) -> tuple[int, list[str]]:
    digest = json.loads(DIGEST_PATH.read_text(encoding="utf-8"))
    sections = SECTION_DIRS.keys() if full else STANDALONE_SECTIONS
    checked = 0
    errors: list[str] = []

    for section in sections:
        base_dir = SECTION_DIRS[section]
        entries = digest.get(section, {})
        for fname, expected in entries.items():
            if not full and section == "analysis_tables" and fname in HF_ONLY_ANALYSIS:
                continue
            target = base_dir / fname
            if not target.is_file():
                errors.append(f"MISSING {section}/{fname}")
                continue
            actual = sha256_file(target)
            checked += 1
            if actual != expected:
                errors.append(f"MISMATCH {section}/{fname}: expected {expected[:12]}, got {actual[:12]}")

    expected_count = sum(digest["summary"].values()) if full else 59
    if checked != expected_count and not errors:
        errors.append(f"Unexpected verified file count: checked={checked} != expected={expected_count}")
    return checked, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="Verify all 1,207 artifacts after Hugging Face download")
    args = ap.parse_args()

    checked, errors = verify(full=args.full)
    mode = "full archive" if args.full else "standalone GitHub release"
    print(f"Verified {checked} SHA-256 digests ({mode}): errors={len(errors)}")
    if errors:
        for err in errors[:20]:
            print("  ERROR:", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
