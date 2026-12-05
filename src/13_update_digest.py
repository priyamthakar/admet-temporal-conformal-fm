#!/usr/bin/env python3
"""
Rebuild and verify outputs/REPRODUCIBILITY_DIGEST.json across all Project 2
scripts, curated datasets, splits, embeddings, predictions, analysis tables,
SI tables, figures, and manuscript_docs.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
OUT_DIR = PROJECT_ROOT / "outputs"
DIGEST_PATH = OUT_DIR / "REPRODUCIBILITY_DIGEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_glob(directory: Path, patterns: tuple[str, ...]) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    files: list[Path] = []
    for pat in patterns:
        files.extend(directory.glob(pat))
    return {p.name: sha256_file(p) for p in sorted(set(files)) if p.is_file()}


def build_digest() -> dict:
    sections = {
        "scripts": hash_glob(SRC_DIR, ("*.py",)),
        "curated_data": hash_glob(OUT_DIR / "data", ("molecules.parquet", "ecfp4_2048.npz", "rdkit2d.npz")),
        "splits": hash_glob(OUT_DIR / "data" / "splits", ("*.parquet",)),
        "manifests": hash_glob(OUT_DIR / "data", ("splits_manifest.json",)),
        "frozen_embeddings": hash_glob(OUT_DIR / "embeddings", ("*.npz",)),
        "ft_embeddings": hash_glob(OUT_DIR / "ft_embeddings", ("*.npz",)),
        "predictions": hash_glob(OUT_DIR / "predictions", ("*.parquet",)),
        "analysis_tables": hash_glob(OUT_DIR / "analysis", ("*.csv", "*.json")),
        "si_tables": hash_glob(OUT_DIR / "si", ("*.csv",)),
        "figures": hash_glob(OUT_DIR / "figures", ("*.png", "*.pdf", "*.svg")),
        "manuscript_docs": hash_glob(PROJECT_ROOT / "work" / "jcim_manuscript", ("*.md",)),
    }
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **sections,
        "summary": {name: len(entries) for name, entries in sections.items()},
    }


def verify_digest(digest: dict) -> tuple[int, list[str]]:
    section_dirs = {
        "scripts": SRC_DIR,
        "curated_data": OUT_DIR / "data",
        "splits": OUT_DIR / "data" / "splits",
        "manifests": OUT_DIR / "data",
        "frozen_embeddings": OUT_DIR / "embeddings",
        "ft_embeddings": OUT_DIR / "ft_embeddings",
        "predictions": OUT_DIR / "predictions",
        "analysis_tables": OUT_DIR / "analysis",
        "si_tables": OUT_DIR / "si",
        "figures": OUT_DIR / "figures",
        "manuscript_docs": PROJECT_ROOT / "work" / "jcim_manuscript",
    }
    checked = 0
    errors: list[str] = []
    for section, base_dir in section_dirs.items():
        entries = digest.get(section, {})
        for fname, expected in entries.items():
            target = base_dir / fname
            if not target.is_file():
                errors.append(f"MISSING {section}/{fname}")
                continue
            actual = sha256_file(target)
            checked += 1
            if actual != expected:
                errors.append(f"MISMATCH {section}/{fname}: expected {expected[:12]}, got {actual[:12]}")
    return checked, errors


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2)
            tmp.write("\n")
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="Verify existing digest against files on disk")
    args = ap.parse_args()

    if args.verify:
        digest = json.loads(DIGEST_PATH.read_text(encoding="utf-8"))
        checked, errors = verify_digest(digest)
        print(f"Verified {checked} hashed files against {DIGEST_PATH.name}: errors={len(errors)}")
        if errors:
            for err in errors[:20]:
                print("  ERROR:", err)
            raise SystemExit(1)
        return

    digest = build_digest()
    atomic_write_json(DIGEST_PATH, digest)
    print(f"Wrote {DIGEST_PATH}:", json.dumps(digest["summary"]))


if __name__ == "__main__":
    main()
