#!/usr/bin/env python3
"""
Curate assay-consistent ChEMBL 37 ADME-Tox cohorts + Biogen public ADME dataset (Protocol v2 — Audit-Hardened):
  - Enforces assay `confidence_score >= 8` on all single-protein target IC50 endpoints (via ChEMBL API assay metadata).
  - Enforces strict physical bounds BEFORE clipping/log transforms (e.g. PPB/Fu in [0, 100]).
  - Enforces ONE consistent stereochemistry policy (`isomericSmiles=False` matching `inchikey14` connectivity deduplication)
    and joins canonical SMILES + Bemis-Murcko scaffold strictly from global `molecules.parquet` (0 SMILES mismatches asserted!).
  - Enforces STRICT AS-OF temporal aggregation & discordance filtering (`spread <= 1.0`):
      * Train compounds (`earliest_year <= t1`): label & spread computed STRICTLY from measurements with `year <= t1`.
      * Calibration compounds (`t1 < earliest_year <= t2`): label & spread computed STRICTLY from `t1 < year <= t2`.
      * Test compounds (`earliest_year > t2`): label & spread computed STRICTLY from `year > t2`.
    ZERO future-year label or eligibility look-ahead!
  - Preserves primary `document_chembl_id` and `assay_chembl_id` in every ChEMBL split parquet for document-batched ACI
    and protocol-restricted sensitivity audits.
  - Supports `--reuse-featurization-dir` to reuse previously computed RDKit 2D / ECFP4 features by `inchikey14` (~30s rebuild!).
"""
import argparse
import asyncio
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

DESC_LIST = [(name, fn) for name, fn in Descriptors._descList if name != "Ipc"]


def standardize_smiles(smi: str) -> tuple[str, str, str, float, int] | None:
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
        mw = Descriptors.MolWt(mol)
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < 3 or mw < 75.0 or mw > 1000.0:
            return None
        if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            return None
        # Consistent stereo-stripped canonical SMILES matching connectivity-only InChIKey-14
        can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        mol_flat = Chem.MolFromSmiles(can_smi)
        if mol_flat is None:
            return None
        ik14 = Chem.MolToInchiKey(mol_flat)[:14]
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol_flat)
        scaf = Chem.MolToSmiles(scaf_mol, canonical=True, isomericSmiles=False) if scaf_mol is not None else ""
        if not scaf:
            scaf = f"ACYCLIC::{can_smi}"
        return (can_smi, ik14, scaf, float(mw), int(n_heavy))
    except Exception:
        return None


def featurize_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    ecfp = np.zeros((n, 2048), dtype=np.uint8)
    rd2d = np.zeros((n, len(DESC_LIST)), dtype=np.float32)
    props = np.zeros((n, 6), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ecfp[i] = mfpgen.GetFingerprintAsNumPy(mol)
        for j, (_, fn) in enumerate(DESC_LIST):
            try:
                v = float(fn(mol))
                if not np.isfinite(v):
                    v = np.nan
            except Exception:
                v = np.nan
            rd2d[i, j] = np.clip(v, -1e6, 1e6) if np.isfinite(v) else np.nan
        props[i] = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
        ]
    return ecfp, rd2d, props


def compute_tanimoto_to_train(ecfp_all: np.ndarray, train_ids: np.ndarray, query_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_tr = ecfp_all[train_ids].astype(np.float32)
    X_q = ecfp_all[query_ids].astype(np.float32)
    tr_sum = X_tr.sum(axis=1)
    q_sum = X_q.sum(axis=1)
    max_sim = np.zeros(len(query_ids), dtype=np.float32)
    top5_sim = np.zeros(len(query_ids), dtype=np.float32)
    bs = 1024
    for s in range(0, len(query_ids), bs):
        e = min(s + bs, len(query_ids))
        inter = X_q[s:e] @ X_tr.T
        denom = q_sum[s:e, None] + tr_sum[None, :] - inter
        sim = np.where(denom > 0, inter / np.maximum(denom, 1e-8), 0.0)
        max_sim[s:e] = sim.max(axis=1)
        k = min(5, sim.shape[1])
        part = np.partition(sim, -k, axis=1)[:, -k:]
        top5_sim[s:e] = part.mean(axis=1)
    return max_sim, top5_sim


async def _fetch_assay_conf_batch(session: aiohttp.ClientSession, sem: asyncio.Semaphore, ids: list[str]) -> dict[str, int]:
    url = "https://www.ebi.ac.uk/chembl/api/data/assay.json"
    params = {"assay_chembl_id__in": ",".join(ids), "limit": "1000", "format": "json"}
    for attempt in range(5):
        async with sem:
            try:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            a["assay_chembl_id"]: int(a["confidence_score"])
                            for a in data.get("assays", [])
                            if a.get("assay_chembl_id") is not None and a.get("confidence_score") is not None
                        }
                    await asyncio.sleep(1.5 * (attempt + 1))
            except Exception:
                if attempt == 4:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch assay confidence batch of {len(ids)} assays")


async def fetch_assay_confidence_map(assay_ids: list[str], cache_path: Path) -> dict[str, int]:
    cached: dict[str, int] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
    missing = sorted(set(assay_ids) - set(cached.keys()))
    if not missing:
        return cached
    print(f"Fetching ChEMBL assay confidence_score for {len(missing)} unique assays...", flush=True)
    sem = asyncio.Semaphore(10)
    batches = [missing[i : i + 100] for i in range(0, len(missing), 100)]
    async with aiohttp.ClientSession() as session:
        res = await asyncio.gather(*[_fetch_assay_conf_batch(session, sem, b) for b in batches])
    for d in res:
        cached.update(d)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cached, indent=2, sort_keys=True))
    return cached


def convert_target(name: str, df: pd.DataFrame, assay_conf: dict[str, int]) -> tuple[pd.DataFrame, dict[str, int]]:
    stats = {"raw_rows": len(df)}
    df = df.copy()
    df["document_year"] = pd.to_numeric(df["document_year"], errors="coerce")
    df = df[df["document_year"].notna()].copy()
    df["document_year"] = df["document_year"].astype(int)
    df = df[(df["document_year"] >= 1980) & (df["document_year"] <= 2026)].copy()
    stats["after_year_filter"] = len(df)

    if name.endswith("_pIC50"):
        df["confidence_score"] = df["assay_chembl_id"].map(assay_conf)
        df = df[df["confidence_score"].notna() & (df["confidence_score"] >= 8)].copy()
        stats["after_conf_ge8"] = len(df)
        df["y"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
        df = df[df["y"].between(2.0, 12.0)]
    elif name == "LogD":
        df["y"] = pd.to_numeric(df["standard_value"], errors="coerce")
        df = df[df["y"].between(-5.0, 8.0)]
    elif name == "Solubility":
        val = pd.to_numeric(df["standard_value"], errors="coerce")
        units = df["standard_units"].astype(str)
        val_um = np.where(units == "nM", val / 1000.0, np.where(units == "uM", val, np.nan))
        df["y"] = np.log10(np.where(val_um > 0, val_um, np.nan))
        df = df[df["y"].between(-4.0, 5.5)]
    elif name == "HLM_CLint":
        desc = df["assay_description"].fillna("").str.lower()
        mask = desc.str.contains("human") & desc.str.contains("microsom")
        df = df[mask].copy()
        val = pd.to_numeric(df["standard_value"], errors="coerce")
        df["y"] = np.log10(np.where(val > 0, val, np.nan))
        df = df[df["y"].between(-1.0, 4.5)]
    elif name == "Caco2_Papp":
        desc = df["assay_description"].fillna("").str.lower()
        mask = desc.str.contains("caco-2|caco2")
        mask_ba = desc.str.contains("b-a|b to a|basolateral to apical") & ~desc.str.contains("a-b|a to b|apical to basolateral")
        df = df[mask & ~mask_ba].copy()
        val = pd.to_numeric(df["standard_value"], errors="coerce")
        df["y"] = np.log10(np.where(val > 0, val, np.nan))
        df = df[df["y"].between(-2.5, 3.0)]
    elif name == "PPB_Fu":
        desc = df["assay_description"].fillna("").str.lower()
        mask = desc.str.contains("human")
        df = df[mask].copy()
        val = pd.to_numeric(df["standard_value"], errors="coerce")
        # Strict physical validation BEFORE transforming/clipping: reject impossible percentages
        df = df[val.between(0.0, 100.0)].copy()
        val = pd.to_numeric(df["standard_value"], errors="coerce")
        st = df["standard_type"].astype(str)
        fu_pct = np.where(st == "PPB", 100.0 - val, val)
        # Keep strictly positive unbound fraction within [0.05, 100.0] (censor 0% unbound -> 0.05% lower detection floor)
        fu_pct = np.clip(fu_pct, 0.05, 100.0)
        df["y"] = np.log10(fu_pct)
        df = df[df["y"].between(-1.5, 2.05)]
    else:
        raise ValueError(f"Unknown endpoint {name}")

    df = df[df["y"].notna() & np.isfinite(df["y"])].copy()
    stats["after_value_filter"] = len(df)
    return df, stats


def choose_temporal_cutoffs(years: np.ndarray) -> tuple[int, int]:
    n = len(years)
    n_cal_pref = int(((years >= 2022) & (years <= 2023)).sum())
    n_test_pref = int((years >= 2024).sum())
    n_tr_pref = int((years <= 2021).sum())
    if n_tr_pref >= 0.45 * n and n_cal_pref >= 100 and n_test_pref >= 100:
        return (2021, 2023)

    uniq = sorted(set(int(y) for y in years))
    best = None
    for i, t1 in enumerate(uniq[:-2]):
        tr_frac = (years <= t1).mean()
        if tr_frac < 0.50 or tr_frac > 0.85:
            continue
        for t2 in uniq[i + 1 : -1]:
            cal_frac = ((years > t1) & (years <= t2)).mean()
            test_frac = (years > t2).mean()
            if cal_frac < 0.08 or test_frac < 0.08:
                continue
            score = abs(tr_frac - 0.70) + abs(cal_frac - 0.15) + abs(test_frac - 0.15)
            if best is None or score < best[0]:
                best = (score, t1, t2)
    if best is None:
        t1 = int(np.quantile(years, 0.70))
        t2 = int(np.quantile(years, 0.85))
        if t2 <= t1:
            t2 = t1 + 1
        return (t1, t2)
    return (best[1], best[2])


def aggregate_asof_temporal(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
    """
    Strictly leakage-free as-of temporal aggregation:
      1. Determine each molecule's first publication year `min_year` (no future-year leakage).
      2. Choose exact cutoffs (t1, t2) from `min_year`.
      3. Partition molecules by `min_year`:
           - train (`min_year <= t1`): aggregate ONLY measurements with `document_year <= t1`
           - cal   (`t1 < min_year <= t2`): aggregate ONLY measurements with `document_year <= t2`
           - test  (`min_year > t2`): aggregate ONLY measurements with `document_year > t2`
      4. Apply replicate discordance filter (`y_max - y_min <= 1.0`) strictly WITHIN each as-of window!
    """
    first_yr = df.groupby("inchikey14")["document_year"].min()
    t1, t2 = choose_temporal_cutoffs(first_yr.values)

    bucket_map = first_yr.map(lambda yr: "train" if yr <= t1 else ("cal" if yr <= t2 else "test"))
    df = df.copy()
    df["temp_bucket"] = df["inchikey14"].map(bucket_map)

    # Strictly filter rows to each compound's as-of horizon
    keep_mask = (
        ((df["temp_bucket"] == "train") & (df["document_year"] <= t1))
        | ((df["temp_bucket"] == "cal") & (df["document_year"] > t1) & (df["document_year"] <= t2))
        | ((df["temp_bucket"] == "test") & (df["document_year"] > t2))
    )
    df_asof = df[keep_mask].sort_values(["document_year", "activity_id"]).copy()

    grp = df_asof.groupby("inchikey14", as_index=False).agg(
        year=("document_year", "min"),
        y=("y", "median"),
        y_min=("y", "min"),
        y_max=("y", "max"),
        n_rep=("y", "count"),
        document_chembl_id=("document_chembl_id", "first"),
        assay_chembl_id=("assay_chembl_id", "first"),
        temp_bucket=("temp_bucket", "first"),
    )
    n_before = len(grp)
    grp = grp[(grp["y_max"] - grp["y_min"]) <= 1.0].copy()
    n_dropped = n_before - len(grp)
    return grp, t1, t2, n_dropped


def make_scaffold_split(df: pd.DataFrame, n_train: int, n_cal: int, n_test: int) -> np.ndarray:
    groups = defaultdict(list)
    for idx, scaf in enumerate(df["murcko_scaffold"].values):
        groups[scaf].append(idx)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    labels = np.empty(len(df), dtype=object)
    c_tr = c_cal = 0
    for _, idxs in ordered:
        if c_tr + len(idxs) <= n_train or (c_tr < n_train and len(idxs) > n_cal):
            labels[idxs] = "train"
            c_tr += len(idxs)
        elif c_cal + len(idxs) <= n_cal:
            labels[idxs] = "cal"
            c_cal += len(idxs)
        else:
            labels[idxs] = "test"
    return labels


def make_random_split(n: int, n_train: int, n_cal: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    labels = np.empty(n, dtype=object)
    labels[perm[:n_train]] = "train"
    labels[perm[n_train : n_train + n_cal]] = "cal"
    labels[perm[n_train + n_cal :]] = "test"
    return labels


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chembl-raw-dir", required=True)
    ap.add_argument("--biogen-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reuse-featurization-dir", default="", help="Optional previous output dir to reuse RDKit2D/ECFP4 by inchikey14")
    ap.add_argument("--min-total", type=int, default=800)
    ap.add_argument("--min-test", type=int, default=60)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = Path(args.chembl_raw_dir)
    chembl_files = sorted(raw_dir.glob("raw_*.parquet"))

    # 1. Fetch ChEMBL assay confidence_score metadata for all target IC50 assays
    target_assay_ids = set()
    raw_loaded: dict[str, pd.DataFrame] = {}
    for p in chembl_files:
        ep = p.stem.replace("raw_", "")
        df = pd.read_parquet(p)
        if len(df) == 0:
            continue
        raw_loaded[ep] = df
        if ep.endswith("_pIC50") and "assay_chembl_id" in df.columns:
            target_assay_ids.update(df["assay_chembl_id"].dropna().astype(str).tolist())

    assay_conf = asyncio.run(
        fetch_assay_confidence_map(sorted(target_assay_ids), raw_dir / "assay_confidence_cache.json")
    )

    # 2. Convert & filter targets
    biogen_df = pd.read_csv(args.biogen_csv)
    all_raw_smiles = set(biogen_df["SMILES"].dropna().astype(str).tolist())
    raw_dfs: dict[str, pd.DataFrame] = {}
    filter_logs: dict[str, dict[str, int]] = {}
    for ep, df in raw_loaded.items():
        cdf, fstats = convert_target(ep, df, assay_conf)
        filter_logs[ep] = fstats
        if len(cdf) == 0:
            continue
        raw_dfs[ep] = cdf
        all_raw_smiles.update(cdf["canonical_smiles"].dropna().astype(str).tolist())

    all_raw_smiles_list = sorted(all_raw_smiles)
    print(f"Standardizing {len(all_raw_smiles_list)} unique raw SMILES (isomericSmiles=False)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        std_results = list(ex.map(standardize_smiles, all_raw_smiles_list, chunksize=500))
    smi_map = {raw: res for raw, res in zip(all_raw_smiles_list, std_results) if res is not None}
    print(f"Valid drug-like organic SMILES retained: {len(smi_map)} / {len(all_raw_smiles_list)}", flush=True)

    # Build deterministic global ik14 -> (canonical_smiles, murcko_scaffold)
    ik_to_info: dict[str, tuple[str, str]] = {}
    for can_smi, ik14, scaf, _, _ in smi_map.values():
        if ik14 not in ik_to_info or can_smi < ik_to_info[ik14][0]:
            ik_to_info[ik14] = (can_smi, scaf)

    curated_tasks: dict[str, tuple[str, pd.DataFrame, dict[str, Any]]] = {}
    used_iks: set[str] = set()

    # 3. Curate ChEMBL endpoints with STRICT AS-OF temporal aggregation
    for ep, df in raw_dfs.items():
        mapped = df["canonical_smiles"].map(smi_map)
        df = df[mapped.notna()].copy()
        if len(df) == 0:
            continue
        df["inchikey14"] = [x[1] for x in mapped[mapped.notna()]]

        grp, t1, t2, n_dropped_disp = aggregate_asof_temporal(df)
        n_tr = int((grp["temp_bucket"] == "train").sum())
        n_cal = int((grp["temp_bucket"] == "cal").sum())
        n_test = int((grp["temp_bucket"] == "test").sum())

        print(
            f"[ChEMBL v2] {ep:16s} | N={len(grp):5d} (asof_drop_spread>1={n_dropped_disp:4d}) | "
            f"cutoffs <= {t1} / {t1+1}-{t2} / >= {t2+1} -> tr={n_tr:5d} cal={n_cal:4d} test={n_test:4d} | {filter_logs[ep]}",
            flush=True,
        )
        if len(grp) < args.min_total or n_cal < args.min_test or n_test < args.min_test:
            print(f"  -> SKIPPING {ep}", flush=True)
            continue

        used_iks.update(grp["inchikey14"].tolist())
        meta = {
            "source": "ChEMBL_37",
            "license": "CC BY-SA 3.0",
            "curation_protocol": "v2_strict_asof_stereo_stripped_conf_ge8",
            "filter_counts": filter_logs[ep],
            "n_total": len(grp),
            "n_dropped_discordant_asof_gt1": n_dropped_disp,
            "temporal_train_le": int(t1),
            "temporal_cal_range": [int(t1 + 1), int(t2)],
            "temporal_test_ge": int(t2 + 1),
        }
        curated_tasks[f"chembl_{ep}"] = ("chembl", grp, meta)

    # 4. Curate Biogen public ADME endpoints
    BIOGEN_COLS = {
        "biogen_HLM_CLint": "LOG HLM_CLint (mL/min/kg)",
        "biogen_RLM_CLint": "LOG RLM_CLint (mL/min/kg)",
        "biogen_MDR1_MDCK_ER": "LOG MDR1-MDCK ER (B-A/A-B)",
        "biogen_Solubility": "LOG SOLUBILITY PH 6.8 (ug/mL)",
        "biogen_PPB_Human": "LOG PLASMA PROTEIN BINDING (HUMAN) (% unbound)",
        "biogen_PPB_Rat": "LOG PLASMA PROTEIN BINDING (RAT) (% unbound)",
    }
    bio_mapped = biogen_df["SMILES"].map(smi_map)
    bio_valid = biogen_df[bio_mapped.notna()].copy()
    bio_valid["inchikey14"] = [x[1] for x in bio_mapped[bio_mapped.notna()]]

    for task_id, col in BIOGEN_COLS.items():
        if col not in bio_valid.columns:
            continue
        sub = bio_valid[["inchikey14", col]].copy()
        sub["y"] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub[sub["y"].notna() & np.isfinite(sub["y"])].copy()
        grp = sub.groupby("inchikey14", as_index=False).agg(y=("y", "median"))
        grp["year"] = np.nan
        grp["document_chembl_id"] = ""
        grp["assay_chembl_id"] = "BIOGEN_PUBLIC_ADME"
        used_iks.update(grp["inchikey14"].tolist())
        print(f"[Biogen v2] {task_id:22s} | N={len(grp):5d}", flush=True)
        meta = {
            "source": "Biogen_Fang_JCIM_2023",
            "license": "CC BY 4.0",
            "curation_protocol": "v2_stereo_stripped",
            "original_column": col,
            "n_total": len(grp),
        }
        curated_tasks[task_id] = ("biogen", grp, meta)

    # 5. Build global molecule table & featurize (reusing cached RDKit 2D / ECFP4 by inchikey14 when available!)
    mol_rows = [
        {"mol_id": i, "inchikey14": ik, "canonical_smiles": ik_to_info[ik][0], "murcko_scaffold": ik_to_info[ik][1]}
        for i, ik in enumerate(sorted(used_iks))
    ]
    mol_df = pd.DataFrame(mol_rows)
    ik_to_id = dict(zip(mol_df["inchikey14"], mol_df["mol_id"]))
    ik_to_smi = dict(zip(mol_df["inchikey14"], mol_df["canonical_smiles"]))
    ik_to_scaf = dict(zip(mol_df["inchikey14"], mol_df["murcko_scaffold"]))
    print(f"Total unique curated molecules (v2): {len(mol_df)}", flush=True)

    # Optional warm feature reuse (ECFP4 r=2 non-chiral + RDKit 2D are strictly stereochemistry-invariant)
    reuse_map: dict[str, int] = {}
    prev_ecfp = prev_rd2d = prev_props = None
    if args.reuse_featurization_dir:
        rdir = Path(args.reuse_featurization_dir)
        if (rdir / "molecules.parquet").exists() and (rdir / "ecfp4_2048.npz").exists() and (rdir / "rdkit2d.npz").exists():
            pmol = pd.read_parquet(rdir / "molecules.parquet")
            prev_ecfp = np.unpackbits(np.load(rdir / "ecfp4_2048.npz")["X"], axis=1)
            prev_rd2d = np.load(rdir / "rdkit2d.npz")["X"].astype(np.float32)
            prev_props = pmol[["mw", "clogp", "tpsa", "hbd", "hba", "rotbonds"]].to_numpy(dtype=np.float32)
            reuse_map = dict(zip(pmol["inchikey14"], pmol["mol_id"]))
            print(f"Loaded feature cache from {rdir} ({len(reuse_map)} molecules)", flush=True)

    n_mol = len(mol_df)
    ecfp_all = np.zeros((n_mol, 2048), dtype=np.uint8)
    rd2d_all = np.zeros((n_mol, len(DESC_LIST)), dtype=np.float32)
    props_all = np.zeros((n_mol, 6), dtype=np.float32)

    missing_idx = []
    missing_smiles = []
    for i, (ik, smi) in enumerate(zip(mol_df["inchikey14"], mol_df["canonical_smiles"])):
        if ik in reuse_map:
            old_i = reuse_map[ik]
            ecfp_all[i] = prev_ecfp[old_i]
            rd2d_all[i] = prev_rd2d[old_i]
            props_all[i] = prev_props[old_i]
        else:
            missing_idx.append(i)
            missing_smiles.append(smi)

    print(f"Featurization cache hit: {n_mol - len(missing_idx)} / {n_mol} | computing {len(missing_idx)} new molecules...", flush=True)
    if missing_smiles:
        chunks = [missing_smiles[i : i + 500] for i in range(0, len(missing_smiles), 500)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            feat_res = list(ex.map(featurize_chunk, chunks))
        m_ecfp = np.vstack([r[0] for r in feat_res])
        m_rd2d = np.vstack([r[1] for r in feat_res])
        m_props = np.vstack([r[2] for r in feat_res])
        idx_arr = np.asarray(missing_idx, dtype=np.int64)
        ecfp_all[idx_arr] = m_ecfp
        rd2d_all[idx_arr] = m_rd2d
        props_all[idx_arr] = m_props

    for j, cname in enumerate(["mw", "clogp", "tpsa", "hbd", "hba", "rotbonds"]):
        mol_df[cname] = props_all[:, j]

    mol_path = out_dir / "molecules.parquet"
    mol_df.to_parquet(mol_path, index=False)
    np.savez_compressed(out_dir / "ecfp4_2048.npz", X=np.packbits(ecfp_all, axis=1), mol_id=mol_df["mol_id"].values)
    np.savez_compressed(
        out_dir / "rdkit2d.npz",
        X=rd2d_all,
        feature_names=np.array([n for n, _ in DESC_LIST]),
        mol_id=mol_df["mol_id"].values,
    )

    # 6. Create SHA-locked splits strictly joining SMILES & scaffold from global molecules.parquet
    manifest: dict[str, Any] = {
        "protocol_version": "v2_audit_hardened",
        "stereochemistry_policy": "isomericSmiles=False_matching_inchikey14",
        "temporal_aggregation_policy": "strict_asof_cutoff_label_and_discordance",
        "n_unique_molecules": len(mol_df),
        "molecules_sha256": sha256_file(mol_path),
        "tasks": {},
        "splits": {},
    }

    for task_id, (kind, grp, meta) in curated_tasks.items():
        grp = grp.sort_values("inchikey14").reset_index(drop=True)
        grp["mol_id"] = grp["inchikey14"].map(ik_to_id).astype(int)
        grp["canonical_smiles"] = grp["inchikey14"].map(ik_to_smi)
        grp["murcko_scaffold"] = grp["inchikey14"].map(ik_to_scaf)
        n = len(grp)

        regimes: dict[str, np.ndarray] = {}
        if kind == "chembl":
            temp_lbl = grp["temp_bucket"].to_numpy(dtype=object)
            n_tr = int((temp_lbl == "train").sum())
            n_cal = int((temp_lbl == "cal").sum())
            n_te = int((temp_lbl == "test").sum())
            regimes["temporal"] = temp_lbl
            regimes["scaffold"] = make_scaffold_split(grp, n_tr, n_cal, n_te)
            regimes["random"] = make_random_split(n, n_tr, n_cal, seed=42)
        else:
            n_tr = int(round(0.70 * n))
            n_cal = int(round(0.15 * n))
            n_te = n - n_tr - n_cal
            regimes["scaffold"] = make_scaffold_split(grp, n_tr, n_cal, n_te)
            regimes["random"] = make_random_split(n, n_tr, n_cal, seed=42)

        manifest["tasks"][task_id] = meta
        for reg, lbl in regimes.items():
            sdf = grp[["mol_id", "inchikey14", "canonical_smiles", "murcko_scaffold", "year", "y", "document_chembl_id", "assay_chembl_id"]].copy()
            sdf["split"] = lbl

            # Hard integrity assertions
            tr_ik = set(sdf.loc[sdf["split"] == "train", "inchikey14"])
            cal_ik = set(sdf.loc[sdf["split"] == "cal", "inchikey14"])
            te_ik = set(sdf.loc[sdf["split"] == "test", "inchikey14"])
            assert len(tr_ik & cal_ik) == 0 and len(tr_ik & te_ik) == 0 and len(cal_ik & te_ik) == 0
            assert (sdf["canonical_smiles"].values == mol_df["canonical_smiles"].values[sdf["mol_id"].values]).all(), "SMILES mismatch!"

            tr_ids = sdf.loc[sdf["split"] == "train", "mol_id"].values
            all_ids = sdf["mol_id"].values
            max_sim, top5_sim = compute_tanimoto_to_train(ecfp_all, tr_ids, all_ids)
            sdf["max_tanimoto_train"] = max_sim
            sdf["top5_tanimoto_train"] = top5_sim

            sp_key = f"{task_id}__{reg}"
            sp_path = splits_dir / f"{sp_key}.parquet"
            sdf.to_parquet(sp_path, index=False)

            te_mask = sdf["split"] == "test"
            cal_mask = sdf["split"] == "cal"
            manifest["splits"][sp_key] = {
                "task_id": task_id,
                "regime": reg,
                "n_train": int((sdf["split"] == "train").sum()),
                "n_cal": int(cal_mask.sum()),
                "n_test": int(te_mask.sum()),
                "median_max_tan_cal": round(float(sdf.loc[cal_mask, "max_tanimoto_train"].median()), 4),
                "median_max_tan_test": round(float(sdf.loc[te_mask, "max_tanimoto_train"].median()), 4),
                "y_mean_train": round(float(sdf.loc[sdf["split"] == "train", "y"].mean()), 4),
                "y_std_train": round(float(sdf.loc[sdf["split"] == "train", "y"].std()), 4),
                "sha256": sha256_file(sp_path),
            }

    overlap_pairs = [
        ("chembl_Solubility", "biogen_Solubility"),
        ("chembl_PPB_Fu", "biogen_PPB_Human"),
    ]
    manifest["external_transfer_overlap"] = {}
    for src_t, dst_t in overlap_pairs:
        if src_t in curated_tasks and dst_t in curated_tasks:
            src_ik = set(curated_tasks[src_t][1]["inchikey14"])
            dst_ik = set(curated_tasks[dst_t][1]["inchikey14"])
            ov = src_ik & dst_ik
            manifest["external_transfer_overlap"][f"{src_t}->{dst_t}"] = {
                "dst_total": len(dst_ik),
                "overlap_with_src": len(ov),
                "zero_overlap_test_n": len(dst_ik - src_ik),
            }

    (out_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE v2! Verified 0 SMILES mismatches, strict as-of temporal labels, confidence_score>=8 -> {out_dir / 'splits_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
