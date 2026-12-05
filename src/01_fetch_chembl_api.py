#!/usr/bin/env python3
"""
Fast, reproducible async fetcher for curated assay-consistent ADME-Tox cohorts
directly from the official ChEMBL REST API (ChEMBL 37, CC BY-SA 3.0).

Fetches exact `standard_relation='='`, valid (`data_validity_comment__isnull=true`),
timestamped (`document_year__isnull=false`) single-endpoint datasets in ~1-2 minutes.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any
import aiohttp
import pandas as pd

BASE_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

# Strict single-assay-type queries (avoiding mixed IC50/Ki noise trap, Landrum & Riniker JCIM 2024)
ENDPOINTS: dict[str, dict[str, Any]] = {
    "hERG_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL240",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "CYP3A4_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL340",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "CYP2D6_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL289",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "CYP2C9_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL3397",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "CYP1A2_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL3356",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "CYP2C19_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL3622",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "ABCB1_Pgp_pIC50": {
        "params": {
            "target_chembl_id": "CHEMBL4302",
            "standard_type": "IC50",
            "standard_relation": "=",
            "pchembl_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "pchembl_value",
        "kind": "target_pic50",
    },
    "LogD": {
        "params": {
            "standard_type__in": "LogD,LogD7.4",
            "standard_relation": "=",
            "standard_value__isnull": "false",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "standard_value",
        "kind": "logd",
    },
    "Solubility": {
        "params": {
            "standard_type": "Solubility",
            "standard_relation": "=",
            "standard_units__in": "nM,uM",
            "standard_value__gt": "0",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "standard_value",
        "kind": "solubility_nm_um",
    },
    "HLM_CLint": {
        "params": {
            "standard_type": "CL",
            "assay_type": "A",
            "standard_relation": "=",
            "standard_units": "uL.min-1.mg-1",
            "standard_value__gt": "0",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "standard_value",
        "kind": "hlm_clint",
    },
    "Caco2_Papp": {
        "params": {
            "standard_type": "Papp",
            "assay_type": "A",
            "standard_relation": "=",
            "standard_units": "10^-6 cm/s",
            "standard_value__gt": "0",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "standard_value",
        "kind": "caco2_papp",
    },
    "PPB_Fu": {
        "params": {
            "standard_type__in": "PPB,Fu",
            "assay_type": "A",
            "standard_relation": "=",
            "standard_units": "%",
            "standard_value__gt": "0",
            "data_validity_comment__isnull": "true",
            "document_year__isnull": "false",
        },
        "target_col": "standard_value",
        "kind": "ppb_pct",
    },
}

KEEP_FIELDS = [
    "activity_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "document_chembl_id",
    "document_year",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "target_chembl_id",
    "target_organism",
]


async def fetch_page(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    params: dict[str, Any],
    offset: int,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    q = dict(params)
    q["limit"] = str(limit)
    q["offset"] = str(offset)
    q["format"] = "json"
    for attempt in range(6):
        async with sem:
            try:
                async with session.get(BASE_URL, params=q, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        acts = data.get("activities", [])
                        return [{k: a.get(k) for k in KEEP_FIELDS} for a in acts]
                    if resp.status in (429, 500, 502, 503, 504):
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")
            except Exception as e:
                if attempt == 5:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


async def fetch_endpoint(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    name: str,
    cfg: dict[str, Any],
    out_dir: Path,
    max_rows: int = 60000,
) -> dict[str, Any]:
    out_path = out_dir / f"raw_{name}.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[CACHED] {name}: {len(df)} rows")
        return {"endpoint": name, "rows": len(df), "cached": True}

    t0 = time.time()
    q0 = dict(cfg["params"])
    q0["limit"] = "1"
    q0["offset"] = "0"
    q0["format"] = "json"
    async with session.get(BASE_URL, params=q0, timeout=aiohttp.ClientTimeout(total=60)) as resp:
        resp.raise_for_status()
        meta = (await resp.json())["page_meta"]
        total = int(meta["total_count"])

    fetch_total = min(total, max_rows)
    offsets = list(range(0, fetch_total, 1000))
    print(f"[FETCH] {name}: total={total} (fetching {len(offsets)} pages)...", flush=True)

    tasks = [fetch_page(session, sem, cfg["params"], off, 1000) for off in offsets]
    pages = await asyncio.gather(*tasks)
    rows = [r for p in pages for r in p]
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    dt = time.time() - t0
    yr = pd.to_numeric(df["document_year"], errors="coerce") if len(df) else pd.Series(dtype=float)
    print(
        f"[DONE]  {name:16s}: {len(df):6d} rows in {dt:5.1f}s | "
        f"yr<=21:{int((yr<=2021).sum()):5d} 22-23:{int(((yr>=2022)&(yr<=2023)).sum()):4d} >=24:{int((yr>=2024).sum()):4d} (max={yr.max()})",
        flush=True,
    )
    return {"endpoint": name, "total_api": total, "rows": len(df), "sec": round(dt, 1)}


async def main_async(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency + 4)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Check ChEMBL version first
        async with session.get("https://www.ebi.ac.uk/chembl/api/data/status.json") as r:
            status = await r.json()
        print("ChEMBL API Status:", json.dumps(status), flush=True)
        (out_dir / "chembl_api_status.json").write_text(json.dumps(status, indent=2))

        selected = args.endpoints.split(",") if args.endpoints else list(ENDPOINTS.keys())
        summaries = []
        for name in selected:
            res = await fetch_endpoint(session, sem, name, ENDPOINTS[name], out_dir, args.max_rows)
            summaries.append(res)
        (out_dir / "fetch_summary.json").write_text(json.dumps(summaries, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-rows", type=int, default=60000)
    ap.add_argument("--endpoints", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
