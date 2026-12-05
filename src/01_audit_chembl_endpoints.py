#!/usr/bin/env python3
"""
Audit ChEMBL 37 SQLite for high-volume, assay-consistent continuous ADME-Tox endpoints
with strong publication-year temporal coverage (Train <= 2021, Cal 2022-2023, Test >= 2024).
"""
import argparse
import json
import sqlite3
from pathlib import Path
import pandas as pd


TARGET_QUERIES = {
    "hERG_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL240'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "CYP3A4_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL340'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "CYP2D6_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL289'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "CYP2C9_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL3397'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "CYP1A2_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL3356'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "CYP2C19_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL3622'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "ABCB1_Pgp_IC50": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.pchembl_value, act.standard_type, act.standard_relation,
               a.assay_type, a.confidence_score, d.year, a.chembl_id AS assay_chembl_id
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE td.chembl_id = 'CHEMBL4302'
          AND act.standard_type = 'IC50'
          AND act.standard_relation = '='
          AND act.pchembl_value IS NOT NULL
          AND a.confidence_score >= 8
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "LogD": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.standard_type, act.standard_relation, a.assay_type, d.year,
               a.chembl_id AS assay_chembl_id, a.description
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE act.standard_type IN ('LogD', 'LogD7.4')
          AND act.standard_relation = '='
          AND act.standard_value IS NOT NULL
          AND act.standard_value BETWEEN -6 AND 10
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "Solubility_uM": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.standard_type, act.standard_relation, a.assay_type, d.year,
               a.chembl_id AS assay_chembl_id, a.description
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE act.standard_type = 'Solubility'
          AND act.standard_relation = '='
          AND act.standard_units IN ('nM', 'uM', 'ug.mL-1')
          AND act.standard_value > 0
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "HLM_CLint": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.standard_type, act.standard_relation, a.assay_type, d.year,
               a.chembl_id AS assay_chembl_id, a.description
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE act.standard_type = 'CL'
          AND act.standard_relation = '='
          AND act.standard_units IN ('uL.min-1.mg-1', 'mL.min-1.g-1', 'mL.min-1.kg-1')
          AND act.standard_value > 0
          AND a.assay_type = 'A'
          AND (LOWER(a.description) LIKE '%human liver microsom%' OR LOWER(a.description) LIKE '%hlm%')
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "Caco2_Papp": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.standard_type, act.standard_relation, a.assay_type, d.year,
               a.chembl_id AS assay_chembl_id, a.description
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE act.standard_type = 'Papp'
          AND act.standard_relation = '='
          AND act.standard_units IN ('10^-6 cm/s', 'cm/s', 'nm/s')
          AND act.standard_value > 0
          AND a.assay_type = 'A'
          AND LOWER(a.description) LIKE '%caco-2%'
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
    "PPB_Pct": """
        SELECT md.molregno, cs.canonical_smiles, act.standard_value, act.standard_units,
               act.standard_type, act.standard_relation, a.assay_type, d.year,
               a.chembl_id AS assay_chembl_id, a.description
        FROM activities act
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN docs d ON act.doc_id = d.doc_id
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        JOIN compound_structures cs ON md.molregno = cs.molregno
        WHERE act.standard_type IN ('PPB', 'Fu', 'fup')
          AND act.standard_relation = '='
          AND act.standard_units = '%'
          AND act.standard_value > 0 AND act.standard_value <= 100
          AND a.assay_type = 'A'
          AND LOWER(a.description) LIKE '%human%'
          AND d.year IS NOT NULL
          AND act.data_validity_comment IS NULL
    """,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    summary = []
    for name, q in TARGET_QUERIES.items():
        df = pd.read_sql_query(q, conn)
        n_rows = len(df)
        if n_rows == 0:
            summary.append({"endpoint": name, "rows": 0})
            continue
        first_yr = df.groupby("molregno")["year"].min()
        n_mol = len(first_yr)
        n_le2020 = int((first_yr <= 2020).sum())
        n_le2021 = int((first_yr <= 2021).sum())
        n_2021_2022 = int(((first_yr >= 2021) & (first_yr <= 2022)).sum())
        n_2022_2023 = int(((first_yr >= 2022) & (first_yr <= 2023)).sum())
        n_ge2023 = int((first_yr >= 2023).sum())
        n_ge2024 = int((first_yr >= 2024).sum())
        units = df["standard_units"].value_counts().head(5).to_dict()
        yr_max = int(first_yr.max())
        yr_min = int(first_yr.min())
        rec = {
            "endpoint": name,
            "rows": n_rows,
            "unique_molregno": n_mol,
            "yr_min": yr_min,
            "yr_max": yr_max,
            "le2020": n_le2020,
            "le2021": n_le2021,
            "2022_2023": n_2022_2023,
            "ge2023": n_ge2023,
            "ge2024": n_ge2024,
            "units_top5": units,
        }
        summary.append(rec)
        print(f"{name:16s} | rows={n_rows:6d} mols={n_mol:6d} | <=21:{n_le2021:5d} 22-23:{n_2022_2023:4d} >=24:{n_ge2024:4d} (max_yr={yr_max}) | units={units}")

    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"Saved audit to {args.out}")


if __name__ == "__main__":
    main()
