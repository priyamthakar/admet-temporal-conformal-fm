# Project 2: Novelty Gate & Verified License Checklist

**Status:** **ALL PRE-EXECUTION & LICENSE CHECKS PASSED (Updated 2026-12-06 IST)**

---

## 1. Mandatory Pre-Execution Novelty Gate (COMPLETED 2026-12-02)
Full audit documented in [NOVELTY_GATE_2026-12-02.md](./NOVELTY_GATE_2026-12-02.md):
- [x] `10.1021/acs.jctc.5c02081` (*JCTC* 2026 — Li et al.) — verified no matched-size `Random → Scaffold → Strict Temporal` adaptation-recipe inversion matrix or shift-aware conformal recovery.
- [x] `10.1186/s13321-026-01217-2` (*J. Cheminform.* 2026 — Zhao, Hou, Hsieh et al.) — verified no paired Kendall $\tau$ leaderboard-inversion audit on assay-consistent ChEMBL 37 splits and no Embedding-Mahalanobis / Document-Batched ACI vs. Tanimoto-Mondrian comparison.
- [x] `arXiv:2611.09373` (Nov 2026 — Fredsgaard, Andersen, Schmidt) — verified restricted to legacy TDC-22 with no publication-year temporal cohorts, ChEMBL harmonization, FM adaptation comparison, or shift-aware/online conformal wrappers.

---

## 2. Public Datasets & Verified Licenses

| Dataset | Source & Exact Version Used | License | Execution & Redistribution Status |
|---|---|---|---|
| **ChEMBL 37** | EBI ChEMBL REST API (`release 2026-05-01`) | **CC BY-SA 3.0** | **USED (`11` temporal endpoints × `3` regimes = `33` splits).** Enforced `confidence_score >= 8`, strict as-of temporal aggregation, stereo-stripped `inchikey14` deduplication, and unit/type harmonization (`LogD`/`LogD7.4`; `PPB`/`Fu`). Derived splits redistributed under `CC BY-SA 3.0`. |
| **Biogen Public ADME** (Fang et al., *JCIM* 2023) | `molecularinformatics/Computational-ADME` (`ADME_public_set_3521.csv`) | **CC BY 4.0** | **USED (`6` internal endpoints × `2` regimes = `12` splits + `2` zero-overlap external transfer splits).** Verified zero `inchikey14` overlap with ChEMBL `train+cal` (`n = 2,150` Solubility, `n = 183` PPB Human; `n = 182` sensitivity verified). Derived splits redistributed under `CC BY 4.0`. |
| **OpenADMET / Polaris ADME** | Polaris Hub (`polarishub.io`) | Varies per dataset | **NOT USED** (excluded to keep licensing & curation strictly uniform). |
| **TDC ADMET** | `tdcommons.ai` | Mixed | **NOT USED** (explicitly avoided per novelty gate). |

---

## 3. Executed Model Weights & Software Packages (All Verified Permissive Open-Source)

| Model / Tool | Exact Checkpoint / Version Used | License | Scope Executed |
|---|---|---|---|
| **Chemprop v2** | `chemprop==2.2.4` (`chemprop/chemprop`) | **MIT** | `dmpnn` & `dmpnn_rdkit` (`47/47` splits × 5 seeds + seed-0 embeddings) |
| **LightGBM** | PyPI (`lightgbm`) | **MIT** | `ecfp_rdkit` & `frozen_fusion_lgbm` (`47/47` splits × 5 seeds) |
| **CatBoost** | PyPI (`catboost`, `border_count=128`) | **Apache-2.0** | `ecfp_rdkit` (`47/47` splits × 5 seeds) |
| **RDKit** | PyPI (`rdkit`) | **BSD-3-Clause** | Standardization, ECFP4 (2048-bit), 216 RDKit 2D descriptors, Murcko scaffolds |
| **ChemBERTa-2** | Hugging Face `DeepChem/ChemBERTa-77M-MTR` | **MIT** | `frozen_mlp`, `frozen_fusion_lgbm`, `lora`, `full_ft` (`47/47` splits × 5 seeds) |
| **MoLFormer-XL** | Hugging Face `ibm/MoLFormer-XL-both-10pct` | **Apache-2.0** | `frozen_mlp`, `frozen_fusion_lgbm`, `lora`, `full_ft` (`47/47` splits × 5 seeds) |
| **Uni-Mol2 84M** | `unimol_tools==0.1.6` (`deepmodeling/Uni-Mol`, `84M`) | **MIT** | `frozen_mlp` & `frozen_fusion_lgbm` (`47/47`); `lora` & `full_ft` (`4/11` ChEMBL triplets + Biogen HLM/MDR1 = `29` runs) |
| **MiniMol** | Hugging Face `graphcore-research/minimol` (`graphium==2.4.7`) | **MIT** | Frozen regimes only (`frozen_mlp`, `frozen_fusion_lgbm`, `47/47` splits × 5 seeds) |
| **Conformal / ACI Suite** | Native implementation in `src/08_conformal_and_analysis.py` (SciPy / scikit-learn) | **MIT** (project code) | Exact finite-sample split, Tanimoto-Mondrian, Embedding-Mahalanobis, cross-fitted Density-Ratio, Document-Batched & Immediate Online ACI *(MAPIE not required)* |

## 4. Published Public Archive Compliance

- **Public GitHub Repository & Release (`v1.0.0`):** [`priyamthakar/admet-temporal-conformal-fm`](https://github.com/priyamthakar/admet-temporal-conformal-fm/releases/tag/v1.0.0) — published under **MIT** license (`59/59` standalone release SHA-256 digests verified with `verify_release.py` and `pytest tests/test_release.py`).
- **Public Hugging Face Dataset Archive:** [`priyamthakar55/admet-temporal-conformal-fm`](https://huggingface.co/datasets/priyamthakar55/admet-temporal-conformal-fm) (`private=False`, `1,976` remote files) — contains all `1,207` SHA-256-tracked research artifacts under their respective source-compatible licenses (**MIT** for code/model derivatives, **CC BY-SA 3.0** for ChEMBL 37-derived assay subsets, and **CC BY 4.0** for Biogen / Fang et al. (*JCIM* 2023) external validation splits).
- **Private Workspace Backup:** `priyamthakar55/jcim-p2-admet-temporal-conformal` (`private=True`) synchronized separately from the clean public release.
