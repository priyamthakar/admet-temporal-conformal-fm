# Data, Pretrained Model, and Software Licensing

This release enforces strict attribution and license separation across all code, datasets, and upstream model dependencies.

## 1. Project Code and Documentation
- **Scope:** Pipeline scripts (`src/`), verification and download utilities (`verify_release.py`, `scripts/download_hf_artifacts.py`), unit tests (`tests/`), and documentation.
- **License:** **MIT License** (see [`LICENSE`](./LICENSE)).

## 2. Curated Datasets and Derived Artifacts

| Dataset Source | Upstream Attribution | Upstream License | Scope & Derived Artifacts |
|---|---|---|---|
| **ChEMBL 37** (`release 2026-05-01`) | Zdrazil et al., *Nucleic Acids Res.* **2024**, *52*, D1180–D1192 | **CC BY-SA 3.0** | `11` endpoints × `3` matched-size splits (`33` split parquets), derived embeddings, five-seed predictions, and derived ChEMBL summary/conformal tables. Redistributed under **CC BY-SA 3.0**. |
| **Biogen Public ADME** | Fang et al., *J. Chem. Inf. Model.* **2023**, *63*, 3263–3274 (`molecularinformatics/Computational-ADME`, `ADME_public_set_3521.csv`) | **CC BY 4.0** | `6` internal endpoints × `2` splits (`12` split parquets) + `2` zero-overlap external transfer test sets (`Solubility`, `PPB_Human`). Redistributed under **CC BY 4.0**. |

## 3. Upstream Pretrained Foundation Models and Software Dependencies

| Dependency | Checkpoint / Version Used | License | Scope |
|---|---|---|---|
| **RDKit** | `rdkit` | **BSD-3-Clause** | Standardization (`isomericSmiles=False`), ECFP4 (2,048-bit), 216 RDKit 2D descriptors, Bemis–Murcko scaffolds |
| **LightGBM** | `lightgbm` | **MIT** | Tabular `ecfp_rdkit` and hybrid `frozen_fusion_lgbm` models |
| **CatBoost** | `catboost` | **Apache-2.0** | Tabular `ecfp_rdkit` (`border_count=128`) models |
| **Chemprop v2** | `chemprop==2.2.4` | **MIT** | `dmpnn` and `dmpnn_rdkit` graph neural networks + seed-0 `300d` latents |
| **ChemBERTa-2** | `DeepChem/ChemBERTa-77M-MTR` | **MIT** | `3.28M` 1D SMILES Transformer (`384d`; frozen, fusion, LoRA, Full FT) |
| **MoLFormer-XL** | `ibm/MoLFormer-XL-both-10pct` | **Apache-2.0** | `44.4M` 1D SMILES Transformer (`768d`; frozen, fusion, LoRA, Full FT) |
| **MiniMol** | `graphcore-research/minimol` (`graphium==2.4.7`) | **MIT** | `~10M` 2D graph foundation model (`512d`; frozen MLP + fusion only) |
| **Uni-Mol2 84M** | `unimol_tools==0.1.6` | **MIT** | `84M` 3D conformer Transformer (`768d`; full 47/47 frozen; pre-registered 29-run FT subset) |
| **Scientific Python Stack** | `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `torch`, `transformers`, `peft` | BSD / MIT / Apache-2.0 / BSD-3-Clause | Conformal calibration, Wilcoxon/bootstrap statistics, and visualization |
