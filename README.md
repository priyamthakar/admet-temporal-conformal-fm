# Model Ranking Stability and Conformal Uncertainty Calibration under Time-Split Evaluation for ADMET Prediction

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](./LICENSE)
[![Data License: CC BY-SA 3.0 / CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY--SA_3.0_%2F_CC_BY_4.0-green.svg)](./DATA_LICENSE.md)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging_Face-Archive_2.34GB-yellow.svg)](https://huggingface.co/datasets/priyamthakar55/admet-temporal-conformal-fm)
[![Tag](https://img.shields.io/badge/Release-v1.0.0-informational.svg)](https://github.com/priyamthakar/admet-temporal-conformal-fm/releases/tag/v1.0.0)

**Target Journal:** *Journal of Chemical Information and Modeling (JCIM)*  
**Full Data, Cached Embeddings, & Predictions Archive (`~2.34 GB`, `1,207` SHA-256 verified files):** https://huggingface.co/datasets/priyamthakar55/admet-temporal-conformal-fm

This repository contains the complete reproducibility codebase (`src/01`–`src/14`), locked split manifest (`47` splits across `59,360` standardized molecules), compact summary & multiplicity JSON/CSVs, all **5** machine-readable Supporting Information tables (`table_S1`–`table_S4`), all **24** publication and SI figures (`fig0`, `toc_graphic`, `graphical_abstract_biorender*`, `fig1`–`fig4`, `figS1`–`figS3`), standalone unit tests (`tests/test_release.py`), manuscript & Supporting Information drafts, BioRender build guide, and Reviewer #2 / SciSlop + ReviewCraft audit trails.

---

## Quick Verification (Works Standalone Right After `git clone`)

```bash
# 1. Verify all 59 repository-shipped SHA-256 digests against outputs/REPRODUCIBILITY_DIGEST.json
python verify_release.py

# 2. Run the standalone pytest verification suite (conformal math, split hygiene, SI invariants, citations)
pytest tests/test_release.py -v
```

### Download & Verify Complete `2.34 GB` Hugging Face Archive (`1,207` SHA-256 Digests)

```bash
# Downloads molecules.parquet, 47 split parquets, 4 frozen FM caches, 311 FT caches,
# 781 five-seed prediction parquets, and per-run CSVs from Hugging Face Datasets
python scripts/download_hf_artifacts.py --verify

# Re-run the full programmatic manuscript, SI, citation, link, and table auditor
python src/14_audit_manuscript_numbers.py
```

---

## Headline Verified Findings

- **Benchmark Scale:** **59,360** unique stereo-stripped organic molecules, **72,786** strictly as-of **ChEMBL 37** measurements (`11` endpoints × `3` matched-size splits = `33`), **11,312** **Biogen** internal ADME measurements (`6` endpoints × `2` splits = `12`), **2** zero-overlap ChEMBL-to-Biogen external transfers (`Solubility` `n = 2,150`, `PPB Human` `n = 183`), and **781** five-seed configurations (**3,905** fits) across **7** model families (`LightGBM`, `CatBoost`, `Chemprop v2`, `ChemBERTa-2`, `MoLFormer-XL`, `Uni-Mol2 84M`, `MiniMol`) and **4** recipes (`Frozen MLP`, `Frozen + RDKit Fusion`, `LoRA`, `Full Fine-Tuning`).
- **Leaderboard Collapse Across Time (`11` ChEMBL 37 Endpoints, 5-Seed Ensemble RMSE):**
  - `Random → Bemis–Murcko Scaffold`: mean Kendall $\bar{\tau} = +0.616$ (`95% CI [+0.532, +0.688]`, `45.5%` top-1 retention).
  - `Random → Strict Temporal`: $\bar{\tau} = +0.074$ (`[-0.059, +0.207]`, **`9.1%`** top-1 retention, `21.2%` top-3 overlap); persists when excluding `CYP2C19` & `CYP2D6` ($\bar{\tau} = +0.152$).
  - `LoRA` gains **`-5.65` ranks** under temporal drift ($p = 0.00098$, family Holm $p = 0.0068$, 9-endpoint sensitivity $p = 0.0039$), whereas `ECFP4+RDKit` GBDTs drop **`+4.50` ranks** (`0/11` wins) and `Frozen MLP` drops **`+3.61` ranks**.
- **Deployment-Stratified Conformal Prediction (`pred_std_normalized`, Nominal `90%`):**
  - **Inductive `Standard Split`** (`2022–2023` calibration): `90.16%` marginal coverage (`90.35%` OOD tertile), tightest finite width (`3.63 SD`), lowest paired Winkler score (`4.129` unweighted / `4.145` pooled; outperforms `Embedding-Mahalanobis` across all 4 frozen FMs, $p = 0.00098\text{–}0.0244$), `2.42%` mean $|\text{cov}_e - 90\%|$.
  - **Inductive `Embedding-Mahalanobis`:** Beats `Tanimoto-Mondrian` on Winkler score across all 4 frozen FM spaces ($p = 0.0029\text{–}0.0244$, Holm $p \le 0.0371$), with paired frozen representations (`last_hidden_state`) matching fine-tuned (`hidden_states[-2]` / graph latent) embeddings across `52` runs ($p = 0.57\text{–}0.70$).
  - **Transductive `Density-Ratio`:** Suffers weight degeneracy under temporal shift (`ESS = 70.4–84.9`, `37.3%–69.9%` pooled clipped weights, `5.57%` unweighted / `2.12%` mol-pooled unbounded intervals, `4.453` Winkler).
  - **Sequential `Document-Batched ACI` ($\gamma=0.05$):** Halves per-endpoint drift $|\text{cov}_e - 90\%|$ to **`1.10%`** (Holm $p = 0.00195$) at `3.73 SD` finite width (`Online ACI`: `0.21%`).

---

## Key Files

- **Manuscript Draft & Supporting Info:** [`work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`](./work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md) · [`SUPPORTING_INFORMATION.md`](./work/jcim_manuscript/SUPPORTING_INFORMATION.md)
- **Audit Trails:** [`AUDIT_REPORT_MANUSCRIPT_V1.md`](./work/jcim_manuscript/AUDIT_REPORT_MANUSCRIPT_V1.md) · [`AUDIT_RESOLUTION_MATRIX.md`](./work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md) · [`work/jcim_manuscript/scislop_audit/`](./work/jcim_manuscript/scislop_audit/)
- **Pipeline Scripts (`src/01`–`src/14`):** [`src/`](./src/)
- **Supporting Tables (`S1`–`S4`) & Figures:** [`outputs/si/`](./outputs/si/) · [`outputs/figures/`](./outputs/figures/) · [`docs/BIORENDER_BUILD_GUIDE.md`](./docs/BIORENDER_BUILD_GUIDE.md)
- **Licenses & Provenance:** [`LICENSE`](./LICENSE) · [`DATA_LICENSE.md`](./DATA_LICENSE.md) · [`LICENSE_AND_DATA_CHECKLIST.md`](./LICENSE_AND_DATA_CHECKLIST.md) · [`outputs/REPRODUCIBILITY_DIGEST.json`](./outputs/REPRODUCIBILITY_DIGEST.json)

---

## Licensing

- **Code & Scripts (`src/`, `verify_release.py`, `scripts/`, `tests/`):** `MIT` License ([`LICENSE`](./LICENSE)).
- **Derived Datasets:** ChEMBL 37 derivatives under `CC BY-SA 3.0`; Biogen ADME derivatives under `CC BY 4.0` ([`DATA_LICENSE.md`](./DATA_LICENSE.md)).
