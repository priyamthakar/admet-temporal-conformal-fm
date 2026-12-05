# Supporting Information

**Model Ranking Stability and Conformal Uncertainty Calibration under Time-Split Evaluation for ADMET Prediction**

*Journal of Chemical Information and Modeling (JCIM)*  
Priyam Thakar

---

## S1. Data Curation, Unit Conversion, and Endpoint Filtering

All curated datasets, split definitions, and nearest-neighbor ECFP4 Tanimoto shift summaries are provided in machine-readable form in [table_S1_dataset_provenance.csv](../../outputs/si/table_S1_dataset_provenance.csv) (`48` rows: `33` ChEMBL 37 splits across `11` endpoints, `12` Biogen internal splits across `6` endpoints, `2` zero-overlap external transfer tasks, and `1` explicitly logged excluded endpoint). Key curation safeguards:

1. **Structural Standardization & Deduplication:** SMILES were neutralized/desalted and canonicalized using RDKit with `isomericSmiles=False`, deduplicating stereoisomers/salts by 14-character connectivity InChIKey (`InChIKey-14`). Compounds outside MW `75–1000 Da`, `<3` heavy atoms, or lacking carbon (`<1` C) were excluded, resulting in **59,360** unique standardized organic molecules across all public and external splits.
2. **Assay Consistency & Strict As-Of Temporal Integrity:** ChEMBL 37 (`2026-05-01`, `CC BY-SA 3.0`) functional potency endpoints (`ABCB1_Pgp_pIC50`, `CYP1A2_pIC50`, `CYP2C19_pIC50`, `CYP2C9_pIC50`, `CYP2D6_pIC50`, `CYP3A4_pIC50`, `hERG_pIC50`) filter to assays with ChEMBL `confidence_score >= 8` and curated `pchembl_value` in `[2.0, 12.0]`; `LogD` unifies `LogD` and `LogD7.4` (`[-5.0, 8.0]`); `Caco2_Papp` filters `caco-2`/`caco2` records excluding pure basolateral-to-apical (`B-A`) efflux assays (`[-2.5, 3.0]`); `PPB_Fu` restricts to human assays with raw percentages in `[0, 100]` prior to $f_u\% = 100 - \mathrm{PPB}\%$ conversion and clipping to `[0.05, 100.0]`; and `Solubility` standardizes $\mathrm{nM}/\mu\mathrm{M}$ values in $\log_{10} S_{\mu\mathrm{M}}$ (`[-4.0, 5.5]`). Under `aggregate_asof_temporal`, each molecule is bucketed strictly by earliest publication year (`min_year`), median activity is aggregated solely within that bucket's time horizon, and replicates whose within-horizon span exceeds `1.0` log unit (`y_max - y_min > 1.0`) are dropped (`n_dropped_discordant_asof_gt1`).
3. **Pre-Registered Inclusion Gate:** Endpoints required $N_{\text{total}} \ge 800$ and $n_{\text{test}} \ge 60$ strict temporal held-out molecules. `chembl_HLM_CLint` failed this gate and was excluded before training or conformal analysis.
4. **Matched-Size Splitting:** For each retained ChEMBL endpoint, `Random` and `Bemis–Murcko Scaffold` splits preserve identical `(n_train, n_cal, n_test)` sample counts (`table_S1_dataset_provenance.csv`).
5. **External Zero-Overlap Harmonization:** Biogen solubility ($\log_{10} S_{\mu\mathrm{g/mL}}$) was harmonized to ChEMBL $\log_{10} S_{\mu\mathrm{M}}$ via $y_{\mu\mathrm{M}} = y_{\mu\mathrm{g/mL}} + 3 - \log_{10}(\mathrm{MW})$, removing `22` ChEMBL-overlapping `InChIKey-14` molecules (`n_test = 2,150`). Biogen human plasma protein binding (`PPB_Human`) removed `11` compounds overlapping ChEMBL `train+cal` (`n_test = 183`), with sensitivity auditing the single remaining compound (`RZVAJINKPMORJF`) appearing in ChEMBL `2024–2025` (`n = 182`, Section S4).

---

## S2. Model Architectures, Hyperparameters, and Per-Endpoint Results

Full model hyperparameter specifications across all **18** `(model_family, recipe)` tracks are provided in [table_S2_model_matrix_and_hparams.csv](../../outputs/si/table_S2_model_matrix_and_hparams.csv), and complete five-seed mean ± ensemble performance metrics (`RMSE`, `MAE`, $R^2$, Spearman $\rho$, Pearson $r$) across all **781** model-endpoint-regime runs (`3,905` individual fits) are provided in [table_S3_full_per_endpoint_metrics.csv](../../outputs/si/table_S3_full_per_endpoint_metrics.csv) (`0` NaNs in `rmse` and `r2_oos`). Key architectural and optimization details:
- **Classical GBDTs (`ecfp_rdkit`, 2,264 features):** `LightGBM` (`n_estimators<=2000`, `lr=0.03`, `num_leaves=31`, `colsample_bytree=0.4`, `subsample=0.8`, `subsample_freq=1`, `min_child_samples=20`, `reg_alpha=0.1`, `reg_lambda=1.0`, `max_bin=63`, `early_stop=60`, aligned identically between internal script `04` and external transfer script `09`) and `CatBoost` (`iterations<=2000`, `lr=0.04`, `depth=6`, `l2_leaf_reg=3.0`, `border_count=128`, `early_stop=80`), over 2,048-bit Morgan fingerprints (`radius=2`) + **216** standardized RDKit 2D physicochemical descriptors (containing 516 raw non-finite entries in `rdkit2d.npz` imputed via training-fold median in `standardize_features_fit_transform`, which also clips standardized covariates/embeddings to `[-10, 10]` SDs). Note also that internal `chembl_PPB_Fu` floors unbound fraction at `0.05%` (`log10(0.05) = -1.301`, reached by 100/3,827 compounds), whereas external Biogen `PPB_Human` is uncensored (`min = -1.593`, 2 test rows `< -1.301`).
- **2D Graph D-MPNN (`Chemprop v2.2.4`):** 2D message-passing D-MPNN (`dmpnn`, `hidden=300`, `~0.5M` params) and RDKit-concatenated D-MPNN (`dmpnn_rdkit`, `hidden=300+216`, `~0.6M` params; seed-0 `ft_embeddings` store the `300d` predictor latent vector via `model.predictor.encode(fingerprint, -1)`), `Adam + NoamLR` (2-epoch warmup), `max_epochs=50`, `batch_size=128`, `patience=10` on `cal`.
- **1D SMILES Transformers (`ChemBERTa-2`, checkpoint `DeepChem/ChemBERTa-77M-MTR`, `3.28M` backbone without pooler, `384d`; `MoLFormer-XL`, checkpoint `ibm/MoLFormer-XL-both-10pct`, `44.4M` backbone, `768d`):** Frozen embeddings (`03_extract_embeddings.py`) mean-pool `last_hidden_state`, whereas fine-tuned `ft_embeddings` (`06_run_fm_finetune.py`) mean-pool the penultimate layer (`hidden_states[-2]`). Evaluated with frozen LayerNorm-GELU MLP probes (`frozen_mlp`, `[512, 256]`, dropout `0.25`/`0.125`, `AdamW` `lr=1e-3`, `max_epochs=80`, `patience=12`), LightGBM fused over concatenated frozen embeddings + 216 RDKit descriptors (`frozen_fusion_lgbm`, `600d`/`984d`), LoRA (`lora`, $r=16, \alpha=32$, `max_epochs=30`, `patience=5`, `bs=64`), and Full Fine-Tuning (`full_ft`, backbone `3e-5`/`2e-5`, head `3e-4`, `max_epochs=20`, `patience=5`, `bs=64`, 10% warmup + cosine decay).
- **Pretrained 2D/3D Graph FMs (`MiniMol` ~10M backbone `512d` [`0.40M` MLP head]; `Uni-Mol2 84M` `768d`):** `MiniMol` is evaluated in frozen regimes (`frozen_mlp`, `frozen_fusion_lgbm` `728d`). `Uni-Mol2 84M` is evaluated across all `47/47` splits in frozen regimes and fine-tuned (`lora` $r=16, \alpha=32$ on `linear_q/k/v/o`, `lr=3e-4`, `max_epochs=25`; `full_ft` backbone `5e-5`, head `3e-4`, `max_epochs=20`; both using constant-LR `AdamW` without warmup/cosine decay, `patience=5`, `--batch-size 64` CLI override vs script default `32` with `MAX_BATCH_PAIRS = 32 * 64^2` micro-batch accumulation) across 4 complete ChEMBL triplets (`ABCB1_Pgp`, `Caco2_Papp`, `CYP1A2`, `CYP2C19`) plus Biogen `HLM_CLint` (`random`, `scaffold`) and `MDR1_MDCK_ER` (`random` `lora`), totaling `29` fine-tuned runs (`15` `lora` / `75` fits; `14` `full_ft` / `70` fits; `311` seed-0 FT embedding caches across all FT models). On external transfer (`09_external_biogen_transfer.py`), neural early-stopping `train_val` uses a random 15% validation split within ChEMBL $\le 2021$ `train`. On temporal ACI ordering, `02_curate_and_split.py` assigns each `InChIKey-14` its earliest-year `document_chembl_id` inside a temporal bucket while `08_conformal_and_analysis.py` orders document batches chronologically by latest year observed within each batch.

---

## S3. Out-of-Sample $R^2_{\mathrm{OOS}}$ Analysis and Nine-Endpoint Sensitivity Check

### Table S3b. Temporal Test $R^2$ and $R^2_{\mathrm{OOS}}$ Summary Across 11 ChEMBL 37 Endpoints

Standard test $R^2$ evaluates error relative to the oracle test mean $\bar{y}_{\text{test}}$, whereas deployable $R^2_{\mathrm{OOS}}$ evaluates error relative to the historical training mean $\bar{y}_{\text{train}}$ (full table at [table_S3b_temporal_r2_decomposition.csv](../../outputs/si/table_S3b_temporal_r2_decomposition.csv)).

| Endpoint | $n_{\text{train}} / n_{\text{test}}$ | $\Delta\mu$ ($\bar{y}_{\text{test}} - \bar{y}_{\text{train}}$) | $\mathrm{SD}_{\text{test}}/\mathrm{SD}_{\text{train}}$ | Best Model (Ensemble RMSE) | Best RMSE (vs $\bar{y}_{\text{train}}$ RMSE) | Best $R^2$ | Best $R^2_{\mathrm{OOS}}$ | Best $\rho$ / Med. $\rho$ | Mechanism Class |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `chembl_ABCB1_Pgp_pIC50` | 763 / 218 | +0.537 | 0.898 | `chemberta2__frozen_mlp` | 0.9318 (1.0549) | -0.0531 | **+0.2197** | +0.375 / +0.304 | **A:** Marginal shift |
| `chembl_CYP1A2_pIC50` | 1174 / 143 | -0.021 | 0.966 | `minimol__frozen_mlp` | 0.8027 (0.9202) | +0.2387 | **+0.2391** | +0.478 / +0.277 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_CYP2C19_pIC50` | 1239 / 134 | -0.272 | 0.797 | `chemberta2__lora` | 0.6221 (0.6252) | -0.2223 | +0.0098 | -0.182 / **-0.190** | **B:** Counter-screen shift |
| `chembl_CYP2C9_pIC50` | 2358 / 157 | -0.140 | 0.834 | `chemprop_v2__dmpnn` | 0.6184 (0.6245) | -0.0322 | **+0.0195** | +0.265 / +0.162 | **A:** Marginal shift |
| `chembl_CYP2D6_pIC50` | 2416 / 132 | -0.390 | 0.835 | `minimol__frozen_fusion_lgbm` | 0.7124 (0.7817) | -0.1055 | +0.1696 | -0.056 / **-0.136** | **B:** Counter-screen shift |
| `chembl_CYP3A4_pIC50` | 4476 / 265 | -0.065 | 0.801 | `chemberta2__lora` | 0.6460 (0.6884) | +0.1113 | **+0.1193** | +0.327 / +0.281 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_Caco2_Papp` | 947 / 527 | +0.091 | 1.028 | `molformer_xl__full_ft` | 0.7346 (0.8596) | +0.2613 | **+0.2696** | +0.516 / +0.447 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_LogD` | 19725 / 2246 | +0.287 | 0.809 | `minimol__frozen_fusion_lgbm` | 0.8085 (1.2744) | +0.5760 | **+0.5975** | +0.771 / +0.688 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_PPB_Fu` | 3161 / 291 | -0.029 | 1.141 | `molformer_xl__full_ft` | 0.7124 (0.8971) | +0.3688 | **+0.3694** | +0.609 / +0.547 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_Solubility` | 14865 / 2170 | +0.060 | 0.801 | `minimol__frozen_fusion_lgbm` | 0.7205 (0.7737) | +0.1275 | **+0.1328** | +0.481 / +0.375 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |
| `chembl_hERG_pIC50` | 7837 / 489 | -0.232 | 0.725 | `minimol__frozen_mlp` | 0.6438 (0.6868) | +0.0083 | **+0.1212** | +0.381 / +0.279 | Positive $R^2$ & $R^2_{\mathrm{OOS}}$ |

### Nine-Endpoint Sensitivity Results (Excluding `CYP2C19` and `CYP2D6`)

From `reviewer2_supplemental_checks.json`:
- **Leaderboard Stability (`Random → Scaffold` / `Random → Temporal` / `Scaffold → Temporal`):** Mean $\bar{\tau}$ on all matched models = **`+0.6301`** `[0.5382, 0.7197]` / **`+0.1521`** `[0.0513, 0.2687]` / **`+0.1830`** `[0.0795, 0.2775]`; fixed-16 roster $\bar{\tau}$ = `+0.6241` / `+0.1519` / `+0.1722`; top-1 retention = `44.4%` (`4/9`) / `11.1%` (`1/9`) / `22.2%` (`2/9`).
- **Recipe Brittleness (`Random → Temporal`, $n=9$):** `lora` $\Delta\text{rank} = -5.09$ (`[-6.35, -3.78]`, $p = 0.0039$, `+12.5%` RMSE), `dmpnn` $-3.56$ (`[-7.78, +0.34]`, $p = 0.1406$), `full_ft` $-2.26$ (`[-4.04, -0.24]`, $p = 0.0547$), `frozen_fusion_lgbm` $-0.81$ (`[-2.19, +0.64]`, $p = 0.3047$), `frozen_mlp` $+2.94$ (`[+2.00, +4.25]`, $p = 0.0039$), `ecfp_rdkit` $+4.11$ (`[+2.06, +6.11]`, $p = 0.0117$, `+35.0%` RMSE), `dmpnn_rdkit` $+4.44$ (`[+1.67, +7.11]`, $p = 0.0430$).

---

## S4. Model-Set, Seed-Level, and External Overlap Sensitivity Analyses

1. **Uni-Mol2 Roster Invariance (`roster_sensitivity_unimol2.json`):** Restricting all `11` ChEMBL endpoints to the uniform `16`-model matrix yields `Random → Temporal` $\bar{\tau} = 0.0742$ (matching `0.0736` overall); within the `4` complete Uni-Mol2 triplets (`ABCB1_Pgp`, `Caco2_Papp`, `CYP1A2`, `CYP2C19`), comparing the fixed-16 roster against the expanded-18 roster produces $\bar{\tau} = 0.0542$ vs `0.0523`.
2. **Individual-Seed vs Five-Seed Ensemble Stability (`leaderboard_inversion.csv`):** Using single-seed mean RMSE (`seed_mean_rmse`) yields the same structural contrast between `Random → Scaffold` ($\bar{\tau} = 0.6496$, $\bar{\rho} = 0.8023$) and `Random → Temporal` ($\bar{\tau} = 0.1654$, $\bar{\rho} = 0.2438$, `18.2%` top-1) or `Scaffold → Temporal` ($\bar{\tau} = 0.2706$, $\bar{\rho} = 0.3820$, `9.1%` top-1).
3. **Biogen `PPB_Human` 2024–2025 Overlap Sensitivity (`ppb_external_overlap_sensitivity.json`):** Removing all `11` ChEMBL `train+cal` overlapping `InChIKey-14` structures produces the primary `n = 183` test set. Excluding the single molecule (`RZVAJINKPMORJF`) appearing in ChEMBL `2024–2025` temporal test (`n = 182`) shifts every model's RMSE by $\le 0.00488$ and $|\Delta R^2| \le 0.00664$ while preserving identical top-3 ordering (`chemberta2__lora`, `minimol__frozen_fusion_lgbm`, `chemberta2__full_ft`).

---

## S5. Multiple-Testing Adjustments Across All 23 Primary Hypothesis Tests

Table S5 documents every pre-specified primary Wilcoxon signed-rank test ($n = 11$ ChEMBL endpoints, 4,000-replicate bootstrap 95% CI, `reviewer2_supplemental_checks.json`), reporting within-family Holm–Bonferroni (`p_holm_family`), within-family BH (`q_bh_family`), 23-test global Holm–Bonferroni (`p_holm_global`), and 23-test global BH FDR (`q_bh_global`).

| Family | Hypothesis | Estimate | 95% Bootstrap CI | Raw $p$ | Family Holm $p$ | Family BH $q$ | Global Holm $p$ | Global BH $q$ |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **A** | `dmpnn` rank $\Delta$ (`Rand→Temp`) | -5.091 | `[-8.909, -1.364]` | 0.03320 | 0.09961 | 0.04648 | 0.29004 | 0.04773 |
| **A** | `dmpnn_rdkit` rank $\Delta$ (`Rand→Temp`) | +3.364 | `[+0.727, +6.182]` | 0.09863 | 0.19727 | 0.11507 | 0.49316 | 0.11940 |
| **A** | `ecfp_rdkit` rank $\Delta$ (`Rand→Temp`) | +4.500 | `[+2.682, +6.136]` | 0.00293 | **0.01465** | 0.00684 | 0.04980 | **0.00842** |
| **A** | `frozen_fusion_lgbm` rank $\Delta$ (`Rand→Temp`) | -0.295 | `[-1.659, +1.069]` | 0.81445 | 0.81445 | 0.81445 | 1.00000 | 0.81445 |
| **A** | `frozen_mlp` rank $\Delta$ (`Rand→Temp`) | +3.614 | `[+2.364, +5.023]` | 0.00098 | **0.00684** | 0.00342 | 0.02246 | **0.00449** |
| **A** | `full_ft` rank $\Delta$ (`Rand→Temp`) | -2.803 | `[-4.439, -1.015]` | 0.01367 | 0.05469 | 0.02393 | 0.17773 | **0.02859** |
| **A** | `lora` rank $\Delta$ (`Rand→Temp`) | -5.652 | `[-6.909, -4.363]` | 0.00098 | **0.00684** | 0.00342 | 0.02246 | **0.00449** |
| **B1** | Mahalanobis(`chemberta2`) vs Mondrian Winkler | -0.1107 | `[-0.1994, -0.0225]` | 0.02441 | **0.03711** | 0.02441 | 0.26855 | **0.04011** |
| **B1** | Mahalanobis(`molformer_xl`) vs Mondrian Winkler | -0.1465 | `[-0.2585, -0.0529]` | 0.00977 | **0.02930** | 0.01953 | 0.14648 | **0.02246** |
| **B1** | Mahalanobis(`minimol`) vs Mondrian Winkler | -0.1653 | `[-0.2420, -0.0923]` | 0.00293 | **0.01172** | 0.01172 | 0.04980 | **0.00842** |
| **B1** | Mahalanobis(`unimol2`) vs Mondrian Winkler | -0.1441 | `[-0.2369, -0.0463]` | 0.01855 | **0.03711** | 0.02441 | 0.22266 | **0.03556** |
| **B2** | Mahalanobis(`chemberta2`) vs Mondrian worst gap | -0.0213 | `[-0.0377, -0.0063]` | 0.02441 | 0.07324 | 0.04199 | 0.26855 | **0.04011** |
| **B2** | Mahalanobis(`molformer_xl`) vs Mondrian worst gap | -0.0236 | `[-0.0499, +0.0019]` | 0.03223 | 0.07324 | 0.04199 | 0.29004 | **0.04773** |
| **B2** | Mahalanobis(`minimol`) vs Mondrian worst gap | -0.0184 | `[-0.0362, -0.0005]` | 0.04199 | 0.07324 | 0.04199 | 0.29395 | 0.05681 |
| **B2** | Mahalanobis(`unimol2`) vs Mondrian worst gap | -0.0398 | `[-0.0748, -0.0123]` | 0.00977 | **0.03906** | 0.03906 | 0.14648 | **0.02246** |
| **B3** | Mahalanobis(`chemberta2`) vs Standard worst gap | -0.0125 | `[-0.0185, -0.0065]` | 0.00098 | **0.00391** | 0.00391 | 0.02246 | **0.00449** |
| **B3** | Mahalanobis(`molformer_xl`) vs Standard worst gap | -0.0059 | `[-0.0138, +0.0014]` | 0.06738 | 0.13477 | 0.08984 | 0.40430 | 0.08610 |
| **B3** | Mahalanobis(`minimol`) vs Standard worst gap | -0.0027 | `[-0.0060, +0.0007]` | 0.23242 | 0.23242 | 0.23242 | 0.92969 | 0.26729 |
| **B3** | Mahalanobis(`unimol2`) vs Standard worst gap | -0.0188 | `[-0.0320, -0.0078]` | 0.00195 | **0.00586** | 0.00391 | 0.03516 | **0.00749** |
| **B4** | `online_aci_batched` vs Standard $\lvert\text{cov}_e-0.90\rvert$ | -0.0132 | `[-0.0173, -0.0095]` | 0.00098 | **0.00195** | 0.00098 | 0.02246 | **0.00449** |
| **B4** | `online_aci` vs Standard $\lvert\text{cov}_e-0.90\rvert$ | -0.0221 | `[-0.0286, -0.0157]` | 0.00098 | **0.00195** | 0.00098 | 0.02246 | **0.00449** |
| **B5** | Mahalanobis FT vs Frozen OOD coverage (`n=52`) | +0.0023 | `[-0.0046, +0.0093]` | 0.57031 | 1.00000 | 0.70020 | 1.00000 | 0.62463 |
| **B5** | Density-Ratio FT vs Frozen OOD coverage (`n=52`) | +0.0110 | `[-0.0096, +0.0332]` | 0.70020 | 1.00000 | 0.70020 | 1.00000 | 0.73202 |

---

## S6. Conformal Prediction Tables and Supporting Figures S1–S3

Full conformal breakdowns across both nonconformity scores (`pred_std_normalized`, `absolute`), both target regimes (`temporal`, `external`), all individual embedding spaces (`ecfp_rdkit_pca`, `frozen:*`, `fine_tuned:*`), all adaptive step sizes $\gamma \in \{0.02, 0.05, 0.10\}$, effective sample sizes (`mean_ess`), and weight clipping rates are given in [table_S4_conformal_deployment_stratified.csv](../../outputs/si/table_S4_conformal_deployment_stratified.csv) (`116` rows, `0` NaNs in `mean_abs_endpoint_cov_err`).

![Supporting Figure S1](../../outputs/figures/figS1_per_endpoint_coverage_caterpillar.png)
**Figure S1.** Per-endpoint strict temporal conformal coverage caterpillar and endpoint calibration error (`pred_std_normalized`, nominal 90% target). (A) Endpoint-by-endpoint coverage trajectories across all 11 ChEMBL 37 targets for 5 wrappers (`emb_density_ratio_weighted` is omitted from Panel A for readability and summarized in Panel B, where its `mean_abs_err` is `2.43%`), illustrating that chronological `Standard Split` (`85.9%–93.7%`) and `Tanimoto-Mondrian` (`82.7%–93.6%`) exhibit multi-point per-target variance despite ~90% average coverage. (B) Mean absolute endpoint calibration error $|\text{cov}_e - 90\%|$ across all 6 wrappers with 95% endpoint bootstrap CIs, confirming highly significant reductions for `Batched ACI` (`1.10%`, raw Wilcoxon $p = 0.00098$) and `Online ACI` (`0.21%`, $p = 0.00098$).

![Supporting Figure S2](../../outputs/figures/figS2_absolute_score_abstention.png)
**Figure S2.** Unnormalized `absolute` residual abstention and score-regime contrast (`11` ChEMBL endpoints, five-seed ensemble predictions). (A–B) Retaining compounds by ascending conformal interval width using `score = absolute` removes selective ranking signal under strict temporal drift (`Standard Split` constant at `100.0%`; adaptive/localized wrappers `99.0%–104.2%`). (C) Direct comparison across all 6 conformal wrappers confirming that epistemic ensemble uncertainty (`pred_std`) supplies essentially all practical error reduction across `Random`, `Scaffold`, and `Strict Temporal` splits.

![Supporting Figure S3](../../outputs/figures/figS3_biogen_internal_random_vs_scaffold.png)
**Figure S3.** Biogen internal ADME `Random` vs `Scaffold` benchmark (`6` Fang et al. *JCIM* 2023 endpoints). (A) Family-mean five-seed ensemble RMSE and Kendall rank correlation $\tau = 0.24\text{–}0.71$ showing robust `MiniMol` performance on larger `HLM_CLint`, `RLM_CLint`, `MDR1_MDCK_ER`, and `Solubility` splits. (B) Non-sequential conformal coverage and interval width on Biogen `Scaffold` splits (`pred_std_normalized`).
