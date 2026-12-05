# Manuscript Revision Change Log (`CHANGES.md`)

**Baseline:** `work/jcim_manuscript/scislop_audit/ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md`  
**Revised:** `work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`  
**Supporting Information:** `work/jcim_manuscript/SUPPORTING_INFORMATION.md` (verified clean: 0 em dashes, 0 local paths, 0 broken cross-references; no edits required)

Every accepted edit below records exact original and revised text, location, targeted SciSlop/ReviewCraft diagnostic, and supporting evidence source. All reported numerical results, units, denominators, CIs, p-values, and references `[1]–[26]` are preserved verbatim.

---

### CHG-01 — Abstract: Verb Diversity and Participial Tightening
- **Location:** `Abstract` (baseline line 19 -> revised line 19)
- **Diagnostics Targeted:** `RF-DIAG-PARTICIPIAL_CLAUSE_CLUSTER` (`RC-04`), `R10` verb concentration (`reveals`, `RC-09`)
- **Support Source:** Baseline Abstract; `outputs/analysis/statistical_tests.json`; `outputs/si/table_S3b_temporal_r2_decomposition.csv`; `outputs/si/table_S4_conformal_deployment_stratified.csv`
- **Original:**
  > Evaluating **781** training configurations (**3,905** individual fits across 5 random seeds) spanning **7** model families (`LightGBM`, `CatBoost`, `Chemprop v2`, `ChemBERTa-2`, `MoLFormer-XL`, `Uni-Mol2 84M`, and `MiniMol`) and **4** adaptation recipes reveals severe benchmark inversion across the chemical-shift ladder. ... Decomposing negative temporal $R^2$ using historical-mean out-of-sample $R^2_{\mathrm{OOS}}$ separates marginal target shifts (`ABCB1_Pgp`, `CYP2C9`) from counter-screen concept drift (`CYP2C19`, `CYP2D6`) ... Jointly benchmarking **6** conformal calibration strategies stratified by deployment assumptions demonstrates that chronological post-train (`2022–2023`) calibration ...
- **Revised:**
  > Across **781** training configurations (**3,905** individual fits across 5 random seeds) that span **7** model families (`LightGBM`, `CatBoost`, `Chemprop v2`, `ChemBERTa-2`, `MoLFormer-XL`, `Uni-Mol2 84M`, and `MiniMol`) and **4** adaptation recipes, benchmark rankings undergo severe inversion across the chemical-shift ladder. ... Historical-mean out-of-sample $R^2_{\mathrm{OOS}}$ decomposition separates marginal target shifts (`ABCB1_Pgp`, `CYP2C9`) from counter-screen concept drift (`CYP2C19`, `CYP2D6`) ... A deployment-stratified comparison of **6** conformal calibration strategies demonstrates that chronological post-train (`2022–2023`) calibration ...

---

### CHG-02 — Section 1 (Introduction): Argument Graph Reordering, Citation Positioning, and Scheme 1 Placement
- **Location:** `Section 1. Introduction` (baseline lines 25–35 -> revised lines 25–36)
- **Diagnostics Targeted:** SciSlop #3 Argument Graph (`SS-09`), SciSlop #4 Citation Isolation (`SS-10`), SciSlop #5 Scheme 1 Caption Exposition (`SS-11`), `RF-STYLE-REPEATED_TRANSITION` (`moreover`, `notably`, `RC-03`), `RF-DIAG-PARTICIPIAL_CLAUSE_CLUSTER` (`RC-04`), `RF-DIAG-LOW_LINKING_OPENERS` (`RC-05`)
- **Support Source:** Existing baseline Introduction citations `[1]–[23]`; visual inspection of `outputs/figures/fig0_study_design_and_conformal_regimes.png`
- **Original:**
  > In routine cheminformatics benchmarking, Bemis–Murcko scaffold splitting [1, 2] has served as the default surrogate for prospective generalization when public benchmarks lack timestamps [3, 4] (notably, while Fang et al. [4] evaluated proprietary time splits internally, their publicly released Biogen ADME collection omits timestamps). Moreover, retrospective evaluations by Sheridan [1], Landrum and Riniker [3], and Morger et al. [5] demonstrated that scaffold partitioning often leaves structurally related subseries shared across folds or creates artificial clustering that poorly mimics chronological project evolution.
  >
  > Recent large-scale benchmarks have begun scrutinizing molecular representation learning under stronger distribution shifts. Li et al. [6] systematically surveyed and benchmarked deep learning architectures across property prediction tasks in the foundation model era, highlighting sensitivity to representation inductive bias and fine-tuning capacity. Zhao et al. [7] revisited ADMET prediction reliability under real-world challenges against classical and foundation baselines, while Fredsgaard et al. [8] audited what calibrated uncertainty quantification methods can resolve across 22 Therapeutic Data Commons (TDC) ADMET datasets. Despite these advances, two critical questions remain unresolved in a unified, leak-free experimental design:
  >
  > 1. **Does the Chemical Foundation Model Leaderboard Survive Strict Prospective Time?** Comparing random and Bemis–Murcko scaffold splits of unequal sample size or mixing disparate literature assays confounds chemical novelty with dataset scale and inter-laboratory assay heterogeneity [3]. Moreover, whether parameter-efficient fine-tuning (`LoRA` [9]), full end-to-end fine-tuning, frozen neural probes, or hybrid descriptor fusion react differently as a benchmark escalates from `Random → Scaffold → Strict Publication-Year Temporal` has not been quantified via paired, size-matched hypothesis tests alongside formal out-of-sample variance decomposition ($R^2_{\mathrm{OOS}}$).
  > 2. **Which Conformal Uncertainty Wrappers Hold Under Deployment-Realistic Shift Without Unreported Transductive Leakage?** Standard split conformal prediction guarantees finite-sample marginal coverage ($1 - \alpha$) under data exchangeability [10–12], an assumption violated when medicinal chemistry teams advance into new scaffolds and assay potency regimes. Weighted conformal prediction via likelihood ratios [13], non-exchangeable calibration [14], localized similarity stratification (Mondrian), and online Adaptive Conformal Inference (ACI) [15] each promise robustness under shift, yet published ADMET uncertainty comparisons frequently blur **inductive** methods (...), **transductive** methods (...), and **sequential feedback** methods (...). Furthermore, it remains untested whether expensive task-specific fine-tuning yields better geometry for distance-based or density-ratio conformal calibration than frozen pretrained FM embeddings.
  >
  > [Scheme 1 placed before study-design paragraph, with prose narration caption]
  >
  > To answer both questions rigorously, we construct an assay-consistent, strictly as-of benchmark anchored on ChEMBL 37 [16] and the public Biogen discovery ADMET dataset of Fang et al. [4] (**Scheme 1**). By matching exact train/calibration/test sample sizes ...
- **Revised:**
  > In routine cheminformatics benchmarking, Bemis–Murcko scaffold splitting [1, 2] has served as the default surrogate for prospective generalization whenever public datasets lack timestamps [3, 4], even though Fang et al. [4] evaluated proprietary time splits internally before releasing a timestamp-free public Biogen ADME collection. However, retrospective audits by Sheridan [1], Landrum and Riniker [3], and Morger et al. [5] showed that scaffold partitioning often leaves structurally related subseries shared across folds or creates artificial cluster boundaries that fail to replicate chronological project progression, while combining heterogeneous literature assays confounds chemical novelty with inter-laboratory measurement noise [3].
  >
  > To probe molecular representation learning under stronger distribution shifts, recent benchmarks have expanded architectural and uncertainty coverage. Specifically, Li et al. [6] surveyed and benchmarked deep-learning architectures across molecular property prediction tasks and documented sensitivity to representation inductive bias and fine-tuning capacity, whereas Zhao et al. [7] evaluated ADMET foundation models against classical baselines under real-world challenges and Fredsgaard et al. [8] audited calibrated uncertainty quantification across 22 Therapeutic Data Commons (TDC) ADMET datasets. Yet these evaluation lines remain separate, leaving two operational constraints unresolved in a unified, leak-free experimental design.
  >
  > First, unequal sample counts across split regimes and mixed literature assays [3] confound structural novelty in Bemis–Murcko evaluations [1, 2, 5]. In addition, although foundation-model benchmarks [6, 7] show strong sensitivity to adaptation capacity, no paired, size-matched study has combined out-of-sample variance decomposition ($R^2_{\mathrm{OOS}}$) with formal hypothesis testing to establish whether parameter-efficient low-rank adaptation (`LoRA` [9]), full end-to-end fine-tuning, frozen neural probes, or hybrid descriptor fusion diverge as evaluation escalates from `Random` to `Bemis–Murcko Scaffold` to `Strict Publication-Year Temporal` splits. Consequently, whether the chemical foundation model leaderboard survives strict prospective time remains an open empirical question.
  >
  > Second, standard split conformal prediction guarantees finite-sample marginal coverage ($1 - \alpha$) only under data exchangeability [10–12], an assumption broken during scaffold evolution that static TDC uncertainty audits [8] do not test along chronological timelines. Although likelihood-ratio covariate-shift weighting [13], non-exchangeable calibration [14], localized similarity stratification (Mondrian), and online Adaptive Conformal Inference (ACI) [15] each address distribution shift, ADMET uncertainty comparisons routinely blur **inductive** methods (historical training and calibration molecules only), **transductive** methods (full unlabeled prospective test batch required), and **sequential feedback** methods (ground-truth labels arriving in batches or immediately). Separately, whether task-specific fine-tuning yields better geometry for distance-based or density-ratio conformal calibration than frozen pretrained FM embeddings has not been established in paired experiments.
  >
  > To resolve both gaps without temporal leakage or regime confounding, we construct an assay-consistent, strictly as-of benchmark that pairs ChEMBL 37 [16] with the public Biogen discovery ADME dataset of Fang et al. [4] (**Scheme 1**). Within each ChEMBL endpoint, we match exact `(n_train, n_cal, n_test)` counts across `Random`, `Bemis–Murcko Scaffold`, and `Strict Temporal` partitions, train `7` model families (`LightGBM` [17], `CatBoost` [18], `Chemprop v2` [19], `ChemBERTa-2` [20], `MoLFormer-XL` [21], `Uni-Mol2 84M` [22], and `MiniMol` [23]) across `5` random seeds (`3,905` model fits), and evaluate `6` conformal wrappers under explicit deployment-information boundaries on identical saved predictions and paired frozen versus fine-tuned embeddings.
  >
  > [Scheme 1 placed after study-design paragraph with tightened panel-faithful caption matching `fig0_study_design_and_conformal_regimes.png`]

---

### CHG-03 — Section 2 Lead: Substantive Methodological Framing Paragraph (`R12`)
- **Location:** `Section 2. Materials and Methods` (inserted directly before `### 2.1`, revised line 42)
- **Diagnostics Targeted:** `R12` section lead (`RC-07`), Cross-Section Reference (`Scheme 1`)
- **Support Source:** Baseline `Section 2.1–2.4`; `outputs/si/table_S1_dataset_provenance.csv`; `outputs/si/table_S2_model_matrix_and_hparams.csv`; `outputs/analysis/roster_sensitivity_unimol2.json`
- **Original:** *(0 words between `## 2. Materials and Methods` and `### 2.1`)*
- **Revised (202 words):**
  > Prospective benchmarking fails whenever split strategy is confounded with sample size, future replicate leakage, or inconsistent uncertainty information regimes. To isolate chemical distribution shift cleanly, our experimental protocol enforces three structural controls across all **47** splits (**Scheme 1**). First, within every ChEMBL 37 endpoint (spanning physicochemical targets such as `LogD` and `Solubility` alongside transporter and cytochrome P450 endpoints such as `ABCB1_Pgp_pIC50`, `PPB_Fu`, and `CYP1A2_pIC50`), `Random`, `Bemis–Murcko Scaffold`, and `Strict Temporal` partitions share identical `(n_train, n_cal, n_test)` counts, while strictly as-of earliest-year aggregation prevents post-cutoff bioactivity measurements from leaking into historical partitions. Second, pairing ChEMBL 37 with Fang et al.'s Biogen ADME collection [4] separates multi-laboratory public literature drift from single-protocol corporate assays through zero-overlap `InChIKey-14` external transfers. Third, all **7** model families and **4** adaptation recipes are trained with identical 5-seed ensembles and cached embeddings, and all **6** conformal calibration wrappers are evaluated on those exact saved predictions under explicit inductive, transductive, and sequential feedback boundaries. Because full end-to-end 3D pretraining adaptation scales quadratically with atom pairs, `MiniMol` remained a frozen feature extractor and `Uni-Mol2 84M` fine-tuning was bounded to a pre-registered 4-triplet ChEMBL subset plus 3 Biogen splits, with explicit fixed-roster sensitivity verification preventing unbalanced model counts from distorting leaderboard comparisons.

---

### CHG-04 — Section 2.1: Eliminate Process Leakage, Deduplicate Tanimoto Results, and Reduce Participial Density
- **Location:** `Section 2.1` (baseline lines 43–51 -> revised lines 46–54)
- **Diagnostics Targeted:** `RF-STYLE-PROCESS_LEAKAGE` (`RC-01`), SciSlop #2 Macro Redundancy (`SS-06`), `RF-DIAG-PARTICIPIAL_CLAUSE_CLUSTER` (`RC-04`), `R10` connector balance (`RC-09`)
- **Support Source:** `src/01_fetch_chembl_api.py`, `src/02_curate_and_split.py`, `outputs/si/table_S1_dataset_provenance.csv`
- **Original:**
  > All public bioactivity records were retrieved from ChEMBL 37 [16] ... flooring detections at `0.05%` ... All structures were standardized using RDKit [24] (`isomericSmiles=False`), keeping organic drug-like molecules ... yielding **59,360** ... Eleven endpoints satisfied both gates, totaling **72,786** ... removing `22` `InChIKey-14` ... Removing `11` compounds ... Because a single test molecule ...
  >
  > Expectedly, nearest-neighbor ECFP4 (2048-bit, radius 2) Tanimoto similarity to training drops systematically down the ChEMBL shift ladder (**Table 1**): across all 11 endpoints, median test max-Tanimoto falls from `0.668–0.789` (`Random`) to `0.366–0.681` (`Scaffold`) and `0.247–0.343` (`Strict Temporal`), confirming that temporal drift introduces substantially harsher structural novelty than standard Bemis–Murcko clustering. All `47` split parquet files (`33` ChEMBL + `12` Biogen internal + `2` external transfer) were frozen with SHA-256 checksums before model training.
- **Revised:**
  > Public bioactivity measurements were obtained from ChEMBL 37 [16] ... and setting a detection floor at `0.05%` ... All structures were standardized in RDKit [24] (`isomericSmiles=False`) to retain organic drug-like molecules ... which yielded **59,360** ... Eleven endpoints satisfied both gates for a total of **72,786** ... and `22` `InChIKey-14` molecules overlapping ChEMBL were removed ... All `11` compounds overlapping the ChEMBL `train+cal` pool were removed ... Since a single test molecule ...
  >
  > To quantify structural novelty across regimes before model training, we computed nearest-neighbor ECFP4 (2,048-bit, radius 2) maximum Tanimoto similarity from every held-out test molecule to its matched training split and logged endpoint medians in **Table 1** (analyzed across the shift ladder in Section 3.1). Finally, all `47` split parquet files (`33` ChEMBL + `12` Biogen internal + `2` external transfer) were frozen with SHA-256 checksums prior to model training.

---

### CHG-05 — Sections 2.2–2.4: Remove `Notably`, Label `eq 1`, Tighten Heading Seam & Participial Clauses
- **Location:** `Sections 2.2–2.4` (baseline lines 57–93 -> revised lines 60–96)
- **Diagnostics Targeted:** `RF-STYLE-REPEATED_TRANSITION` (`notably`, `RC-03`), SciSlop #1 Cross-Section Reference (`eq 1`, `SS-04`), `RF-DIAG-PARTICIPIAL_CLAUSE_CLUSTER` (`RC-04`), `R10` connector balance (`RC-09`), heading seam bridging (`R2`)
- **Support Source:** Baseline `Sections 2.2–2.4`; `src/06_run_fm_finetune.py`; `src/08_conformal_and_analysis.py`
- **Original:**
  > (`2.2`) We evaluated **18** ... totaling `600d` ... Notably, seed-0 fine-tuned `ft_embeddings` ... totaling `29` fine-tuned Uni-Mol2 runs ... yielding **781** model-endpoint-regime runs ...
  > (`2.3`) Because aggregating across `2–4` recipes ... reporting within-endpoint median $\tau$ ... To separate genuine predictive skill from assay distribution shift across all 11 temporal endpoints (`table_S3b_temporal_r2_decomposition.csv`), we compute historical-mean out-of-sample $R^2_{\mathrm{OOS}}$: [unnumbered equation] ... excluding any Mechanism B endpoint.
  > (`2.4`) ... requiring zero test labels ... computing prior-adjusted log-odds ... reporting effective sample size ... updating $\alpha_{b+1}$ ... quantifying zero-latency experimental feedback. ... Because embedding-weighted methods evaluate ...
- **Revised:**
  > (`2.2`) On these frozen splits, we evaluated **18** ... with combined widths of `600d` ... In the embedding caches, seed-0 fine-tuned `ft_embeddings` ... for a total of `29` fine-tuned Uni-Mol2 runs ... which produced **781** model-endpoint-regime runs ...
  > (`2.3`) Since aggregating across `2–4` recipes ... and report within-endpoint median $\tau$ ... Therefore, to separate genuine predictive skill from assay distribution shift across all 11 temporal endpoints (`table_S3b_temporal_r2_decomposition.csv`), we compute historical-mean out-of-sample $R^2_{\mathrm{OOS}}$ (`eq 1`): [equation tagged `\tag{1}`] ... excluding any Mechanism B endpoint. While these diagnostics establish point-prediction ranking stability under shift, prospective medicinal chemistry triage also requires calibrated uncertainty intervals whose assumptions match deployment timing.
  > (`2.4`) ... and requires zero test labels ... computes prior-adjusted log-odds ... and reports effective sample size ... updates $\alpha_{b+1}$ ... which quantifies zero-latency experimental feedback. ... Since embedding-weighted methods evaluate ...

---

### CHG-06 — Section 3 Lead & Section 3.1–3.3: Framing Lead (`R12`), Plain Noun-Phrase Headings (`R5`), Cross-Section `Table 1` and `eq 1` Usage, Prose Em-Dash & Transition Removal, Figure 1 Caption Tightening
- **Location:** `Section 3` lead + `Sections 3.1–3.3` (baseline lines 97–131 -> revised lines 100–136)
- **Diagnostics Targeted:** `R12` section lead (`RC-07`), `R5` heading wording (`RC-06`), SciSlop #1 (`Table 1`, `eq 1`, `SS-01`, `SS-04`), SciSlop #5 (`Figure 1` caption, `SS-11`), `RF-STYLE-EM_DASH` (`RC-02`), `RF-STYLE-REPEATED_TRANSITION` (`RC-03`), `RF-DIAG-LOW_LINKING_OPENERS` (`RC-05`)
- **Support Source:** `outputs/si/table_S1_dataset_provenance.csv`; `outputs/analysis/statistical_tests.json`; `outputs/analysis/reviewer2_supplemental_checks.json`; `outputs/si/table_S3b_temporal_r2_decomposition.csv`; `outputs/figures/fig1_shift_ladder_and_leaderboard_inversion.png`
- **Original:**
  - `Section 3` had 0 words before `3.1`.
  - Headings: `### 3.1 Scaffold Splits Overestimate Prospective Temporal Leaderboard Stability`; `### 3.2 Parameter-Efficient Fine-Tuning Resists Temporal Drift While Frozen Probes and Descriptor GBDTs Invert`; `### 3.3 Decomposing Negative Temporal $R^2$: Marginal Potency Shift vs. Concept Drift`.
  - `3.1`: Did not cite `Table 1`; `Figure 1` caption repeated Tanimoto ranges and inset medians.
  - `3.2`: Contained 2 em dashes (`(**Figure 2B**)—...—confirming`) and 2 occurrences of `notably`.
  - `3.3`: Contained `moreover` and did not cite `eq 1`; ended without seam into `3.4`.
- **Revised:**
  - Added 203-word substantive framing lead directly under `## 3. Results and Discussion` grounding the dissociation across the 11 ChEMBL endpoints, 6 Biogen internal targets, and 2 external transfers (`Solubility`, `n = 2,150`; `PPB Human`, `n = 183`), `eq 1` variance decomposition, and deployment-stratified conformal evaluation.
  - Converted headings to Title Case plain noun phrases without colons: `### 3.1 Benchmark Ranking Collapse Across the Chemical-Shift Ladder`, `### 3.2 Adaptation Recipe Asymmetry Under Temporal Drift`, `### 3.3 Variance Decomposition of Negative Temporal $R^2$ Regimes`.
  - `3.1` cites `Table 1` alongside `Figure 1A` and `Table 2A`, incorporates configuration-level median Kendall $\tau$ (`+0.62`, `+0.05`, `+0.17`) into body prose, opens the family-level check with `Nevertheless,`, and tightens `Figure 1` caption to visual encodings.
  - `3.2` replaces both em dashes with colon/clause syntax, removes both `notably` occurrences, and bridges into `3.3` via negative standard test $R^2$ entries in `Figure 2B`.
  - `3.3` cites `eq 1`, replaces `Moreover,` with `Specifically,`, and bridges into `3.4`.

---

### CHG-07 — Section 3.4: Em-Dash/Transition/Verb Cleanup, Figure 3 Caption Tightening, and Verbatim Held-Out OOD Molecular Specimens (Closing SciSlop #6 Evidence Gap)
- **Location:** `Section 3.4` (baseline lines 134–146 -> revised lines 139–158)
- **Diagnostics Targeted:** SciSlop #6 Evidence Gap (`SS-13`), SciSlop #5 Figure 3 Caption (`SS-11`), `RF-STYLE-EM_DASH` (`RC-02`, 5 prose em dashes), `RF-STYLE-REPEATED_TRANSITION` (`RC-03`), `RF-DIAG-LOW_LINKING_OPENERS` (`RC-05`), `R10` verb/connector balance (`RC-09`)
- **Support Source:** `outputs/data/splits/chembl_PPB_Fu__temporal.parquet`; `outputs/data/splits/chembl_ABCB1_Pgp_pIC50__temporal.parquet`; `outputs/predictions/{minimol__frozen_mlp,catboost__ecfp_rdkit,molformer_xl__full_ft,chemberta2__lora}__chembl_PPB_Fu__temporal.parquet`; `outputs/predictions/{minimol__frozen_mlp,chemberta2__frozen_mlp,chemberta2__lora,catboost__ecfp_rdkit}__chembl_ABCB1_Pgp_pIC50__temporal.parquet`; `outputs/analysis/leaderboard_summary.csv`; `outputs/analysis/conformal_results_per_run.csv`; `src/08_conformal_and_analysis.py` (`ranked_quantile`); `outputs/figures/fig3_conformal_recovery_and_efficiency.png`
- **Original:**
  - Contained 5 prose em dashes (lines 141–142), `reveals` (2x), `Notably,`, `Moreover,`, interpretive Panel C narration in Figure 3 caption, and zero concrete held-out molecule instances.
- **Revised:**
  - Eliminated all 5 prose em dashes (replaced with parentheses/colons/clauses), replaced `reveals` with `exposes`, removed `Notably,` and `Moreover,`, linked the paired frozen-vs-FT paragraph explicitly (`Because fine-tuning embeddings adds endpoint-specific maintenance overhead... Therefore, ...`), tightened Figure 3 caption to faithful visual encodings, and appended two verbatim held-out lowest-Tanimoto OOD specimens (`chembl_PPB_Fu` `mol_id = 21896`, `InChIKey-14 = JWPGBTSVEOJNEX`, `year = 2024`, `CHEMBL5528060`, `max_tanimoto_train = 0.237624`, `y_true = -0.397940`; `chembl_ABCB1_Pgp_pIC50` `mol_id = 56304`, `InChIKey-14 = YTRVQLIKOYPSDZ`, `year = 2022`, `CHEMBL5042527`, `max_tanimoto_train = 0.247423`, `y_true = 6.550000`) with exact 6-decimal `pred_mean`, `pred_std`, `|y_true - pred_mean|`, `cal` `ranked_quantile` `q`, 90% `Standard Split` intervals, coverage outcomes, and source parquet filenames, followed by a concise synthesis bridging into `Section 3.5`.

---

### CHG-08 — Section 3.5: Heading Normalization (`R5`), Seam Bridge from Specimens, and Figure 4 Caption Tightening
- **Location:** `Section 3.5` (baseline lines 149–160 -> revised lines 162–173)
- **Diagnostics Targeted:** `R5` heading wording (`RC-06`), `R2` paragraph seam (`RC-05`), SciSlop #5 Figure 4 Caption (`SS-11`)
- **Support Source:** `outputs/analysis/abstention_utility.csv`, `outputs/analysis/leaderboard_summary.csv`, `outputs/figures/fig4_drug_discovery_utility_and_transfer.png`
- **Original:**
  - Heading: `### 3.5 Epistemic Disagreement Underlies Temporal Abstention and External Zero-Overlap Transfer Favors Adapted FMs`
  - Opening: `In hit-triage pipelines, prediction intervals are commonly used to abstain on high-uncertainty compounds (`Figure 4A–B`, `Figure S2`, `Table 4`).`
  - `Figure 4` Panel D caption duplicated `93.14%` and `93.90%` already stated in bullet 3 of `Section 3.5`.
- **Revised:**
  - Heading: `### 3.5 Selective Abstention Utility and Zero-Overlap External Transfer`
  - Opening: `As these held-out specimens illustrate, epistemic ensemble disagreement (`pred_std`) directly governs interval width and selective confidence ordering in hit-triage pipelines (`Figure 4A–B`, `Figure S2`, `Table 4A`).`
  - `Figure 4` Panel D caption tightened to visual description relative to the `90%` nominal dashed target while preserving `93.14%`, `95.36%`, `93.90%`, and `95.43%` verbatim in Section 3.5 prose.

---

### CHG-09 — Sections 4 and 5: Cross-Section Display Grounding & Macro-Redundancy Removal
- **Location:** `Section 4` (baseline lines 163–171 -> revised lines 176–184) and `Section 5` (baseline lines 174–179 -> revised lines 187–192)
- **Diagnostics Targeted:** SciSlop #1 Cross-Section References (`SS-01`–`SS-05`), SciSlop #2 Macro Redundancy (`SS-07`, `SS-08`)
- **Support Source:** `Tables 1–4`, `Figures 1–4`, `Figures S1–S3`, `Table S3b`, `Table S5`, `eq 1`, `Section 2.2`
- **Original:**
  - `Section 4` listed five guidelines repeating numerical points from `Abstract`/`Section 3` without citing `Table 1`, `Figure 1`, `Table 2`, `Figure 2`, `Table 3`, `Figure 3`, `Table 4`, `Figure 4`, or `eq 1`.
  - `Section 5` repeated Uni-Mol2 CLI/optimizer parameters (`with constant learning rate AdamW and CLI --batch-size 64`) from `Section 2.2` and echoed `TOC Graphic` phrasing in its conclusion.
- **Revised:**
  - `Section 4` translates each finding into an operational rule anchored explicitly to its supporting display (`Table 1`, `Figure 1A–B`, `Table 2A–B`, `eq 1`, `Figure 2`, `Table 4A–B`, `Figure 4A–D`, `Table 3`, `Figure 3A–C`, `Table S3b`, `Table S5`, `Figure S1B`, `Figure S2`).
  - `Section 5` delegates Uni-Mol2 optimization flags to `Section 2.2`, cites `Table 1`, `Table 2A`, `Table 4B`, `Figure 4C–D`, `Figure S3`, `Scheme 1`, `Tables 1–4`, and `Figures 1–4` where scope boundaries and conclusions directly depend on them, and eliminates TOC sentence recycling.

---

### CHG-10 — Data and Software Availability: Public GitHub & Hugging Face Dataset Archive Links
- **Location:** `Data and Software Availability` (baseline line 189 -> revised line 202)
- **Diagnostics Targeted:** Public reproducibility archive completeness (`RC-11`)
- **Support Source:** Task publication specification and `outputs/REPRODUCIBILITY_DIGEST.json`
- **Original:**
  > All curated datasets, split definitions, scripts (`src/01`–`src/14`), analysis JSON/CSVs, and publication figures are SHA-256 verified in [outputs/REPRODUCIBILITY_DIGEST.json](../../outputs/REPRODUCIBILITY_DIGEST.json). Code is released under the `MIT` License; derived ChEMBL 37 tables carry `CC BY-SA 3.0` [16], and derived Biogen ADME splits carry `CC BY 4.0` [4], matching upstream ...
- **Revised:**
  > All analysis scripts (`src/01`–`src/14`), benchmark configuration files, and publication figure pipelines are archived on GitHub at https://github.com/priyamthakar/admet-temporal-conformal-fm (release `v1.0.0`, `MIT` License). Curated split parquet tables, prediction caches, and machine-readable Supporting Information CSV/JSON files are archived on Hugging Face Datasets at https://huggingface.co/datasets/priyamthakar55/admet-temporal-conformal-fm (derived ChEMBL 37 tables under `CC BY-SA 3.0` [16]; derived Biogen ADME splits under `CC BY 4.0` [4]). Complete SHA-256 artifact checksums are verified in [outputs/REPRODUCIBILITY_DIGEST.json](../../outputs/REPRODUCIBILITY_DIGEST.json), and upstream software dependencies preserve their original licenses: `Chemprop` (`MIT`), `ChemBERTa-2` (`MIT`), `MoLFormer-XL` (`Apache-2.0`), `Uni-Mol2` (`MIT`), `MiniMol` (`MIT`), `LightGBM` (`MIT`), `CatBoost` (`Apache-2.0`), and `RDKit` (`BSD-3-Clause`).

---

### CHG-11 — Tables 1–3: Replace Missing-Value Em Dashes (`—`) With `NA` / Explicit Regime Label
- **Location:** `Table 1` (lines 229–237), `Table 2A` (line 253), `Table 3` (line 278)
- **Diagnostics Targeted:** `RF-STYLE-EM_DASH` (`RC-02`, 20 table em dashes)
- **Support Source:** `outputs/si/table_S1_dataset_provenance.csv`, `outputs/analysis/reviewer2_supplemental_checks.json`, `outputs/si/table_S4_conformal_deployment_stratified.csv`; verified 0 failures by `src/14_audit_manuscript_numbers.py`
- **Original:** `—` in 16 Biogen/transfer missing cells (`Table 1`), 3 non-applicable cells in `Table 2A` (`Family-level median`), and `— *(Frozen subspaces)*` in `Table 3`.
- **Revised:** `NA` (defined as `NA = not applicable` in Table 1 and Table 2 notes) and `**Inductive** *(Frozen subspaces)*` in `Table 3`. Zero numeric values or table anchors altered.

---

## ReviewCraft §10 Disclosure of Added Claim-Bearing Clauses
Every clause added to the manuscript that states a scientific or methodological claim is listed below for author review:
1. `Section 2` lead (`CHG-03`): Summarizes existing methodological controls (`47` splits, matched `(n_train, n_cal, n_test)`, zero-overlap Biogen transfer, 5-seed predictions, deployment-stratified conformal wrappers, and bounded `MiniMol`/`Uni-Mol2` scope) strictly drawn from baseline `Sections 2.1–2.4`. No new claim beyond baseline Methods.
2. `Section 3` lead (`CHG-06`): Synthesizes existing empirical results across the 11 ChEMBL endpoints, 6 Biogen internal targets, and 2 external transfers (`Solubility` `n = 2,150`; `PPB Human` `n = 183`), `eq 1`, and `pred_std_normalized` vs `absolute` residuals strictly drawn from baseline `Sections 3.1–3.5`. No new claim beyond baseline Results.
3. `Section 3.4` Verbatim Held-Out Temporal Specimens (`CHG-07`): Adds concrete individual-compound evidence from frozen parquet files (`mol_id = 21896`, `JWPGBTSVEOJNEX` in `chembl_PPB_Fu`; `mol_id = 56304`, `YTRVQLIKOYPSDZ` in `chembl_ABCB1_Pgp_pIC50`) showing that `minimol__frozen_mlp` (Random #1) produces large point errors and overconfident uncovered 90% `Standard Split` CIs on both lowest-Tanimoto OOD compounds while adapted/temporally leading models yield covered intervals via lower error and wider `pred_std`. Directly verified programmatically against frozen split/prediction parquets and `outputs/analysis/leaderboard_summary.csv`.
4. `Data and Software Availability` (`CHG-10`): Adds public GitHub (`v1.0.0`, `MIT`) and Hugging Face Dataset archive URLs (`CC BY-SA 3.0` / `CC BY 4.0`) as explicitly instructed for release publication.
