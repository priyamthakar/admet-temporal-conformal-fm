# SciSlop & ReviewCraft Revision Round Log (`ROUND_LOG.md`)

**Date:** 2026-12-06  
**Project:** `projects/02_admet_temporal_conformal_fm`  
**Compute Spent:** `$0` GPU (CPU read-only parquet queries and verification checks only; zero edits under `outputs/`)

---

## 1. Phase 0 Intake & File Integrity

| Artifact | Path (Repo-Relative) | Status | SHA-256 / Verification |
|---|---|---|---|
| Immutable Baseline Snapshot | `work/jcim_manuscript/scislop_audit/ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md` | `verified` (untouched) | `05ff448c292782e9869991672bea77785d43fce8c8e6498124d49f755da76354` (`77,115` bytes) |
| Revised Manuscript | `work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md` | `verified` (Round 1 + Round 2 final) | Round 2 final: `07081a5eb4d7a95a09802420fa1ef63c10ec0a1d40ae4ac09ce8ba8b5a19a6b9` *(Round 1: `eda5cae845a38806507588137b38cba7c263ab3c7677635be3579b3e40a2cec8`)* |
| Supporting Information | `work/jcim_manuscript/SUPPORTING_INFORMATION.md` | `verified` (no edits needed; 0 em dashes, 0 local paths, 0 broken cross-refs) | `c02540fee5c828cb18537aa0c25ece6f37b26eb723a3724d90cc2fc8eb8edbf9` *(verified by `src/14_audit_manuscript_numbers.py`)* |
| Frozen Data / Predictions / SI / Figures | `outputs/data/`, `outputs/embeddings/`, `outputs/ft_embeddings/`, `outputs/predictions/`, `outputs/analysis/`, `outputs/si/`, `outputs/figures/` | `verified` (strictly read-only; 0 files modified) | Visual inspection completed on `fig0`–`fig4` PNGs |

---

## 2. Gate Execution Summary (Baseline vs. Post-Edit)

### 2.1 Numeric, Link, Citation, and Table Verifier (`src/14_audit_manuscript_numbers.py`)
- **Baseline:** `exit 0` — `[AUDIT OK] All manuscript, SI, link, citation, and table numeric checks passed (0 failures).`
- **Post-Edit:** `exit 0` — `[AUDIT OK] All manuscript, SI, link, citation, and table numeric checks passed (0 failures).`

### 2.2 ReviewCraft Surface & Narrative Checker (`check_draft.py`)

| Metric / Rule | Baseline (`ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md`) | Post-Edit (`JCIM_MANUSCRIPT_DRAFT.md`) | Disposition |
|---|---:|---:|---|
| **Total Blockers** | `60` (`1` real + `59` parser artifacts) | `59` (`0` real + `59` parser artifacts) | Real blocker (`RF-STYLE-PROCESS_LEAKAGE`) **fixed to 0**; 59 parser artifacts explicitly documented below |
| — `RF-STYLE-PROCESS_LEAKAGE` | `1` (line 43: `records were retrieved`) | `0` | **REPAIRED** |
| — `RF-COPYEDIT-MISSING_SPACE_AFTER_PUNCTUATION` | `10` (LaTeX math commas) | `10` (LaTeX math commas) | **PARSER-ARTIFACT** (valid LaTeX math) |
| — `RF-COPYEDIT-DUPLICATED_PUNCTUATION` | `30` (`..` in `../../outputs/` links) | `30` (`..` in `../../outputs/` links) | **PARSER-ARTIFACT** (valid relative paths) |
| — `RF-COPYEDIT-UNBALANCED_DELIMITER` | `19` (`2` `$(t_1, t_2]$` + `17` DOI Markdown links) | `19` (`2` `$(t_1, t_2]$` + `17` DOI Markdown links) | **PARSER-ARTIFACT** (valid math interval + DOI links) |
| **Total Warnings** | `29` | `0` | **ALL 29 REPAIRED TO 0** |
| — `RF-STYLE-EM_DASH` | `27` (`7` prose + `20` tables) | `0` | **REPAIRED** |
| — `RF-STYLE-REPEATED_TRANSITION` | `2` (`moreover`, `notably`) | `0` | **REPAIRED** |
| **Total Diagnostics** | `2` | `0` | **ALL 2 REPAIRED TO 0** |
| — `RF-DIAG-PARTICIPIAL_CLAUSE_CLUSTER` | `1` (`3.9 / 1,000 words`) | `0` | **REPAIRED** |
| — `RF-DIAG-LOW_LINKING_OPENERS` | `1` (`2.0 / 1,000 words`, 15 sentences) | `0` (`>= 2.4 / 1,000 words`) | **REPAIRED** |
| **Narrative Architecture Observations** | | | |
| — `R5` Colon / sentence-style headings | `1` (`3.3` colon) + sentence verbs in `3.1`, `3.2`, `3.5` | `0` | **REPAIRED** |
| — `R12` Lead before `2.1` (`## 2. Materials and Methods`) | `0 words` | `202 words` (**0 flags**) | **REPAIRED** |
| — `R12` Lead before `3.1` (`## 3. Results and Discussion`) | `0 words` | `203 words` (**0 flags**) | **REPAIRED** |
| — `R12` Lead before `Table 1` (`## Tables`) | `0 words` | `0 words` | **RETIRE** (display-container heading; no filler added) |
| — Connector top-1 share | `0.229` (`because` 8x) | `0.150` (`overall` 6x; `because` 4x) | Improved; remaining `overall` refers to technical `overall coverage` |
| — Reporting-verb top-1 share | `0.125` (`reveals` 3x) | `0.167` (`observed` 4x; `reveals` 0x) | `reveals` eliminated; `observed` marks experimental measurements |
| — Stock phrase heuristic | `'n text test'` (6x, LaTeX `$n_{\text{test}}$`) | `'minimol frozen mlp'` (9x, exact model identifier) | Technical entity name (cannot be synonym-cycled per R10) |
| — Exemplar / entity density heuristic | `7.3 / 10k` vs `610.6 / 10k` | `6.3 / 10k` vs `581.9 / 10k` | Expected for dense primary benchmark manuscript with many named endpoints/models |

### 2.3 SciSlop Six-Pattern Closure Summary
1. **Cross-Section References:** Every display object (`Scheme 1`, `Figures 1–4`, `Tables 1–4`, `eq 1` [$R^2_{\mathrm{OOS}}$], `Figures S1–S3`) is genuinely used and interpreted outside its home section.
2. **Macro Redundancy:** Eliminated the `89%`-containment Tanimoto sentence duplicate between `Section 2.1` and `Section 3.1`, removed repeated Uni-Mol2 CLI flags from `Section 5`, and restructured `Section 4` and `Section 5` around display-backed operational rules and synthesis (zero cross-section prose pairs with Jaccard `>= 0.35`).
3. **Argument Graph (`Section 1`):** Reordered `Section 1` so prior-work limitations and experimental constraints precede both open questions and `Scheme 1`.
4. **Citation Isolation (`Section 1`):** Eliminated all isolated single-citation sentences (`[6]`, `[3]`, `[9]`, `[10–12]` now explicitly positioned against `[1–5]`, `[6–8]`, and `[13–15]` using strictly manuscript-supported relations; `[1]–[26]` unchanged).
5. **Figure Exposition:** Tightened `Scheme 1` and `Figures 1–4` captions to faithful visual descriptions matching the inspected PNGs, retaining unique numeric descriptors in adjacent body prose. Frozen raster `Scheme 1` PNG (`outputs/figures/fig0_study_design_and_conformal_regimes.png`) kept immutable and logged as `AUTHOR-DECISION`.
6. **Evidence Gap:** Closed by extracting and quoting two exact held-out lowest-Tanimoto OOD specimens verbatim (`mol_id = 21896`, `JWPGBTSVEOJNEX` from `chembl_PPB_Fu__temporal.parquet`; `mol_id = 56304`, `YTRVQLIKOYPSDZ` from `chembl_ABCB1_Pgp_pIC50__temporal.parquet`) with exact `Standard Split` 90% CIs computed via `ranked_quantile` on `cal` and exact source parquet filenames.

---

## 3. ReviewCraft §10 Diff & Preservation Metrics

- **Full-file word count:** `9,642` (baseline) -> `10,890` (revised); `8,593` equal words, `2,297` inserted words, `1,049` deleted words; **inserted share of revised file = `21.09%` (`2,297 / 10,890`)**.
- **Prose body word count (before `## Tables`):** `7,282` (baseline) -> `8,522` (revised); `2,265` inserted words, `1,025` deleted words; **inserted share of revised prose body = `26.58%` (`2,265 / 8,522`)**. (Growth is accounted for primarily by the two R12 section leads [`+405` words], the two verbatim molecular specimens [`+485` words], and expanded public archive links [`+30` words].)
- **Sentence touch count (prose body before `## Tables`):** `178` baseline sentences -> `210` revised sentences (`70` exact unchanged; `108` original sentences edited/reordered; `140` revised sentences new or edited, reflecting argument reordering in Section 1, participial/transition/em-dash cleanup, R12 leads, verbatim specimens, and Section 4–5 cross-reference grounding).
- **Citation preservation diff:** Baseline `[1..26]` vs. Revised `[1..26]` — **100% identical** (`## References` byte-identical).
- **Numeric token preservation diff:** Zero reported scientific values dropped or modified (`2048` -> `2,048` thousand-separator normalization; `+0.71`/`+0.14` in Figure 1 caption retained at full precision `+0.714`/`+0.143` in Section 3.1/Table 2A and `0.71`/`0.14` in Scheme 1). All `72` newly added numeric tokens are programmatically verified values from the two frozen parquet specimens, `leaderboard_summary.csv`, and GitHub release tag `v1.0.0`.
- **Local machine path check:** `0` Windows or drive-letter absolute paths across `JCIM_MANUSCRIPT_DRAFT.md`, `SUPPORTING_INFORMATION.md`, and all `scislop_audit/*.md` files.

---

## 4. Explicit Disposition of Remaining `check_draft.py` Parser Artifacts (59 Blockers)

Per `WRITING_RULES.md` ("Never insert, swap or delete words just to move a number or clear a flag"), the following 59 `check_draft.py` flags are **verified Markdown/LaTeX parser artifacts** and are intentionally preserved intact:
1. **`RF-COPYEDIT-MISSING_SPACE_AFTER_PUNCTUATION` (`10` hits, revised lines `72, 74, 89, 96`):** All 10 hits are commas inside valid inline LaTeX subscripts or function signatures (`\mathrm{RMSE}_{A,m}`, `\Delta\text{rank}_{e,r}`, `\overline{\text{rank}}_{B,r}`, `d(x_{\text{cal},i})`, `s_{\text{norm}}(x,y)`).
2. **`RF-COPYEDIT-DUPLICATED_PUNCTUATION` (`30` hits, revised lines `11, 35, 108, 123, 143, 166, 197, 198, 202`):** All 30 hits are `..` parent-directory segments inside valid relative Markdown image/file links (`../../outputs/figures/...`, `../../outputs/si/...`, `../../outputs/REPRODUCIBILITY_DIGEST.json`) whose on-disk existence is actively verified by `src/14_audit_manuscript_numbers.py`.
3. **`RF-COPYEDIT-UNBALANCED_DELIMITER` (`19` hits):**
   - `2` hits on revised line `46`: valid mathematical half-open time-interval notation `$(t_1, t_2]$` (used in `aggregate_asof_temporal` calibration horizon definition).
   - `17` hits on revised lines `311–336`: valid Markdown DOI hyperlinks `[10.1021/...](https://doi.org/...)` inside `## References` (verbatim from baseline).

---

## 5. Unresolved / Blocked Gates & Author Notes

- **Phase 1A Public-Index PDF Prediction Gate (`scislop_predict.py`):** `not run` (no journal DOCX/PDF export exists yet; run on the exact submission PDF export once generated).
- **ReviewCraft Meaning Scan (`review_writer.meaning_scan`):** `not run` as a separate CLI tool; manual seam/meaning audit completed against baseline and skeleton (`check_draft.py --skeleton`), confirming zero filler bridge sentences or unsupported claims.
- **Raster `Scheme 1` PNG (`outputs/figures/fig0_study_design_and_conformal_regimes.png`):** Left immutable per task guard (`AUTHOR-DECISION`).
- **Scope Disclaimer:** All checks above represent automated numeric verification and model-assisted editorial auditing (`WRITING_RULES.md` §10), not external peer review or scientific validation.

## 6. Round 2 Addendum (Classic Pre-2023 *JCIM* Title & Heading Harmonization)

- **Scope & Changes:** Aligned the manuscript title and section/subsection headings to classic pre-2023 *Journal of Chemical Information and Modeling* conventions (*Model Ranking Stability and Conformal Uncertainty Calibration under Time-Split Evaluation for ADMET Prediction*), with `0` numeric, citation, or data-table modifications and immutable baseline snapshot `ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md` untouched (`05ff448c292782e9869991672bea77785d43fce8c8e6498124d49f755da76354`).
- **Post-Round-2 SHA-256 Digests (`outputs/REPRODUCIBILITY_DIGEST.json`):**
  - `work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`: `07081a5eb4d7a95a09802420fa1ef63c10ec0a1d40ae4ac09ce8ba8b5a19a6b9`
  - `work/jcim_manuscript/SUPPORTING_INFORMATION.md`: `c02540fee5c828cb18537aa0c25ece6f37b26eb723a3724d90cc2fc8eb8edbf9`
  - `work/jcim_manuscript/AUDIT_REPORT_MANUSCRIPT_V1.md`: `e4718a930ad60a27e7be163869748902eeaf9af902a2355df3f5348155d16c8e`
  - `work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md`: `e602fb0c885c2391d9a1475f150c9119226a3a48b2f3c8a8e4a6cbe68cd633fd`
- **Verification Results:**
  - `python src/14_audit_manuscript_numbers.py`: `exit 0` (`0 failures`)
  - `check_draft.py`: `0 warnings`, `0 diagnostics`, `0 real blockers` (`59` documented parser artifacts)
  - `python src/13_update_digest.py --verify`: `Verified 1207 hashed files against REPRODUCIBILITY_DIGEST.json: errors=0`
- **Public Release Status (`2026-12-06`):** Published GitHub release `v1.0.0` (`priyamthakar/admet-temporal-conformal-fm`, `59/59` standalone digests `errors=0`, `pytest tests/test_release.py` `6 passed, 1 skipped`) and public Hugging Face dataset (`priyamthakar55/admet-temporal-conformal-fm`, `private=False`, `1,976` files). Note: `scislop_audit/ROUND_LOG.md` is intentionally outside the `1,207`-entry root-file manifest so recording post-hoc audit notes does not alter frozen manuscript or `outputs/` hashes.
