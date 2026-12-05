# Independent Quality-Gate Verdicts (`VERDICTS.md`)

**Reviewer Basis:** Independent audit comparing `work/jcim_manuscript/scislop_audit/ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md`, revised `work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`, frozen data/analysis files (`outputs/data/splits/`, `outputs/predictions/`, `outputs/analysis/`, `outputs/si/`, `outputs/figures/`), `SLOP_FINDINGS.md`, and `CHANGES.md` against all 7 Phase 4 revert criteria in `SCISLOP_PAPER_WORKFLOW.md` and `WRITING_RULES.md` §0/§10.

---

## Change-by-Change Adjudication

| Change ID | Target Pattern(s) | Decision | Independent Justification |
|---|---|---|---|
| `CHG-01` | `RC-04`, `RC-09` | **KEEP** | Removes stacked participial openers and repeated `reveals` in Abstract while preserving all 18 quantitative metrics, CIs, p-values, and denominators identically. |
| `CHG-02` | `SS-09`, `SS-10`, `SS-11`, `RC-03`, `RC-04`, `RC-05` | **KEEP** | Reorders `Section 1` so prior-work limitations (`[1–8, 10–15]`) precede both open questions and `Scheme 1`, eliminates all isolated single-citation sentences without adding/dropping any citation or asserting unsupported literature relations, and tightens `Scheme 1` caption to match `fig0_study_design_and_conformal_regimes.png`. |
| `CHG-03` | `RC-07`, `SS-01` | **KEEP** | Adds a substantive 202-word framing lead under `## 2. Materials and Methods` explaining methodological controls and compute scope boundaries strictly from existing Sections 2.1–2.4 (not a TOC roadmap); introduces no unsupported claims. |
| `CHG-04` | `RC-01`, `SS-06`, `RC-04`, `RC-09` | **KEEP** | Eliminates the sole real blocker (`RF-STYLE-PROCESS_LEAKAGE`: `records were retrieved` -> `measurements were obtained`), removes the 89%-containment Tanimoto duplicate between `2.1` and `3.1` while retaining measurement methodology and SHA-256 verification in `2.1`, and preserves all curation thresholds verbatim. |
| `CHG-05` | `RC-03`, `SS-04`, `RC-04`, `RC-09` | **KEEP** | Removes `Notably,` in `2.2`, tags the $R^2_{\mathrm{OOS}}$ display equation as `\tag{1}` (`eq 1`) for clean cross-section reference, replaces participial chains with finite verbs, and adds an honest seam sentence linking point ranking (`2.3`) to conformal calibration (`2.4`). Every hyperparameter and formula stays identical. |
| `CHG-06` | `RC-07`, `RC-06`, `SS-01`, `SS-04`, `SS-11`, `RC-02`, `RC-03`, `RC-05` | **KEEP** | Adds a 203-word empirical framing lead under `## 3. Results and Discussion`, converts `3.1–3.3` headings to Title Case plain noun phrases without colons (`R5`), integrates `Table 1` in `3.1` and `eq 1` in `3.3`, removes prose em dashes and `notably`/`moreover`, preserves exact configuration median Kendall $\tau$ (`+0.62`, `+0.05`, `+0.17`) in prose while tightening `Figure 1` caption, and verifies `0` dropped scientific metrics (`2048` -> `2,048` formatting only). |
| `CHG-07` | `SS-13`, `SS-11`, `RC-02`, `RC-03`, `RC-05`, `RC-09` | **KEEP** | Closes the SciSlop #6 Evidence Gap with two programmatically extracted, exact 6-decimal held-out OOD specimens (`mol_id = 21896`, `JWPGBTSVEOJNEX` on `chembl_PPB_Fu`; `mol_id = 56304`, `YTRVQLIKOYPSDZ` on `chembl_ABCB1_Pgp_pIC50`) whose `Standard Split` 90% intervals match `src/08_conformal_and_analysis.py` (`ranked_quantile`) and `conformal_results_per_run.csv` exactly (`83.51%`, `90.03%`, `87.29%`, `88.32%` on `PPB_Fu`; `91.74%`, `96.79%`, `84.40%`, `84.86%` on `ABCB1_Pgp`). Eliminates all 5 prose em dashes and tightens `Figure 3` caption without dropping any number. |
| `CHG-08` | `RC-06`, `RC-05`, `SS-11` | **KEEP** | Converts `3.5` heading to a plain noun phrase (`R5`), bridges seamlessly from the `Section 3.4` specimen analysis into `pred_std`-driven abstention, and tightens `Figure 4D` caption without altering any external transfer metric (`93.14%`, `93.90%`, `0.6001`, `0.5472`, etc. remain verbatim in `3.5`). |
| `CHG-09` | `SS-01`–`SS-05`, `SS-07`, `SS-08` | **KEEP** | Anchors every operational rule in `Section 4` and every scope/conclusion claim in `Section 5` directly to the tables, figures, and `eq 1` that support it; removes redundant Uni-Mol2 CLI flags from `Section 5` and eliminates TOC phrasing recycling without weakening any claim or dropping any numerical qualifier. |
| `CHG-10` | `RC-11` | **KEEP** | Adds the requested GitHub (`v1.0.0`, `MIT`) and Hugging Face Dataset (`CC BY-SA 3.0` / `CC BY 4.0`) archive URLs alongside `[outputs/REPRODUCIBILITY_DIGEST.json](../../outputs/REPRODUCIBILITY_DIGEST.json)` with zero local machine paths. |
| `CHG-11` | `RC-02` | **KEEP** | Replaces all 20 missing-value table `—` glyphs with defined `NA` (`Tables 1–2`) and `**Inductive** *(Frozen subspaces)*` (`Table 3`), clearing `RF-STYLE-EM_DASH` to `0` while keeping `src/14_audit_manuscript_numbers.py` at `0 failures`. |

---

## Retired / Non-Edited Candidates (Explicit Disposition)

| Finding ID | Disposition | Reason |
|---|---|---|
| `SS-12` (`Scheme 1` raster PNG) | **AUTHOR-DECISION (Retained Intact)** | `outputs/figures/` files are frozen immutable artifacts under this revision scope; `Scheme 1` PNG carries overview numbers intentionally as a visual TOC/study-design schematic. Author may optionally simplify raster callouts if a pure-mechanism schematic is desired before submission. |
| `RC-08` (`## Tables` R12 lead) | **RETIRE** | `## Tables` is a standard journal display-container heading rather than a narrative section; inserting 200 words of filler before `Table 1` would violate ReviewCraft's anti-filler rule (`WRITING_RULES.md` §0, §5). |
| `RC-10` (59 `check_draft.py` copyedit blockers) | **PARSER-ARTIFACT (Retained Intact)** | All 59 flags stem from valid LaTeX subscript/argument commas (`10`), valid repo-relative `../../outputs/` links required by `src/14_audit_manuscript_numbers.py` (`30`), mathematical half-open interval `$(t_1, t_2]$` (`2`), and Markdown DOI links in `References` (`17`). Modifying them would corrupt valid math, links, or bibliography formatting. |

---

## Preservation Guard Verification Summary
- **Reported numbers:** `src/14_audit_manuscript_numbers.py` exited `0` (`0 failures`); full-file numeric diff confirms `0` scientific numbers lost or altered (all 72 newly added tokens verified verbatim from frozen split/prediction parquets, `leaderboard_summary.csv`, and release tag `v1.0.0`).
- **Citations `[1]–[26]`:** Exact match (`1..26` cited in body; `## References` 100% byte-identical to `ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md`).
- **Frozen artifacts:** Zero edits to `outputs/` and zero edits to `ORIGINAL_JCIM_MANUSCRIPT_DRAFT.md` (`sha256` unchanged).
- **Local paths:** Zero machine-specific absolute or drive-letter paths in manuscript, SI, or audit deliverables.
- **Note per `WRITING_RULES.md` §10:** This quality gate is a model-executed programmatic and textual audit, not external peer or domain-expert validation.
