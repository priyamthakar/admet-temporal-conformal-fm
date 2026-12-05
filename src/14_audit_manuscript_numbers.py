#!/usr/bin/env python3
"""
Programmatic verification of every number, table entry, statistical test,
file link, and citation in JCIM_MANUSCRIPT_DRAFT.md and SUPPORTING_INFORMATION.md
against the frozen on-disk artifacts of Project 2.

Usage:
    python src/14_audit_manuscript_numbers.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MS_DIR = PROJECT_ROOT / "work" / "jcim_manuscript"
MS_PATH = MS_DIR / "JCIM_MANUSCRIPT_DRAFT.md"
SI_PATH = MS_DIR / "SUPPORTING_INFORMATION.md"
DATA_DIR = PROJECT_ROOT / "outputs" / "data"
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
SI_DIR = PROJECT_ROOT / "outputs" / "si"

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)


def check_close(actual: float, expected: float, tol: float, label: str) -> None:
    if not (np.isfinite(actual) and np.isfinite(expected) and abs(actual - expected) <= tol):
        FAILURES.append(f"{label}: manuscript={actual} vs disk={expected} (tol={tol})")


def strip_md(s: str) -> str:
    s = s.replace("**", "").replace("*", "").replace("`", "")
    s = s.replace("−", "-").replace("–", "-").replace("→", "->")
    return s.strip()


def extract_numbers(s: str) -> list[float]:
    clean = strip_md(s).replace("$", "").replace(",", "")
    clean = re.sub(r"\b[a-zA-Z_]+[a-zA-Z0-9_]*", " ", clean)
    clean = re.sub(r"(?<=\d)[–-](?=\d)", " ", clean)
    return [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", clean)]


def parse_md_table_after(text: str, anchor: str) -> list[list[str]]:
    pos = text.find(anchor)
    check(pos != -1, f"Anchor not found: {anchor}")
    if pos == -1:
        return []
    lines = text[pos:].splitlines()
    rows: list[list[str]] = []
    in_table = False
    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                continue
            rows.append(cells)
        elif in_table:
            break
    check(len(rows) >= 2, f"Empty table after anchor: {anchor}")
    return rows


def check_links_and_hygiene(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    # Forbidden leaked markers
    for pat in (r"Wait[—\-]", r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b", r"\?\?\?", r"\bnan%"):
        m = re.search(pat, text)
        check(m is None, f"{path.name}: forbidden pattern matched `{pat}` -> {m.group(0) if m else ''}")

    # Markdown relative links / images
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        resolved = (path.parent / target).resolve()
        check(resolved.exists(), f"{path.name}: broken relative link `{target}` -> {resolved}")


def check_citations(ms_text: str) -> None:
    ref_pos = ms_text.find("\n## References")
    check(ref_pos != -1, "References section missing")
    si_pos = ms_text.find("\n## Supporting Information")
    check(si_pos != -1 and si_pos < ref_pos, "Supporting Information section ordering unexpected")
    body = ms_text[:ref_pos]
    refs = ms_text[ref_pos:]

    defined = [int(n) for n in re.findall(r"^(\d+)\.\s+", refs, flags=re.M)]
    check(defined == list(range(1, 27)), f"Reference numbers not sequential 1..26: {defined}")

    cited: set[int] = set()
    body_no_code = re.sub(r"`[^`]+`", " ", body)
    # Match [1], [1, 2], [10-12], [10–12], [1, 3, 5] outside inline code/intervals/links
    for m in re.finditer(r"\[([0-9,\s–\-]+)\](?!\()", body_no_code):
        inside = m.group(1)
        if "." in inside or inside.strip() in {"0, 100", "512, 256", "2.0, 12.0"}:
            continue
        for part in inside.split(","):
            part = part.strip()
            if not part:
                continue
            first = re.split(r"[–\-]", part)[0].strip()
            if not first.isdigit() or int(first) == 0:
                continue
            rng = re.split(r"[–\-]", part)
            if len(rng) == 2 and rng[0].strip().isdigit() and rng[1].strip().isdigit():
                a, b = int(rng[0]), int(rng[1])
                if a <= b <= 30:
                    cited.update(range(a, b + 1))
            elif part.isdigit():
                cited.add(int(part))

    missing_in_body = sorted(set(range(1, 27)) - cited)
    extra_cited = sorted(cited - set(range(1, 27)))
    check(not missing_in_body, f"Uncited references in manuscript body: {missing_in_body}")
    check(not extra_cited, f"Out-of-range citation numbers in manuscript body: {extra_cited}")


def verify_si_invariants() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s1 = pd.read_csv(SI_DIR / "table_S1_dataset_provenance.csv")
    s2 = pd.read_csv(SI_DIR / "table_S2_model_matrix_and_hparams.csv")
    s3 = pd.read_csv(SI_DIR / "table_S3_full_per_endpoint_metrics.csv")
    s3b = pd.read_csv(SI_DIR / "table_S3b_temporal_r2_decomposition.csv")
    s4 = pd.read_csv(SI_DIR / "table_S4_conformal_deployment_stratified.csv")

    check(len(s1) == 48, f"table_S1 rows={len(s1)} != 48")
    check(len(s2) == 18, f"table_S2 rows={len(s2)} != 18")
    check(len(s3) == 781, f"table_S3 rows={len(s3)} != 781")
    check(s3["rmse"].isna().sum() == 0 and s3["r2_oos"].isna().sum() == 0, "table_S3 has NaNs")
    check(len(s3b) == 11 and (s3b["best_r2_oos"] > 0).all(), "table_S3b invariant failed")
    check(len(s4) == 116, f"table_S4 rows={len(s4)} != 116")
    check(s4["mean_abs_endpoint_cov_err"].isna().sum() == 0, "table_S4 mean_abs_endpoint_cov_err has NaNs")
    check(int(s2["total_model_fits"].sum()) == 3905, f"table_S2 fits={s2['total_model_fits'].sum()} != 3905")
    check(int(s2["ft_npz_count"].sum()) == 311, f"table_S2 ft_npz={s2['ft_npz_count'].sum()} != 311")

    mols = pd.read_parquet(DATA_DIR / "molecules.parquet")
    check(len(mols) == 59360, f"molecules.parquet len={len(mols)} != 59360")
    return s1, s2, s3, s3b, s4


def verify_table1(ms_text: str, s1: pd.DataFrame) -> None:
    rows = parse_md_table_after(ms_text, "### Table 1.")
    data_rows = [r for r in rows[1:] if not r[0].startswith("**") and r[0].strip()]
    check(len(data_rows) == 19, f"Table 1 data rows={len(data_rows)} != 19")
    for r in data_rows:
        tid = strip_md(r[0])
        nums_n = extract_numbers(r[1])
        nums_split = extract_numbers(r[2])
        nums_tan = extract_numbers(r[4])
        sub = s1[s1["task_id"] == tid]
        check(not sub.empty, f"Table 1 unknown task_id `{tid}`")
        if sub.empty:
            continue
        if tid.startswith("chembl_"):
            for reg, idx in (("random", 0), ("scaffold", 1), ("temporal", 2)):
                sr = sub[sub["regime"] == reg].iloc[0]
                check(int(nums_n[0]) == int(sr["n_total"]), f"Table 1 {tid} n_total mismatch")
                check(int(nums_split[0]) == int(sr["n_train"]), f"Table 1 {tid} n_train mismatch")
                check(int(nums_split[1]) == int(sr["n_cal"]), f"Table 1 {tid} n_cal mismatch")
                check(int(nums_split[2]) == int(sr["n_test"]), f"Table 1 {tid} n_test mismatch")
                check_close(nums_tan[idx], float(sr["median_max_tan_test"]), 1e-4, f"Table 1 {tid} {reg} tan")
        elif tid.startswith("biogen_"):
            for reg, idx in (("random", 0), ("scaffold", 1)):
                sr = sub[sub["regime"] == reg].iloc[0]
                check(int(nums_n[0]) == int(sr["n_total"]), f"Table 1 {tid} n_total mismatch")
                check(int(nums_split[0]) == int(sr["n_train"]), f"Table 1 {tid} {reg} n_train mismatch")
                check(int(nums_split[1]) == int(sr["n_cal"]), f"Table 1 {tid} {reg} n_cal mismatch")
                check(int(nums_split[2]) == int(sr["n_test"]), f"Table 1 {tid} {reg} n_test mismatch")
                check_close(nums_tan[idx], float(sr["median_max_tan_test"]), 1e-4, f"Table 1 {tid} {reg} tan")
        else:
            sr = sub.iloc[0]
            check(int(nums_n[0]) == int(sr["n_total"]), f"Table 1 {tid} n_total mismatch")
            check(
                [int(x) for x in nums_split[:3]] == [int(sr["n_train"]), int(sr["n_cal"]), int(sr["n_test"])],
                f"Table 1 {tid} external split mismatch",
            )
            check_close(nums_tan[0], float(sr["median_max_tan_test"]), 1e-4, f"Table 1 {tid} external tan")


def verify_table2(ms_text: str, st: dict, r2: dict, lb: pd.DataFrame) -> None:
    part_a = parse_md_table_after(ms_text, "**Part A. Ranking Correlations and Top-Model Retention**")
    ls = {
        (x["regime_from"], x["regime_to"], x["metric"]): x
        for x in st["leaderboard_stability"]
        if x["ranking_basis"] == "ensemble_rmse"
    }
    sens9 = r2["positive_rho_9endpoint_sensitivity"]["leaderboard_stability_all_matched"]
    fam = r2["within_endpoint_family_tau"]

    expected_a = {
        "Random -> Scaffold": (ls[("random", "scaffold", "kendall_tau")], ls[("random", "scaffold", "spearman_rho")], 45.5, 54.5),
        "Random -> Temporal (16-18 configs)": (ls[("random", "temporal", "kendall_tau")], ls[("random", "temporal", "spearman_rho")], 9.1, 21.2),
        "Scaffold -> Temporal": (ls[("scaffold", "temporal", "kendall_tau")], ls[("scaffold", "temporal", "spearman_rho")], 18.2, 18.2),
        "Random -> Temporal (9 positive-": (sens9["random->temporal"]["kendall_tau"], sens9["random->temporal"]["spearman_rho"], 11.1, 22.2),
    }
    for row in part_a[1:]:
        label = strip_md(row[0])
        if label.startswith("Family-level median"):
            vals = extract_numbers(row[1])
            check_close(vals[0], fam["random->scaffold"]["median"], 1e-3, "Table 2A fam median R->S")
            check_close(vals[1], fam["random->temporal"]["median"], 1e-3, "Table 2A fam median R->T")
            check_close(vals[2], fam["scaffold->temporal"]["median"], 1e-3, "Table 2A fam median S->T")
            continue
        matched = [v for k, v in expected_a.items() if k in label]
        check(len(matched) == 1, f"Table 2A unmatched row: {label}")
        if not matched:
            continue
        kt, sp, t1, t3 = matched[0]
        tau_nums = extract_numbers(row[1])
        rho_nums = extract_numbers(row[2])
        t1_nums = extract_numbers(row[3])
        t3_nums = extract_numbers(row[4])
        check_close(tau_nums[0], kt["mean"], 1e-3, f"Table 2A {label} tau")
        check_close(tau_nums[1], kt["bootstrap_ci95"][0], 1e-3, f"Table 2A {label} tau_lo")
        check_close(tau_nums[2], kt["bootstrap_ci95"][1], 1e-3, f"Table 2A {label} tau_hi")
        check_close(rho_nums[0], sp["mean"], 1e-3, f"Table 2A {label} rho")
        check_close(rho_nums[1], sp["bootstrap_ci95"][0], 1e-3, f"Table 2A {label} rho_lo")
        check_close(rho_nums[2], sp["bootstrap_ci95"][1], 1e-3, f"Table 2A {label} rho_hi")
        check_close(t1_nums[0], t1, 0.1, f"Table 2A {label} top1%")
        check_close(t3_nums[0], t3, 0.1, f"Table 2A {label} top3%")

    part_b = parse_md_table_after(ms_text, "**Part B. Rank Shifts and Relative RMSE Changes")
    rb_map = {
        (x["recipe"], x["metric"]): x
        for x in st["recipe_brittleness"]
        if x["regime_from"] == "random" and x["regime_to"] == "temporal" and x["ranking_basis"] == "ensemble_rmse"
    }
    mult_a = {
        t["hypothesis"].split()[0]: t
        for t in r2["primary_hypothesis_multiplicity"]["tests"]
        if t["family"] == "A_recipe_temporal_rank_shift"
    }
    ch_t = lb[(lb["prediction"] == "ensemble") & lb["task_id"].str.startswith("chembl_") & (lb["regime"] == "temporal")]
    win_counts = ch_t.loc[ch_t.groupby("task_id")["rmse"].idxmin()]["recipe"].value_counts().to_dict()

    for row in part_b[1:]:
        recipe = strip_md(row[0]).split()[0]
        rk = rb_map[(recipe, "mean_rank_delta")]
        rl = rb_map[(recipe, "mean_relative_rmse_degradation")]
        mu = mult_a[recipe]
        rk_nums = extract_numbers(row[1])
        check_close(rk_nums[0], rk["mean"], 0.01, f"Table 2B {recipe} rank_delta")
        check_close(rk_nums[1], rk["bootstrap_ci95"][0], 0.01, f"Table 2B {recipe} rank_lo")
        check_close(rk_nums[2], rk["bootstrap_ci95"][1], 0.01, f"Table 2B {recipe} rank_hi")
        check_close(extract_numbers(row[2])[0], rk["wilcoxon_pvalue"], 1e-4, f"Table 2B {recipe} raw_p")
        check_close(extract_numbers(row[3])[0], mu["p_holm_family"], 1e-4, f"Table 2B {recipe} holm_p")
        check_close(extract_numbers(row[4])[0], mu["q_bh_global"], 1e-4, f"Table 2B {recipe} bh_q")
        rl_nums = extract_numbers(row[5])
        check_close(rl_nums[0], 100 * rl["mean"], 0.1, f"Table 2B {recipe} rel_rmse%")
        check_close(rl_nums[1], 100 * rl["bootstrap_ci95"][0], 0.1, f"Table 2B {recipe} rel_lo%")
        check_close(rl_nums[2], 100 * rl["bootstrap_ci95"][1], 0.1, f"Table 2B {recipe} rel_hi%")
        w = extract_numbers(row[6])
        check(int(w[0]) == win_counts.get(recipe, 0) and int(w[1]) == 11, f"Table 2B {recipe} win count")


def verify_table3(ms_text: str, cpr: pd.DataFrame, r2: dict, s4: pd.DataFrame) -> None:
    rows = parse_md_table_after(ms_text, "### Table 3.")
    tc = cpr[
        (cpr["regime"] == "temporal")
        & (cpr["prediction"] == "ensemble")
        & (cpr["score"] == "pred_std_normalized")
        & cpr["method_alias_of"].isna()
    ].copy()
    cols = [
        "coverage", "ood_bin_coverage", "worst_bin_coverage_gap",
        "mean_interval_width_normalized", "winkler_score", "unbounded_fraction",
    ]
    cal_err = r2["per_endpoint_calibration_error_tests"]

    name_map = {
        "Standard Split": "standard_split",
        "Tanimoto-Mondrian": "tanimoto_mondrian",
        "Embedding-Mahalanobis": "emb_mahalanobis_weighted",
        "Embedding Density-Ratio": "emb_density_ratio_weighted",
        "Document-Batched ACI": "online_aci_batched",
        "Online ACI": "online_aci",
    }
    s4_t = s4[(s4["regime"] == "temporal") & (s4["score"] == "pred_std_normalized")]

    for row in rows[1:]:
        m_label = strip_md(row[1])
        m_key = next((v for k, v in name_map.items() if k in m_label), None)
        if m_key is None:
            # Frozen subspaces summary row (11-endpoint unweighted across 4 frozen FM spaces)
            fz_spaces = ["frozen:chemberta2", "frozen:minimol", "frozen:molformer_xl", "frozen:unimol2"]
            fz_rows = []
            for sp in fz_spaces:
                sp_df = tc[(tc["method"] == "emb_mahalanobis_weighted") & (tc["embedding_space"] == sp)]
                check(not sp_df.empty, f"Table 3 missing temporal Mahalanobis rows for {sp}")
                if sp_df.empty:
                    continue
                ep = sp_df.groupby("task_id", as_index=False)[cols].mean()
                ep_err = float((ep["coverage"] - 0.90).abs().mean())
                ep_mean = ep[cols].mean()
                fz_rows.append(
                    {
                        "cov": 100.0 * float(ep_mean["coverage"]),
                        "ood": 100.0 * float(ep_mean["ood_bin_coverage"]),
                        "err": 100.0 * ep_err,
                        "gap": 100.0 * float(ep_mean["worst_bin_coverage_gap"]),
                        "wid": float(ep_mean["mean_interval_width_normalized"]),
                        "wnk": float(ep_mean["winkler_score"]),
                        "inf": 100.0 * float(ep_mean["unbounded_fraction"]),
                    }
                )
            check(len(fz_rows) == 4, "Table 3 expected 4 frozen subspace summaries")
            if fz_rows:
                fz_df = pd.DataFrame(fz_rows)
                spec = [
                    (2, "cov", 0.02),
                    (3, "ood", 0.02),
                    (4, "err", 0.02),
                    (5, "gap", 0.02),
                    (6, "wid", 0.015),
                    (7, "wnk", 0.002),
                    (8, "inf", 0.02),
                ]
                for col_idx, metric_name, tol in spec:
                    vals = extract_numbers(row[col_idx])
                    check(len(vals) >= 2, f"Table 3 frozen {metric_name} expected min/max range")
                    if len(vals) >= 2:
                        check_close(vals[0], float(fz_df[metric_name].min()), tol, f"Table 3 frozen {metric_name} min")
                        check_close(vals[1], float(fz_df[metric_name].max()), tol, f"Table 3 frozen {metric_name} max")
            continue

        sub = tc[tc["method"] == m_key]
        if "aci" in m_key:
            sub = sub[np.isclose(sub["gamma"].astype(float), 0.05)]
        runs = sub.groupby(["task_id", "model_family", "recipe"], as_index=False)[cols].mean()
        ep_mean = runs.groupby("task_id", as_index=False)[cols].mean().drop(columns="task_id").mean()
        pooled = sub[cols].mean()

        cov = extract_numbers(row[2])
        ood = extract_numbers(row[3])
        err = extract_numbers(row[4])
        gap = extract_numbers(row[5])
        wid = extract_numbers(row[6])
        wnk = extract_numbers(row[7])
        inf = extract_numbers(row[8])

        check_close(cov[0], 100 * ep_mean["coverage"], 0.02, f"Table 3 {m_key} ep cov")
        check_close(cov[1], 100 * pooled["coverage"], 0.02, f"Table 3 {m_key} pooled cov")
        check_close(ood[0], 100 * ep_mean["ood_bin_coverage"], 0.02, f"Table 3 {m_key} ep ood")
        check_close(ood[1], 100 * pooled["ood_bin_coverage"], 0.02, f"Table 3 {m_key} pooled ood")
        check_close(err[0], 100 * cal_err[m_key]["mean_abs_err"], 0.02, f"Table 3 {m_key} |cov_e-90|")
        check_close(gap[0], 100 * ep_mean["worst_bin_coverage_gap"], 0.02, f"Table 3 {m_key} ep gap")
        check_close(gap[1], 100 * pooled["worst_bin_coverage_gap"], 0.02, f"Table 3 {m_key} pooled gap")
        check_close(wid[0], ep_mean["mean_interval_width_normalized"], 0.015, f"Table 3 {m_key} ep wid")
        check_close(wid[1], pooled["mean_interval_width_normalized"], 0.015, f"Table 3 {m_key} pooled wid")
        check_close(wnk[0], ep_mean["winkler_score"], 0.002, f"Table 3 {m_key} ep winkler")
        check_close(wnk[1], pooled["winkler_score"], 0.002, f"Table 3 {m_key} pooled winkler")
        check_close(inf[0], 100 * ep_mean["unbounded_fraction"], 0.02, f"Table 3 {m_key} ep inf%")
        check(len(inf) >= 2, f"Table 3 {m_key} expected molecule-pooled inf%")
        if len(inf) >= 2:
            mol_inf = 100.0 * float(sub["n_unbounded_intervals"].sum() / sub["n_test"].sum())
            check_close(inf[1], mol_inf, 0.02, f"Table 3 {m_key} mol-pooled inf%")


def verify_table4(ms_text: str, au: pd.DataFrame, lb: pd.DataFrame) -> None:
    part_a = parse_md_table_after(ms_text, "**Part A. Selective Filtering MAE")
    sub = au[
        (au["prediction"] == "ensemble")
        & au["task_id"].str.startswith("chembl_")
        & au["method_alias_of"].isna()
        & au["throughput"].isin([0.5, 1.0])
    ].copy()
    gamma = sub["gamma"].to_numpy(dtype=float, na_value=np.nan)
    sub = sub[(~sub["method"].isin(["online_aci", "online_aci_batched"])) | np.isclose(gamma, 0.05)]
    rk = ["task_id", "regime", "model_family", "recipe"]
    cells = sub.groupby([*rk, "score", "method", "throughput"], as_index=False)["mae"].mean()
    full = cells[cells["throughput"] == 1.0].set_index([*rk, "score", "method"])["mae"]
    comp = cells.join(full, on=[*rk, "score", "method"], rsuffix="_full")
    comp["pct"] = 100.0 * comp["mae"] / comp["mae_full"]
    p50 = comp[comp["throughput"] == 0.5].groupby(["regime", "score", "task_id", "method"], as_index=False)["pct"].mean()
    g50 = p50.groupby(["regime", "score", "method"])["pct"].mean().to_dict()

    name_map = {
        "Standard Split": "standard_split",
        "Tanimoto-Mondrian": "tanimoto_mondrian",
        "Embedding-Mahalanobis": "emb_mahalanobis_weighted",
        "Embedding Density-Ratio": "emb_density_ratio_weighted",
        "Document-Batched ACI": "online_aci_batched",
        "Online ACI": "online_aci",
    }
    for row in part_a[1:]:
        m_key = name_map[strip_md(row[0]).split("(")[0].strip()]
        check_close(extract_numbers(row[1])[0], g50[("random", "pred_std_normalized", m_key)], 0.02, f"Table 4A {m_key} rand")
        check_close(extract_numbers(row[2])[0], g50[("scaffold", "pred_std_normalized", m_key)], 0.02, f"Table 4A {m_key} scaf")
        check_close(extract_numbers(row[3])[0], g50[("temporal", "pred_std_normalized", m_key)], 0.02, f"Table 4A {m_key} temp pred_std")
        check_close(extract_numbers(row[4])[0], g50[("temporal", "absolute", m_key)], 0.02, f"Table 4A {m_key} temp abs")

    part_b = parse_md_table_after(ms_text, "**Part B. External ChEMBL-to-Biogen Transfer Performance")
    ext = lb[(lb["regime"] == "external") & (lb["prediction"] == "ensemble")]
    for row, task in zip(part_b[1:], ["transfer_chembl_Solubility_to_biogen_Solubility", "transfer_chembl_PPB_Fu_to_biogen_PPB_Human"]):
        sub_t = ext[ext["task_id"] == task].sort_values("rmse").reset_index(drop=True)
        r1 = sub_t.iloc[0]
        r2 = sub_t.iloc[1]
        cat = sub_t[sub_t["model_family"] == "catboost"].iloc[0]
        lgb = sub_t[sub_t["model_family"] == "lgbm"].iloc[0]
        dmpnn = sub_t[(sub_t["model_family"] == "chemprop_v2") & (sub_t["recipe"] == "dmpnn")].iloc[0]
        dmprd = sub_t[(sub_t["model_family"] == "chemprop_v2") & (sub_t["recipe"] == "dmpnn_rdkit")].iloc[0]
        check(f"{r1['model_family']}__{r1['recipe']}" in row[1], f"Table 4B {task} #1 model")
        for val, exp, lbl in zip(extract_numbers(row[1]), [r1["rmse"], r1["r2"], r1["spearman"]], ["rmse1", "r2_1", "rho1"]):
            check_close(val, exp, 5e-4, f"Table 4B {task} {lbl}")
        check(f"{r2['model_family']}__{r2['recipe']}" in row[2], f"Table 4B {task} #2 model")
        for val, exp, lbl in zip(extract_numbers(row[2]), [r2["rmse"], r2["r2"], r2["spearman"]], ["rmse2", "r2_2", "rho2"]):
            check_close(val, exp, 5e-4, f"Table 4B {task} {lbl}")
        gbdt_nums = extract_numbers(row[3])
        check_close(gbdt_nums[0], cat["rmse"], 5e-4, f"Table 4B {task} cat rmse")
        check_close(gbdt_nums[1], cat["r2"], 5e-4, f"Table 4B {task} cat r2")
        check_close(gbdt_nums[2], lgb["rmse"], 5e-4, f"Table 4B {task} lgbm rmse")
        check_close(gbdt_nums[3], lgb["r2"], 5e-4, f"Table 4B {task} lgbm r2")
        cp_nums = extract_numbers(row[4])
        check_close(cp_nums[0], dmpnn["rmse"], 5e-4, f"Table 4B {task} dmpnn rmse")
        check_close(cp_nums[1], dmprd["rmse"], 5e-4, f"Table 4B {task} dmpnn_rdkit rmse")


def verify_si_tables(si_text: str, s3b: pd.DataFrame, r2: dict) -> None:
    # Table S3b
    t_s3b = parse_md_table_after(si_text, "### Table S3b.")
    check(len(t_s3b) - 1 == 11, f"SI Table S3b rows={len(t_s3b)-1} != 11")
    for row in t_s3b[1:]:
        tid = strip_md(row[0])
        sr = s3b[s3b["task_id"] == tid].iloc[0]
        nt = extract_numbers(row[1])
        check(int(nt[0]) == int(sr["n_train"]) and int(nt[1]) == int(sr["n_test"]), f"S3b {tid} split sizes")
        check_close(extract_numbers(row[2])[0], sr["mean_shift"], 1e-3, f"S3b {tid} mean_shift")
        check_close(extract_numbers(row[3])[0], sr["std_ratio"], 1e-3, f"S3b {tid} std_ratio")
        check(sr["best_model_by_rmse"] in row[4], f"S3b {tid} best_model")
        rm = extract_numbers(row[5])
        check_close(rm[0], sr["best_rmse"], 5e-4, f"S3b {tid} best_rmse")
        check_close(rm[1], sr["rmse_train_mean"], 5e-4, f"S3b {tid} train_mean rmse")
        check_close(extract_numbers(row[6])[0], sr["best_r2"], 5e-4, f"S3b {tid} best_r2")
        check_close(extract_numbers(row[7])[0], sr["best_r2_oos"], 5e-4, f"S3b {tid} best_r2_oos")
        sp = extract_numbers(row[8])
        check_close(sp[0], sr["best_spearman"], 1e-3, f"S3b {tid} best_rho")
        check_close(sp[1], sr["median_spearman"], 1e-3, f"S3b {tid} med_rho")

    # Table S5
    t_s5 = parse_md_table_after(si_text, "## S5. Multiple-Testing Adjustments Across All 23 Primary Hypothesis Tests")
    tests = r2["primary_hypothesis_multiplicity"]["tests"]
    check(len(t_s5) - 1 == len(tests) == 23, f"SI Table S5 rows={len(t_s5)-1} != 23")
    for row, t in zip(t_s5[1:], tests):
        check(strip_md(row[0]) == t["family"].split("_")[0], f"S5 family mismatch {row[0]} vs {t['family']}")
        est = extract_numbers(row[2])[0]
        ci = extract_numbers(row[3])
        check_close(est, t["estimate"], 5e-4, f"S5 {t['hypothesis']} est")
        check_close(ci[0], t["ci95"][0], 5e-4, f"S5 {t['hypothesis']} ci_lo")
        check_close(ci[1], t["ci95"][1], 5e-4, f"S5 {t['hypothesis']} ci_hi")
        check_close(extract_numbers(row[4])[0], t["raw_wilcoxon_p"], 1e-4, f"S5 {t['hypothesis']} raw_p")
        check_close(extract_numbers(row[5])[0], t["p_holm_family"], 1e-4, f"S5 {t['hypothesis']} holm_fam")
        check_close(extract_numbers(row[6])[0], t["q_bh_family"], 1e-4, f"S5 {t['hypothesis']} bh_fam")
        check_close(extract_numbers(row[7])[0], t["p_holm_global"], 1e-4, f"S5 {t['hypothesis']} holm_glob")
        check_close(extract_numbers(row[8])[0], t["q_bh_global"], 1e-4, f"S5 {t['hypothesis']} bh_glob")


def verify_prose_claims(ms_text: str, si_text: str) -> None:
    required_ms = [
        "59,360",
        "72,786",
        "11,312",
        "781",
        "3,905",
        "0.6157",
        "0.0736",
        "90.16%",
        "90.35%",
        "2.42%",
        "1.10%",
        "0.21%",
        "93.14%",
        "93.90%",
        "95.36%",
        "95.43%",
        "+0.0449",
        "+0.0477",
        "+0.0541",
        "+0.1011",
        "37.3%",
        "36.2%–69.9%",
        "14.85%",
        "4.44%",
        "18.00%",
        "15.36%",
        "0.6001",
        "0.5472",
        "hidden_states[-2]",
        "[-10.0, 10.0]",
        "3.28M",
        "216",
        "459.7–519.1",
        "70.4–84.9",
    ]
    for token in required_ms:
        check(token in ms_text, f"Missing expected V2 verified token in manuscript: {token}")

    forbidden_stale = [
        "PPB_Fu five-seed ensemble RMSE trajectories",
        "blue diamonds",
        "orange circles",
        "11–18 models",
        "5–9 spaces",
        "53.3%–69.9%",
        "4.45%",
        "Single-model / unnormalized residuals",
    ]
    for doc_name, txt in ((MS_PATH.name, ms_text), (SI_PATH.name, si_text)):
        for stale in forbidden_stale:
            check(stale not in txt, f"{doc_name}: stale V1 string present: `{stale}`")


def main() -> int:
    ms_text = MS_PATH.read_text(encoding="utf-8")
    si_text = SI_PATH.read_text(encoding="utf-8")

    check_links_and_hygiene(MS_PATH)
    check_links_and_hygiene(SI_PATH)
    check_citations(ms_text)

    s1, s2, s3, s3b, s4 = verify_si_invariants()
    st = json.loads((ANALYSIS_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    r2 = json.loads((ANALYSIS_DIR / "reviewer2_supplemental_checks.json").read_text(encoding="utf-8"))
    lb = pd.read_csv(ANALYSIS_DIR / "leaderboard_summary.csv")
    cpr = pd.read_csv(ANALYSIS_DIR / "conformal_results_per_run.csv", low_memory=False)
    au = pd.read_csv(ANALYSIS_DIR / "abstention_utility.csv", low_memory=False)

    verify_table1(ms_text, s1)
    verify_table2(ms_text, st, r2, lb)
    verify_table3(ms_text, cpr, r2, s4)
    verify_table4(ms_text, au, lb)
    verify_si_tables(si_text, s3b, r2)
    verify_prose_claims(ms_text, si_text)

    if FAILURES:
        print(f"[AUDIT FAIL] {len(FAILURES)} checks failed:")
        for f in FAILURES:
            print(" -", f)
        return 1
    print("[AUDIT OK] All manuscript, SI, link, citation, and table numeric checks passed (0 failures).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
