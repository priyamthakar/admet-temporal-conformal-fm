"""
Standalone pytest suite for the public reproducibility release.
Runs cleanly immediately after `git clone` without requiring external downloads,
and runs full end-to-end 1,207-hash + manuscript audits if the Hugging Face
archive has been downloaded.
"""
from __future__ import annotations

import importlib.util
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
SI_DIR = OUT_DIR / "si"
AN_DIR = OUT_DIR / "analysis"
MS_DIR = ROOT / "work" / "jcim_manuscript"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import verify_release  # noqa: E402


def _load_step08():
    spec = importlib.util.spec_from_file_location("step08_conformal", SRC_DIR / "08_conformal_and_analysis.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_py_compile_all_scripts():
    py_files = sorted(SRC_DIR.glob("*.py")) + [ROOT / "verify_release.py", ROOT / "scripts" / "download_hf_artifacts.py"]
    assert len(py_files) == 19
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


def test_verify_release_standalone_hashes():
    checked, errors = verify_release.verify(full=False)
    assert errors == []
    assert checked == 59


def test_common_split_hygiene_and_metrics():
    n = 100
    df = pd.DataFrame(
        {
            "year": np.arange(2000, 2000 + n),
            "murcko_scaffold": [f"scaf_{i // 5}" for i in range(n)],
        }
    )
    for regime in ("temporal", "scaffold", "random"):
        mask = common.make_internal_train_val_mask(df, regime=regime, val_frac=0.15, seed=12345)
        assert mask.dtype == bool
        assert len(mask) == n
        assert int(mask.sum()) == 30
        if regime == "temporal":
            assert set(np.where(mask)[0]) == set(range(70, 100))

    # Standardization clips strictly to [-10, 10] and median-imputes non-finite entries using X_fit only
    rng = np.random.default_rng(7)
    x_fit = rng.normal(size=(80, 6)).astype(np.float32)
    x_eval = rng.normal(size=(20, 6)).astype(np.float32)
    x_fit[0, 0] = np.nan
    x_fit[1, 1] = 1e6
    x_eval[2, 2] = np.inf
    z_fit, z_eval = common.standardize_features_fit_transform(x_fit, x_eval)
    assert np.isfinite(z_fit).all() and np.isfinite(z_eval).all()
    assert z_fit.min() >= -10.0 and z_fit.max() <= 10.0
    assert z_eval.min() >= -10.0 and z_eval.max() <= 10.0

    m = common.compute_metrics(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert pytest.approx(m["rmse"], abs=1e-12) == 0.0
    assert pytest.approx(m["r2"], abs=1e-12) == 1.0


def test_conformal_math_primitives():
    m08 = _load_step08()

    # Exact split quantile rank and unbounded fallback for tiny n_cal
    scores = np.arange(1, 20, dtype=float)
    assert m08.ranked_quantile(scores, 0.10) == pytest.approx(18.0)
    assert np.isinf(m08.ranked_quantile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.10))

    # Tanimoto tertiles
    cal_df = pd.DataFrame({"max_tanimoto_train": np.linspace(0.1, 0.9, 30)})
    test_df = pd.DataFrame({"max_tanimoto_train": [0.15, 0.50, 0.85]})
    _, test_bins, cuts = m08.tanimoto_bins(cal_df, test_df)
    assert len(cuts) == 2
    assert list(test_bins) == [0, 1, 2]

    # Mahalanobis radial weighting + radii
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(60, 12))
    x_cal = rng.normal(size=(40, 12))
    x_test = rng.normal(scale=1.8, size=(15, 12))
    w_mahal = m08.mahalanobis_weights(x_train, np.vstack([x_cal, x_test]), n_cal=40, pca_dim=None)
    radii, ess = m08.mahalanobis_radii(rng.uniform(0.1, 2.0, size=(2, 40)), w_mahal)
    assert radii.shape == (2, 15)
    assert 1.0 <= ess <= 40.0

    # Density-ratio symmetric weight clipping [0.05, 20.0] and radii
    x_shift = np.vstack([x_cal, rng.normal(loc=1.2, size=(30, 12))])
    cal_w, test_w, clip_frac = m08.density_ratio_weights(x_shift, n_cal=40, pca_dim=None, weight_clip=20.0)
    assert (cal_w >= 0.05 - 1e-9).all() and (cal_w <= 20.0 + 1e-9).all()
    assert (test_w >= 0.05 - 1e-9).all() and (test_w <= 20.0 + 1e-9).all()
    assert 0.0 <= clip_frac <= 1.0
    dr_radii, dr_ess, dr_clip = m08.density_ratio_radii(rng.uniform(0.1, 2.0, size=40), (cal_w, test_w, clip_frac))
    assert dr_radii.shape == (30,) and dr_ess > 0.0 and dr_clip == clip_frac

    # Rolling batched ACI
    batches = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30)]
    aci_r = m08.rolling_aci(
        cal_scores=rng.uniform(0.2, 2.5, size=40),
        test_scores=rng.uniform(0.2, 3.0, size=30),
        cal_order=np.arange(40),
        batches=batches,
        gamma=0.05,
        window=40,
    )
    assert aci_r.shape == (30,) and np.isfinite(aci_r).all()


def test_si_tables_and_manifest_invariants():
    manifest = json.loads((OUT_DIR / "data" / "splits_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest.get("splits", manifest)) > 0

    s1 = pd.read_csv(SI_DIR / "table_S1_dataset_provenance.csv")
    s2 = pd.read_csv(SI_DIR / "table_S2_model_matrix_and_hparams.csv")
    s3 = pd.read_csv(SI_DIR / "table_S3_full_per_endpoint_metrics.csv")
    s3b = pd.read_csv(SI_DIR / "table_S3b_temporal_r2_decomposition.csv")
    s4 = pd.read_csv(SI_DIR / "table_S4_conformal_deployment_stratified.csv")

    assert len(s1) == 48
    assert len(s2) == 18
    assert int(s2["total_model_fits"].sum()) == 3905
    assert int(s2["ft_npz_count"].sum()) == 311
    assert len(s3) == 781 and s3["rmse"].isna().sum() == 0 and s3["r2_oos"].isna().sum() == 0
    assert len(s3b) == 11 and (s3b["best_r2_oos"] > 0).all()
    assert len(s4) == 116 and s4["mean_abs_endpoint_cov_err"].isna().sum() == 0


def test_manuscript_citations_links_tables_and_hygiene():
    ms_text = (MS_DIR / "JCIM_MANUSCRIPT_DRAFT.md").read_text(encoding="utf-8")
    si_text = (MS_DIR / "SUPPORTING_INFORMATION.md").read_text(encoding="utf-8")

    # Sequential references [1..26] and full in-body coverage
    ref_pos = ms_text.find("\n## References")
    assert ref_pos != -1
    defined = [int(n) for n in re.findall(r"^(\d+)\.\s+", ms_text[ref_pos:], flags=re.M)]
    assert defined == list(range(1, 27))

    body_no_code = re.sub(r"`[^`]+`", " ", ms_text[:ref_pos])
    cited: set[int] = set()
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
    assert cited == set(range(1, 27))

    # Relative Markdown links across shipped documentation resolve locally
    doc_paths = [
        ROOT / "README.md",
        ROOT / "docs" / "BIORENDER_BUILD_GUIDE.md",
        MS_DIR / "JCIM_MANUSCRIPT_DRAFT.md",
        MS_DIR / "SUPPORTING_INFORMATION.md",
        MS_DIR / "AUDIT_REPORT_MANUSCRIPT_V1.md",
        MS_DIR / "AUDIT_RESOLUTION_MATRIX.md",
    ]
    for path in doc_paths:
        txt = path.read_text(encoding="utf-8")
        assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[/\\]|(?:^|[\s(`\"'])/Users/", txt), (
            f"Local machine path leaked in {path}"
        )
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            t_path = target.split("#")[0]
            assert (path.parent / t_path).resolve().exists(), f"Broken link `{target}` in {path}"

    # Verify key headline numbers match compact JSON/CSV outputs
    r2 = json.loads((AN_DIR / "reviewer2_supplemental_checks.json").read_text(encoding="utf-8"))
    st = json.loads((AN_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    r_t = next(x for x in st["leaderboard_stability"] if x["ranking_basis"] == "ensemble_rmse" and x["regime_from"] == "random" and x["regime_to"] == "temporal" and x["metric"] == "kendall_tau")
    assert f"{r_t['mean']:.4f}" in ms_text
    assert f"{100 * r2['per_endpoint_calibration_error_tests']['online_aci_batched']['mean_abs_err']:.2f}%" in ms_text
    assert f"{100 * r2['per_endpoint_calibration_error_tests']['standard_split']['mean_abs_err']:.2f}%" in ms_text
    assert "## S5. Multiple-Testing Adjustments Across All 23 Primary Hypothesis Tests" in si_text


def test_full_archive_when_present():
    mol_pq = OUT_DIR / "data" / "molecules.parquet"
    cpr_csv = AN_DIR / "conformal_results_per_run.csv"
    if not (mol_pq.is_file() and cpr_csv.is_file()):
        pytest.skip("Full 2.34 GB Hugging Face archive not downloaded locally")

    checked, errors = verify_release.verify(full=True)
    assert errors == [] and checked == 1207

    res = subprocess.run([sys.executable, str(SRC_DIR / "14_audit_manuscript_numbers.py")], cwd=str(ROOT), check=False)
    assert res.returncode == 0
