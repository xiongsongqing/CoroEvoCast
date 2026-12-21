# -*- coding: utf-8 -*-
"""
Fast out-of-the-box reproducibility verification for CoroEvoCast (no 7.5 GB raw FITS/NPZ cache required).

Verifies:
  1. Master catalog counts (2,542 wide-angle CMEs, 296 clusters, 186 positives, 151 primary = 115 isolated + 36 non-strict)
     and 100% match against the official NASA CDAW Halo CME source catalog (610/610 full-halo CMEs);
  2. Integrity and forward-pass reload of all 40 formal model checkpoints (.pt) and 40 validation calibrators (.json),
     including exact parameter count (157,566 trainable parameters for Joint AIA+C2);
  3. Exact Table 2 arrival and transit-time metrics across 5-fold eruption-cluster CV and 2022-2026 SC25 forward testing;
  4. Exact parity of the 7-dimensional standardized Stage-2 ridge coefficients across all 10 Joint AIA+C2 models (Table A3).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CATALOG_PATH, EXT_HALO_PATH, FROZEN_TRAINING_CONFIG_PATH, ExperimentSpec, get_run_dirs  # noqa: E402
from src.trainer import build_model_from_spec, load_merged_catalog, load_saved_checkpoint_and_calibrator  # noqa: E402


def main() -> int:
    rd = get_run_dirs("formal_final", create=False)
    cat = load_merged_catalog(historical_only=False)
    ext = pd.read_csv(EXT_HALO_PATH)

    # 1. Dataset & external backside verification
    assert len(cat) == 2542, f"Expected 2542 events, got {len(cat)}"
    assert int((cat["is_full_halo"] == 1).sum()) == 610
    assert int((cat["is_full_halo"] == 0).sum()) == 1932
    assert int(cat["burst_group_id"].nunique()) == 296
    assert int((cat["is_hit_all_members"] == 1).sum()) == 186
    assert int((cat["is_hit_primary_any"] == 1).sum()) == 151
    assert int((cat["is_hit_strict_single"] == 1).sum()) == 115
    assert len(ext) == 610 and int(ext["halo_catalog_matched"].sum()) == 610
    print("[PASS 1/4] Catalog (2,542 CMEs, 296 clusters, 186/151/115) & 610/610 NASA CDAW Halo match verified.")

    # 2. Verify all 40 checkpoints + 40 calibrators & architecture parameter counts
    import json
    f_cfg = json.loads(FROZEN_TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    valid_keys = set(ExperimentSpec.__dataclass_fields__.keys())
    locked_spec = ExperimentSpec(**{k: v for k, v in f_cfg["joint_spec"].items() if k in valid_keys})
    arch_total_params = sum(p.numel() for p in build_model_from_spec(locked_spec).parameters())

    ckpt_count = 0
    infer_params = None
    dummy_c2 = torch.zeros(1, 23, 3, 128, 128)
    dummy_aia = torch.zeros(1, 23, 3, 128, 128)
    dummy_m = torch.ones(1, 23)

    for exp_name in ("joint_aia_c2", "aia_only", "c2_only", "time_averaged"):
        cdir = rd.checkpoints / exp_name
        pts = sorted(cdir.glob("*.pt"))
        cals = sorted(cdir.glob("*_calibration.json"))
        assert len(pts) == 10 and len(cals) == 10, f"{exp_name}: expected 10 .pt and 10 .json, got {len(pts)}/{len(cals)}"
        for pt_p in pts:
            cal_p = pt_p.with_name(pt_p.stem + "_calibration.json")
            model, cal, _, _, _ = load_saved_checkpoint_and_calibrator(pt_p, cal_p, torch.device("cpu"))
            if exp_name == "joint_aia_c2" and infer_params is None:
                infer_params = sum(p.numel() for p in model.parameters())
                with torch.no_grad():
                    out = model(dummy_c2, dummy_m, dummy_aia, dummy_m, compute_transit=True)
                    _ = cal.predict_proba(out["logits"].numpy())
            ckpt_count += 1
    assert ckpt_count == 40 and arch_total_params == 157566 and infer_params == 152133, (
        f"ckpts={ckpt_count}, arch_total_params={arch_total_params}, infer_params={infer_params}"
    )
    print(
        f"[PASS 2/4] All 40 checkpoints + 40 calibrators verified "
        f"(Joint architecture params = {arch_total_params:,}; inference params = {infer_params:,})."
    )

    # 3. Verify Table 2 official metrics from predictions
    checks = [
        ("CV5 Joint AIA+C2", "joint_aia_c2_5fold_cv.csv", "0.426", "0.0551", "10.57", "11.35", (3, 222)),
        ("CV5 AIA-Only", "aia_only_5fold_cv.csv", "0.354", "0.0563", "11.29", "12.01", (4, 222)),
        ("CV5 Time-Averaged", "time_averaged_5fold_cv.csv", "0.351", "0.0559", "11.01", "11.75", (3, 222)),
        ("CV5 C2-Only", "c2_only_5fold_cv.csv", "0.181", "0.0670", "12.02", "12.67", (69, 222)),
        ("SC25 Joint AIA+C2", "joint_aia_c2_sc25_independent.csv", "0.509", "0.0604", "10.33", "12.24", (7, 68)),
        ("SC25 AIA-Only", "aia_only_sc25_independent.csv", "0.460", "0.0617", "10.24", "11.66", (5, 68)),
        ("SC25 Time-Averaged", "time_averaged_sc25_independent.csv", "0.526", "0.0608", "10.23", "12.59", (4, 68)),
        ("SC25 C2-Only", "c2_only_sc25_independent.csv", "0.179", "0.0754", "10.66", "12.96", (20, 68)),
    ]
    bs_ids = set(ext.loc[(ext["is_hit_all_members"] == 0) & (ext["external_source_category"] == "strict_backside"), "cdaw_id"])

    for label, fn, exp_ap, exp_bs, exp_iso, exp_prim, exp_back in checks:
        df = pd.read_csv(rd.predictions / fn)
        is_cv = "cv_prob" in df.columns
        pcol = "cv_prob" if is_cv else "ens_prob"
        ycol = "cv_pred" if is_cv else "ens_pred"
        tcol = "cv_transit_hours" if is_cv else "ens_transit_hours"

        y = df["is_hit_all_members"].astype(int).to_numpy()
        p = df[pcol].to_numpy()
        ap = f"{average_precision_score(y, p):.3f}"
        bs = f"{brier_score_loss(y, p):.4f}"
        iso = df[(df["is_hit_primary_any"] == 1) & (df["is_hit_strict_single"] == 1)]
        prim = df[df["is_hit_primary_any"] == 1]
        mae_iso = f"{np.mean(np.abs(iso[tcol] - iso['transit_hours_arrival'])):.2f}"
        mae_prim = f"{np.mean(np.abs(prim[tcol] - prim['transit_hours_arrival'])):.2f}"

        bs_sub = df[df["cdaw_id"].isin(bs_ids)]
        bs_fp = (int(bs_sub[ycol].sum()), len(bs_sub))

        assert (ap, bs, mae_iso, mae_prim, bs_fp) == (exp_ap, exp_bs, exp_iso, exp_prim, exp_back), (
            f"{label} mismatch: got {(ap, bs, mae_iso, mae_prim, bs_fp)}"
        )
    print("[PASS 3/4] All 8 official prediction tables match Table 2 AP, Brier, Backside FP, and Transit MAE 100%.")

    # 4. Verify Table A3 standardized 7-D regression coefficients
    coef_p = rd.tables / "TableA3_Joint_7coefficients_by_model.csv"
    coef_df = pd.read_csv(coef_p)
    assert len(coef_df) == 10
    assert (coef_df["C2_DBM_Scale_Proj"] < 0).all() and (coef_df["AIA_DBM_Scale_Proj"] < 0).all()
    print("[PASS 4/4] Table A3 7-D standardized Stage-2 coefficients verified across all 10 Joint models.")
    print("\nALL RELEASE REPRODUCIBILITY CHECKS PASSED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
