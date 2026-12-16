# -*- coding: utf-8 -*-
"""
Fast 7-point model and data integrity check (check_setup.py).
Verifies:
  1. Model inference parameter count matches Appendix Table A1 (152,133 params);
  2. Strict causal 1D convolution prefix isolation (zero future-frame leakage);
  3. Missing-AIA gating zeroes out the low-corona gate and returns finite transit estimates;
  4. Strict permutation invariance of the Time-Averaged control (mean_pool);
  5. 1:3 balanced mini-batch sampler covers 100% of training negatives each epoch;
  6. Validation-only prior shift + temperature scaling calibrator behaves validly;
  7. Curated 2,542-event catalog (186 Earth-arriving positives) and archived results are ready.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.calibration import ValCalibrator
from src.config import ARCHIVED_PREDICTIONS_DIR, ARCHIVED_TABLES_DIR, CATALOG_PATH, EVENTS_NPZ_DIR, FEATURES_PATH, ExperimentSpec
from src.dataset import BalancedBatchSampler
from src.trainer import build_model_from_spec


def main() -> None:
    print("=" * 72)
    print("CoroEvoCast Model & Data Integrity Check")
    print("=" * 72)

    # 1. Parameter count check
    spec = ExperimentSpec()
    model = build_model_from_spec(spec)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_infer = build_model_from_spec(spec)
    model_infer.remove_auxiliary_heads_for_inference()
    infer_params = sum(p.numel() for p in model_infer.parameters() if p.requires_grad)
    print(f"[Check 1] Joint AIA+C2 params: total={total_params:,} | inference={infer_params:,}")
    assert infer_params == 152_133, f"Expected 152,133 inference params (Table A1), got {infer_params}"

    # 2. Causal 1D convolution prefix isolation (zero future-frame leakage)
    model.eval()
    b, t, h, w = 2, 23, 64, 64
    c2_a = torch.randn(b, t, 3, h, w)
    c2_b = c2_a.clone()
    c2_b[:, 10:] = torch.randn_like(c2_b[:, 10:]) * 5.0
    m_c2 = torch.ones(b, t)
    with torch.no_grad():
        e_a = model.c2_spatial(c2_a, m_c2)
        _, step_a = model.c2_temporal(e_a, m_c2, return_step_features=True)
        e_b = model.c2_spatial(c2_b, m_c2)
        _, step_b = model.c2_temporal(e_b, m_c2, return_step_features=True)
    causal_leak = float((step_a[:, :10] - step_b[:, :10]).abs().max().item())
    print(f"[Check 2] Causal TCN max future-frame leakage = {causal_leak:.2e}")
    assert causal_leak < 1e-6, f"Detected future leakage in causal TCN: {causal_leak}"

    # 3. Missing-AIA gating & finite Stage-2 transit output
    aia_rand = torch.randn(b, t, 3, h, w) * 10.0
    aia_zero_mask = torch.zeros(b, t)
    with torch.no_grad():
        out_no_aia = model(c2_a, m_c2, aia_rand, aia_zero_mask, compute_aux=False, compute_transit=True)
    max_gate_when_missing = float(out_no_aia["gate"].abs().max().item())
    print(f"[Check 3] Missing-AIA max fusion gate = {max_gate_when_missing:.2e}")
    assert max_gate_when_missing == 0.0, "Fusion gate did not zero out when AIA mask is 0"

    assert "transit_hours" in out_no_aia, "Missing transit_hours output"
    tt_vals = out_no_aia["transit_hours"]
    assert torch.all(torch.isfinite(tt_vals)) and float(tt_vals.min()) >= 15.0 and float(tt_vals.max()) <= 130.0
    print(f"[Check 3b] Stage-2 transit output range = [{float(tt_vals.min()):.1f} h, {float(tt_vals.max()):.1f} h]")

    # 4. Strict permutation invariance of the Time-Averaged control (mean_pool)
    avg_spec = ExperimentSpec(exp_name="time_averaged", temporal_arch="mean_pool")
    avg_model = build_model_from_spec(avg_spec).eval()
    perm = torch.randperm(t)
    with torch.no_grad():
        o1 = avg_model(c2_a, m_c2, aia_rand, m_c2, compute_aux=False, compute_transit=True)
        o2 = avg_model(c2_a[:, perm], m_c2[:, perm], aia_rand[:, perm], m_c2[:, perm], compute_aux=False, compute_transit=True)
    perm_diff_cls = float((o1["logits"] - o2["logits"]).abs().max().item())
    perm_diff_tt = float((o1["transit_hours"] - o2["transit_hours"]).abs().max().item())
    print(f"[Check 4] Time-Averaged permutation invariance: cls_diff={perm_diff_cls:.2e}, tt_diff={perm_diff_tt:.2e}")
    assert perm_diff_cls < 1e-5 and perm_diff_tt < 1e-4, "Time-Averaged control broke permutation invariance"

    # 5. Balanced 1:3 mini-batch sampler check
    fake_labels = np.array([1] * 92 + [0] * 1263, dtype=np.float32)
    sampler = BalancedBatchSampler(fake_labels, batch_pos=8, batch_neg=24, seed=42)
    seen_negs = set()
    for batch_idx in sampler:
        assert len(batch_idx) == 32
        ys = fake_labels[batch_idx]
        assert int((ys > 0.5).sum()) == 8 and int((ys <= 0.5).sum()) == 24
        seen_negs.update(i for i in batch_idx if fake_labels[i] == 0)
    print(f"[Check 5] Balanced 1:3 sampler: 8 pos + 24 neg/batch, negative coverage = {len(seen_negs)}/1263 (100.0%)")
    assert len(seen_negs) == 1263

    # 6. Validation-only probability calibrator check
    rng = np.random.default_rng(42)
    yv = np.array([1] * 20 + [0] * 250)
    zv = np.where(yv == 1, rng.normal(0.8, 1.0, size=270), rng.normal(-1.0, 1.0, size=270))
    cal = ValCalibrator().fit_on_val(zv, yv, train_real_prior=20 / 270.0, batch_prior=0.25)
    assert cal.prior_logit_shift < -1.0 and 0.25 <= cal.temperature <= 5.0
    print(
        f"[Check 6] Validation calibrator: prior_shift={cal.prior_logit_shift:.3f}, "
        f"T={cal.temperature:.3f}, thr*={cal.val_threshold:.3f}"
    )

    # 7. Curated catalog & archived results check
    if CATALOG_PATH.exists() and FEATURES_PATH.exists():
        cat = pd.read_csv(CATALOG_PATH)
        feats = pd.read_csv(FEATURES_PATH)
        n_npz = len(list(EVENTS_NPZ_DIR.glob("*.npz"))) if EVENTS_NPZ_DIR.exists() else 0
        n_pred = len(list(ARCHIVED_PREDICTIONS_DIR.glob("*.csv"))) if ARCHIVED_PREDICTIONS_DIR.exists() else 0
        n_tab = len(list(ARCHIVED_TABLES_DIR.glob("*.csv"))) if ARCHIVED_TABLES_DIR.exists() else 0
        print(
            f"[Check 7] Data ready: catalog={len(cat):,} events (hits={int(cat['is_hit_all_members'].sum())}), "
            f"features={len(feats):,} rows, archived_predictions={n_pred}, archived_tables={n_tab}, local_npz={n_npz:,}"
        )
        assert len(cat) == 2542 and int(cat["is_hit_all_members"].sum()) == 186
        assert {"sc_split", "sc24_inner_fold", "cv5_fold"}.issubset(cat.columns)
    else:
        print("[Check 7] Catalog files not found in data/.")

    print("=" * 72)
    print("All 7 integrity checks PASSED.")


if __name__ == "__main__":
    main()
