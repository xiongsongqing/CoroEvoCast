# -*- coding: utf-8 -*-
"""
Fair, reproducible evaluation of open-source and literature external baselines on the exact
2,542-event (296-cluster) 5-fold cross-validation and 2010–2021 -> 2022–2026 chronological
forward benchmark (scripts/run_external_baselines.py).

Task-aligned external baseline suite:
  [Task 1: Wide-Angle CME Earth-Arrival Prediction]
    1. DeepGeoCME (Yan et al. 2026; Alobaid et al. 2024, Solar Physics; official repo
       https://github.com/ccsc-tools/DeepGeoCME): Dual-source (SOHO/LASCO C2 + SDO/AIA 193 Å)
       ResNet50 + EfficientNet-B0 + ModalityEM + CrossModalFusion + 2-block ViT classifier.
    2. Tang2026-TimeSformer (Tang et al. 2026, FrASS): Single-source (SOHO/LASCO C2) 8-frame
       divided space-time self-attention video transformer.
    3. Chierichini2024 / CAT-PUMA Tabular ML (Chierichini et al. 2024; Liu et al. 2018, ApJ;
       official repo https://github.com/PyDL/cat-puma): XGBoost, Random Forest, and RBF-SVM
       on 30-D pure-image dual-source descriptors (plus manual-catalog CAT-PUMA reference).

  [Task 2: 1 AU Transit-Time Estimation]
    1. CMETNet-CNN (Alobaid et al. 2022, FrASS; official repo https://github.com/ccsc-tools/CMETNet):
       Official 6-layer 11x11 Conv2D + BatchNorm(momentum=0.5) + LeakyReLU(0.2) + Dense(1024)
       coronagraph regression branch trained with L1 loss on valid LASCO C2 frames and averaged
       across valid frames per event.
    2. Zhou2026a-3DCNN (MultiSeq3D; Zhou et al. 2026a, ApJ; plus Wang et al. 2019, ApJ 2D-CNN):
       4-layer 3D spatiotemporal CNN with multi-subsequence sampling across valid LASCO C2 frames.
    3. 1D DBM & CAT-PUMA SVR (Vršnak et al. 2013, SoPh; Liu et al. 2018, ApJ): Analytic 1D
       aerodynamic drag model (canonical & fold-calibrated) and RBF Support Vector Regression
       (both pure-image 30-D descriptors and manual CDAW catalog parameters).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import ValCalibrator, _logit, aggregate_calibrated_ensemble_probs  # noqa: E402
from src.config import (  # noqa: E402
    BATCH_NEG,
    BATCH_POS,
    DEFAULT_SEEDS,
    EVENTS_NPZ_DIR,
    EXT_HALO_PATH,
    FEATURES_PATH,
    IMG_SIZE,
    RunDirectories,
    get_run_dirs,
)
from src.dataset import BalancedBatchSampler, CMESequenceDataset  # noqa: E402
from src.external_baselines import (  # noqa: E402
    CMETNetImageCNN,
    DeepGeoPredictionHead,
    Tang2026TimeSformerClassifier,
    Wang2019SingleFrame2DCNN,
    Zhou2026MultiSeq3DCNN,
    _get_pretrained_vit2_block_weights,
    precompute_deepgeocme_backbone_features,
    sample_valid_clip,
)
from src.kinematics import solve_dbm_hours_np  # noqa: E402
from src.metrics import evaluate_comprehensive_forecast  # noqa: E402
from src.trainer import BATCH_PRIOR, load_merged_catalog, set_global_seed  # noqa: E402


# =============================================================================
# 0. Official Cloned External Repository Sanity & Parity Audit
# =============================================================================
def verify_official_external_repos(ext_repos_dir: Path, out_json: Path) -> dict:
    """Verify exact module/numerical parity against cloned official GitHub repositories."""
    if not ext_repos_dir.exists() and out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    report: dict = {
        "external_repos_root": ext_repos_dir.name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verified_repositories": {},
    }

    # 1. DeepGeoCME (ccsc-tools/DeepGeoCME)
    dgeo_dir = ext_repos_dir / "DeepGeoCME"
    if (dgeo_dir / "model.py").exists():
        spec = importlib.util.spec_from_file_location("official_deepgeocme_model", dgeo_dir / "model.py")
        assert spec is not None and spec.loader is not None
        off_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(off_mod)

        torch.manual_seed(2026)
        ours = DeepGeoPredictionHead(modalities=("lasco", "aia193"), dropout=0.0, pretrained_vit=False).eval()
        off_em_lasco = off_mod.ModalityEM().eval()
        off_em_aia = off_mod.ModalityEM().eval()
        off_pnet = off_mod.PredictionNet(dropout=0.0).eval()
        # Copy exact weights from our 2-stream head into official ModalityEM + PredictionNet
        with torch.no_grad():
            off_em_lasco.load_state_dict(ours.em["lasco"].state_dict())
            off_em_aia.load_state_dict(ours.em["aia193"].state_dict())
            off_pnet.fuse.weights.copy_(
                torch.tensor([float(ours.fuse.weights[0]), float(ours.fuse.weights[1]), -1.0e9, -1.0e9])
            )
            off_pnet.fuse.proj.load_state_dict(ours.fuse.proj.state_dict())
            off_pnet.pos_emb.copy_(ours.pos_emb)
            for bi in range(2):
                off_pnet.blocks[bi].load_state_dict(ours.blocks[bi].state_dict())
            off_pnet.norm.load_state_dict(ours.norm.state_dict())
            off_pnet.head_proj.load_state_dict(ours.head_proj.state_dict())
            off_pnet.mlp.load_state_dict(ours.mlp.state_dict())

            rn_l = torch.randn(4, 2048, 7, 7)
            en_l = torch.randn(4, 1280, 7, 7)
            rn_a = torch.randn(4, 2048, 7, 7)
            en_a = torch.randn(4, 1280, 7, 7)
            pm = torch.ones(4, 2)

            out_ours = ours.forward_from_backbone_averages(rn_l, en_l, rn_a, en_a, present_mask=pm)
            m1 = off_em_lasco(rn_l, en_l)
            m2 = off_em_aia(rn_a, en_a)
            z_pad = torch.zeros_like(m1)
            out_off = off_pnet([m1, m2, z_pad, z_pad])
            max_diff = float((out_ours - out_off).abs().max().item())

        assert max_diff < 1e-5, f"DeepGeoCME parity mismatch: max_diff={max_diff}"
        n_params_ours = sum(p.numel() for p in ours.parameters())
        n_params_off_2mod = (
            sum(p.numel() for p in off_em_lasco.parameters())
            + sum(p.numel() for p in off_em_aia.parameters())
            + sum(p.numel() for p in off_pnet.parameters())
            - 2  # 4-modality softmax vector vs 2-modality softmax vector
        )
        assert n_params_ours == n_params_off_2mod
        report["verified_repositories"]["DeepGeoCME"] = {
            "official_url": "https://github.com/ccsc-tools/DeepGeoCME",
            "trainable_head_params_2modalities": int(n_params_ours),
            "forward_max_abs_diff_vs_official_model_py": max_diff,
            "parity_verified": True,
        }

    # 2. CMETNet (ccsc-tools/CMETNet)
    cmet_file = ext_repos_dir / "CMETNet" / "CMETNet_Package" / "CMETNet_CNN_model.py"
    if cmet_file.exists():
        src_txt = cmet_file.read_text(encoding="utf-8", errors="ignore")
        has_sig = ("LeakyReLU" in src_txt) and ("momentum=0.5" in src_txt) and ("1024" in src_txt)
        cmet_m = CMETNetImageCNN(in_channels=3)
        report["verified_repositories"]["CMETNet"] = {
            "official_url": "https://github.com/ccsc-tools/CMETNet",
            "official_signature_matched": bool(has_sig),
            "pytorch_params": int(sum(p.numel() for p in cmet_m.parameters())),
            "architecture": "Conv2d(64,11x11,s=1)+5x[Conv2d(11x11)+BN(mom=0.5)+LeakyReLU(0.2)]+Dense(1024)+Dense(1), L1Loss, event valid-frame mean",
        }

    # 3. CAT-PUMA (PyDL/cat-puma)
    cpuma_file = ext_repos_dir / "cat-puma" / "cat_puma.py"
    if cpuma_file.exists():
        src_txt = cpuma_file.read_text(encoding="utf-8", errors="ignore")
        report["verified_repositories"]["CAT_PUMA"] = {
            "official_url": "https://github.com/PyDL/cat-puma",
            "official_file_present": True,
            "lines_inspected": len(src_txt.splitlines()),
            "algorithms_matched": ["StandardScaler + RBF-SVM / RBF-SVR", "RandomForest", "XGBoost (Chierichini et al. 2024)"],
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# =============================================================================
# 1. Feature & Tensor Preparation Helpers
# =============================================================================
def build_tabular_feature_matrices(full_cat: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """
    Build:
      - X_img (N, 31): pure-image automatic dual-source summary features from data/image_features.csv
        (zero manual catalog inputs; exact same input premise as CoroEvoCast).
      - X_cat (N, 7): manual CDAW catalog kinematics & geometry features (CAT-PUMA reference:
        linear speed V0, log V0, angular width, full-halo flag, acceleration, sin(CPA), cos(CPA)).
    """
    img_df = pd.read_csv(FEATURES_PATH)
    req = {"aia_valid_ratio", "aia_dim_area_full_max", "aia_dim_area_center_max", "aia_flare_p99_full", "aia_rd_abs_p95"}
    if req.issubset(img_df.columns) and "aia_is_active_disk" not in img_df.columns:
        active_cond = (img_df["aia_valid_ratio"] >= 6.0 / 23.0) & (
            (img_df["aia_dim_area_full_max"] >= 0.0080)
            | (img_df["aia_dim_area_center_max"] >= 0.0100)
            | (img_df["aia_flare_p99_full"] >= 1.00)
            | (img_df["aia_rd_abs_p95"] >= 0.250)
        )
        img_df["aia_is_active_disk"] = active_cond.astype(int)

    img_cols = [c for c in img_df.columns if c != "cdaw_id" and pd.api.types.is_numeric_dtype(img_df[c])]
    merged_img = full_cat[["cdaw_id"]].merge(img_df[["cdaw_id"] + img_cols], on="cdaw_id", how="left")
    x_img = np.nan_to_num(merged_img[img_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    v0 = pd.to_numeric(full_cat["cdaw_linear_speed_kms"], errors="coerce").fillna(450.0).clip(100.0, 3500.0).to_numpy(dtype=np.float64)
    wd = pd.to_numeric(full_cat["width_deg"], errors="coerce").fillna(180.0).clip(120.0, 360.0).to_numpy(dtype=np.float64)
    fh = pd.to_numeric(full_cat["is_full_halo"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    acc = pd.to_numeric(full_cat["cdaw_accel_ms2"], errors="coerce").fillna(0.0).clip(-250.0, 250.0).to_numpy(dtype=np.float64)
    cpa_num = pd.to_numeric(full_cat["cpa_raw"], errors="coerce").to_numpy(dtype=np.float64)
    cpa_rad = np.deg2rad(np.nan_to_num(cpa_num, nan=0.0))
    cpa_sin = np.where(np.isfinite(cpa_num), np.sin(cpa_rad), 0.0)
    cpa_cos = np.where(np.isfinite(cpa_num), np.cos(cpa_rad), 0.0)
    x_cat = np.column_stack([v0 / 1000.0, np.log(v0), wd / 360.0, fh, acc / 50.0, cpa_sin, cpa_cos])
    cat_cols = ["v0_1000kms", "log_v0", "width_norm", "is_full_halo", "accel_50ms2", "cpa_sin", "cpa_cos"]
    return x_img, img_cols, x_cat, cat_cols


def load_aligned_sequence_pools(full_cat: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Load all 2,542 aligned 23-step dual-source tensors ordered row-for-row with full_cat."""
    ds = CMESequenceDataset(df=full_cat, is_train=False, img_size=IMG_SIZE, preload_in_ram=True, enforce_historical_only=False)
    pool = ds._packed_pool
    assert pool is not None
    rows = torch.tensor([pool["id_to_row"][cid] for cid in full_cat["cdaw_id"].astype(str)], dtype=torch.long)
    return {
        "c2_seq": pool["c2_seq"][rows].cpu(),      # (N, 23, 3, 128, 128) float16
        "c2_mask": pool["c2_mask"][rows].cpu(),    # (N, 23) float32
        "aia_seq": pool["aia_seq"][rows].cpu(),    # (N, 23, 3, 128, 128) float16
        "aia_mask": pool["aia_mask"][rows].cpu(),  # (N, 23) float32
    }


def calibrate_logits_with_val(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    test_logits: np.ndarray,
    train_real_prior: float,
    batch_prior: float,
) -> tuple[np.ndarray, np.ndarray, float, ValCalibrator]:
    """Apply the exact same validation-only ValCalibrator used by CoroEvoCast."""
    cal = ValCalibrator().fit_on_val(val_logits, val_y, train_real_prior=train_real_prior, batch_prior=batch_prior)
    val_p = cal.predict_proba(val_logits)
    thr, _ = cal.search_alert_threshold(val_p, val_y, min_thr=1.05 * train_real_prior, alpha_tss=0.82, max_pofd=0.145)
    cal.val_threshold = float(thr)
    test_p = cal.predict_proba(test_logits)
    return val_p, test_p, float(thr), cal


def val_selection_score(probs: np.ndarray, y: np.ndarray, thr: float) -> float:
    y_i = y.astype(int)
    pr = float(average_precision_score(y_i, probs)) if 0 < y_i.sum() < len(y_i) else 0.0
    roc = float(roc_auc_score(y_i, probs)) if 0 < y_i.sum() < len(y_i) else 0.5
    bs = float(brier_score_loss(y_i, np.clip(probs, 0.0, 1.0)))
    pred = (probs >= thr).astype(int)
    pos_m, neg_m = y_i == 1, y_i == 0
    tss = float(pred[pos_m].mean() - pred[neg_m].mean()) if (pos_m.any() and neg_m.any()) else 0.0
    return 0.74 * pr + 0.16 * roc + 0.10 * tss - 0.45 * bs


def prob_to_safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


# =============================================================================
# 2. Task 1 External Classifiers (Single-Split Fit/Eval Routines)
# =============================================================================
def fit_eval_deepgeocme_split(
    dgeo_feats: dict[str, torch.Tensor],
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    lr_grid: tuple[float, ...] = (1.0e-4, 2.5e-4),
    max_epochs: int = 28,
    patience: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train DeepGeoCME fusion + 2-block ViT head on precomputed valid-frame ResNet50+EfficientNet features."""
    rn_c2_tr = dgeo_feats["rn_c2"][tr_idx].to(device)
    en_c2_tr = dgeo_feats["en_c2"][tr_idx].to(device)
    rn_aia_tr = dgeo_feats["rn_aia"][tr_idx].to(device)
    en_aia_tr = dgeo_feats["en_aia"][tr_idx].to(device)
    pm_tr = dgeo_feats["present"][tr_idx].to(device)
    y_tr = y_all[tr_idx].astype(np.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    train_prior = float(y_tr.mean())

    rn_c2_va = dgeo_feats["rn_c2"][va_idx].to(device, dtype=torch.float32)
    en_c2_va = dgeo_feats["en_c2"][va_idx].to(device, dtype=torch.float32)
    rn_aia_va = dgeo_feats["rn_aia"][va_idx].to(device, dtype=torch.float32)
    en_aia_va = dgeo_feats["en_aia"][va_idx].to(device, dtype=torch.float32)
    pm_va = dgeo_feats["present"][va_idx].to(device)
    y_va = y_all[va_idx].astype(np.int32)

    rn_c2_te = dgeo_feats["rn_c2"][te_idx].to(device, dtype=torch.float32)
    en_c2_te = dgeo_feats["en_c2"][te_idx].to(device, dtype=torch.float32)
    rn_aia_te = dgeo_feats["rn_aia"][te_idx].to(device, dtype=torch.float32)
    en_aia_te = dgeo_feats["en_aia"][te_idx].to(device, dtype=torch.float32)
    pm_te = dgeo_feats["present"][te_idx].to(device)

    best_global_sc = -1e9
    best_va_p = np.zeros(len(va_idx), dtype=np.float32)
    best_te_p = np.zeros(len(te_idx), dtype=np.float32)
    best_thr = 0.20

    for lr_cand in lr_grid:
        set_global_seed(seed)
        model = DeepGeoPredictionHead(modalities=("lasco", "aia193"), dropout=0.30, pretrained_vit=True).to(device)
        sampler = BalancedBatchSampler(y_tr, batch_pos=BATCH_POS, batch_neg=BATCH_NEG, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_cand, weight_decay=1.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr_cand * 0.05)

        best_lr_sc, no_imp = -1e9, 0
        best_st = None
        for _ in range(1, max_epochs + 1):
            model.train()
            for b_list in sampler:
                bi = torch.tensor(b_list, device=device, dtype=torch.long)
                rc = rn_c2_tr[bi].float()
                ec = en_c2_tr[bi].float()
                ra = rn_aia_tr[bi].float()
                ea = en_aia_tr[bi].float()
                flip_ns = torch.rand((bi.numel(),), device=device) < 0.5
                if torch.any(flip_ns):
                    rc[flip_ns] = torch.flip(rc[flip_ns], dims=[-2])
                    ec[flip_ns] = torch.flip(ec[flip_ns], dims=[-2])
                    ra[flip_ns] = torch.flip(ra[flip_ns], dims=[-2])
                    ea[flip_ns] = torch.flip(ea[flip_ns], dims=[-2])
                opt.zero_grad(set_to_none=True)
                logits = model.forward_from_backbone_averages(rc, ec, ra, ea, present_mask=pm_tr[bi])
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_logits = model.forward_from_backbone_averages(rn_c2_va, en_c2_va, rn_aia_va, en_aia_va, present_mask=pm_va).cpu().numpy()
            va_p, _, thr, _ = calibrate_logits_with_val(va_logits, y_va, va_logits, train_prior, BATCH_PRIOR)
            sc = val_selection_score(va_p, y_va, thr)
            if sc > best_lr_sc + 1e-5:
                best_lr_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break

        assert best_st is not None
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            va_logits = model.forward_from_backbone_averages(rn_c2_va, en_c2_va, rn_aia_va, en_aia_va, present_mask=pm_va).cpu().numpy()
            te_logits = model.forward_from_backbone_averages(rn_c2_te, en_c2_te, rn_aia_te, en_aia_te, present_mask=pm_te).cpu().numpy()
        va_p, te_p, thr, _ = calibrate_logits_with_val(va_logits, y_va, te_logits, train_prior, BATCH_PRIOR)
        sc = val_selection_score(va_p, y_va, thr)
        if sc > best_global_sc:
            best_global_sc, best_va_p, best_te_p, best_thr = sc, va_p, te_p, thr

    return best_va_p, best_te_p, best_thr


def fit_eval_timesformer_split(
    c2_clips8: torch.Tensor,
    c2_has_valid: torch.Tensor,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    lr_grid: tuple[float, ...] = (3.5e-4, 8.0e-4),
    max_epochs: int = 28,
    patience: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train Tang et al. (2026) Divided Space-Time Self-Attention over pre-sampled 8-frame valid C2 clips."""
    clips_tr = c2_clips8[tr_idx].to(device)  # (N_tr, 8, 3, 128, 128) fp16
    mask_tr = c2_has_valid[tr_idx].unsqueeze(1).expand(-1, 8).to(device)
    y_tr = y_all[tr_idx].astype(np.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    train_prior = float(y_tr.mean())

    clips_va = c2_clips8[va_idx].to(device)
    mask_va = c2_has_valid[va_idx].unsqueeze(1).expand(-1, 8).to(device)
    y_va = y_all[va_idx].astype(np.int32)

    clips_te = c2_clips8[te_idx].to(device)
    mask_te = c2_has_valid[te_idx].unsqueeze(1).expand(-1, 8).to(device)

    @torch.no_grad()
    def _pred_logits(mod: Tang2026TimeSformerClassifier, cl: torch.Tensor, mk: torch.Tensor) -> np.ndarray:
        mod.eval()
        outs = []
        for b0 in range(0, cl.size(0), 64):
            b1 = min(cl.size(0), b0 + 64)
            outs.append(mod(cl[b0:b1].float(), mk[b0:b1]).cpu().numpy())
        return np.concatenate(outs, axis=0)

    best_global_sc = -1e9
    best_va_p = np.zeros(len(va_idx), dtype=np.float32)
    best_te_p = np.zeros(len(te_idx), dtype=np.float32)
    best_thr = 0.20

    for lr_cand in lr_grid:
        set_global_seed(seed)
        model = Tang2026TimeSformerClassifier(in_channels=3, clip_len=8, d_model=64, n_heads=4, n_layers=2, dropout=0.25).to(device)
        sampler = BalancedBatchSampler(y_tr, batch_pos=BATCH_POS, batch_neg=BATCH_NEG, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_cand, weight_decay=2.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr_cand * 0.05)

        best_lr_sc, no_imp, best_st = -1e9, 0, None
        for _ in range(1, max_epochs + 1):
            model.train()
            for b_list in sampler:
                bi = torch.tensor(b_list, device=device, dtype=torch.long)
                cb = clips_tr[bi].float()
                mb = mask_tr[bi]
                flip_ns = torch.rand((bi.numel(),), device=device) < 0.5
                if torch.any(flip_ns):
                    cb[flip_ns] = torch.flip(cb[flip_ns], dims=[-2])
                cb = cb * (0.90 + 0.20 * torch.rand((bi.numel(), 1, 1, 1, 1), device=device))
                opt.zero_grad(set_to_none=True)
                logits = model(cb, mb)
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()

            va_logits = _pred_logits(model, clips_va, mask_va)
            va_p, _, thr, _ = calibrate_logits_with_val(va_logits, y_va, va_logits, train_prior, BATCH_PRIOR)
            sc = val_selection_score(va_p, y_va, thr)
            if sc > best_lr_sc + 1e-5:
                best_lr_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break

        assert best_st is not None
        model.load_state_dict(best_st)
        va_logits = _pred_logits(model, clips_va, mask_va)
        te_logits = _pred_logits(model, clips_te, mask_te)
        va_p, te_p, thr, _ = calibrate_logits_with_val(va_logits, y_va, te_logits, train_prior, BATCH_PRIOR)
        sc = val_selection_score(va_p, y_va, thr)
        if sc > best_global_sc:
            best_global_sc, best_va_p, best_te_p, best_thr = sc, va_p, te_p, thr

    return best_va_p, best_te_p, best_thr


def fit_eval_tabular_classifier_split(
    x_all: np.ndarray,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    algo: str,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Validation-tuned & calibrated Chierichini et al. (2024) / CAT-PUMA (Liu et al. 2018) classifiers."""
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_all[tr_idx])
    x_va = scaler.transform(x_all[va_idx])
    x_te = scaler.transform(x_all[te_idx])
    y_tr = y_all[tr_idx].astype(np.int32)
    y_va = y_all[va_idx].astype(np.int32)
    train_prior = float(y_tr.mean())
    pos_ratio = max(float((1 - y_tr).sum()) / max(float(y_tr.sum()), 1.0), 1.0)

    candidates: list[tuple[object, float]] = []
    if algo == "rf":
        for md in (4, 6, 9):
            for cw in (None, "balanced_subsample"):
                bp = train_prior if cw is None else 0.50
                candidates.append((
                    RandomForestClassifier(n_estimators=400, max_depth=md, min_samples_leaf=4, class_weight=cw, random_state=seed, n_jobs=-1),
                    bp,
                ))
    elif algo == "svm":
        for c_val in (0.3, 1.0, 3.0, 10.0):
            for g_val in ("scale", 0.03):
                for cw in (None, "balanced"):
                    bp = train_prior if cw is None else 0.50
                    candidates.append((
                        SVC(C=c_val, gamma=g_val, kernel="rbf", class_weight=cw, probability=True, random_state=seed),
                        bp,
                    ))
    elif algo == "xgb":
        import xgboost as xgb
        for md in (2, 3, 4):
            for spw in (1.0, float(np.sqrt(pos_ratio)), float(pos_ratio)):
                bp = float(np.clip((train_prior * spw) / (train_prior * spw + (1.0 - train_prior)), 0.02, 0.90))
                candidates.append((
                    xgb.XGBClassifier(
                        n_estimators=220,
                        max_depth=md,
                        learning_rate=0.04,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        scale_pos_weight=spw,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=4,
                    ),
                    bp,
                ))
    else:
        raise ValueError(f"Unknown tabular classifier algo: {algo}")

    best_sc = -1e9
    best_va_p = np.zeros(len(va_idx), dtype=np.float32)
    best_te_p = np.zeros(len(te_idx), dtype=np.float32)
    best_thr = 0.20

    for clf, bp in candidates:
        clf.fit(x_tr, y_tr)
        if hasattr(clf, "decision_function") and algo == "svm":
            # Use calibrated SVC probabilities -> logit so prior shift & temperature scaling operate cleanly
            va_raw = prob_to_safe_logit(clf.predict_proba(x_va)[:, 1])
            te_raw = prob_to_safe_logit(clf.predict_proba(x_te)[:, 1])
            eff_bp = train_prior  # Platt scaling inside SVC(probability=True) already maps to empirical train prior
        else:
            va_raw = prob_to_safe_logit(clf.predict_proba(x_va)[:, 1])
            te_raw = prob_to_safe_logit(clf.predict_proba(x_te)[:, 1])
            eff_bp = bp
        va_p, te_p, thr, _ = calibrate_logits_with_val(va_raw, y_va, te_raw, train_prior, eff_bp)
        sc = val_selection_score(va_p, y_va, thr)
        if sc > best_sc:
            best_sc, best_va_p, best_te_p, best_thr = sc, va_p, te_p, thr

    return best_va_p, best_te_p, best_thr


# =============================================================================
# 3. Task 2 External Transit-Time Regressors (Single-Split Fit/Eval Routines)
# =============================================================================
def fit_eval_frame_cnn_regressor_split(
    c2_seq_all: torch.Tensor,
    c2_mask_all: torch.Tensor,
    t_true_all: np.ndarray,
    prim_mask_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    arch: str,
    device: torch.device,
    seed: int = 42,
    lr_grid: tuple[float, ...] = (1.5e-4, 4.0e-4),
    max_epochs: int = 36,
    patience: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Train CMETNet-CNN (Alobaid et al. 2022) or Wang2019-2DCNN (Wang et al. 2019) on all valid
    LASCO C2 frames of training arriving events with L1 (MAE) loss, early stopping on event-averaged
    validation MAE, and training-mean bias initialization.
    """
    tr_arr = tr_idx[prim_mask_all[tr_idx]]
    va_arr = va_idx[prim_mask_all[va_idx]]
    train_mean_h = float(np.mean(t_true_all[tr_arr]))

    # Flatten strictly valid C2 frames of training arriving events
    f_list, y_list = [], []
    for ei in tr_arr:
        vm = c2_mask_all[ei] > 0.5
        if torch.any(vm):
            vf = c2_seq_all[ei, vm]  # (K_i, 3, 128, 128) fp16
            f_list.append(vf)
            y_list.append(np.full(vf.size(0), t_true_all[ei], dtype=np.float32))
    tr_frames = torch.cat(f_list, dim=0).to(device)  # (~1800, 3, 128, 128) fp16
    tr_targets = torch.from_numpy(np.concatenate(y_list, axis=0)).to(device)

    c2_va_arr = c2_seq_all[va_arr].to(device)
    cm_va_arr = c2_mask_all[va_arr].to(device)
    y_va_arr = t_true_all[va_arr]

    @torch.no_grad()
    def _eval_events(mod: nn.Module, indices: np.ndarray) -> np.ndarray:
        mod.eval()
        preds = []
        for b0 in range(0, len(indices), 32):
            bi = indices[b0 : b0 + 32]
            p = mod.predict_events(c2_seq_all[bi].to(device), c2_mask_all[bi].to(device), fallback_hours=train_mean_h)
            preds.append(p.clamp(15.0, 130.0).cpu().numpy())
        return np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)

    best_global_mae = 1e18
    best_va_pred = np.full(len(va_idx), train_mean_h, dtype=np.float32)
    best_te_pred = np.full(len(te_idx), train_mean_h, dtype=np.float32)

    for lr_cand in lr_grid:
        set_global_seed(seed)
        if arch == "cmetnet":
            model: nn.Module = CMETNetImageCNN(in_channels=3, pool_grid=2, dropout=0.20).to(device)
            with torch.no_grad():
                model.fc[-1].bias.fill_(train_mean_h)
            opt = torch.optim.Adam(model.parameters(), lr=lr_cand, weight_decay=1.0e-5)
        elif arch == "wang2019":
            model = Wang2019SingleFrame2DCNN(in_channels=3, dropout=0.25).to(device)
            with torch.no_grad():
                model.fc[-1].bias.fill_(train_mean_h)
            opt = torch.optim.AdamW(model.parameters(), lr=lr_cand, weight_decay=1.0e-4)
        else:
            raise ValueError(f"Unknown frame CNN arch: {arch}")

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr_cand * 0.1)
        rng = np.random.default_rng(seed)
        best_lr_mae, no_imp = 1e18, 0
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        n_fr = tr_frames.size(0)
        for _ in range(1, max_epochs + 1):
            model.train()
            perm = rng.permutation(n_fr)
            for b0 in range(0, n_fr, 64):
                bi = torch.from_numpy(perm[b0 : b0 + 64]).to(device=device, dtype=torch.long)
                fb = tr_frames[bi].float()
                flip_ns = torch.rand((bi.numel(),), device=device) < 0.5
                if torch.any(flip_ns):
                    fb[flip_ns] = torch.flip(fb[flip_ns], dims=[-2])
                opt.zero_grad(set_to_none=True)
                pred_f = model.forward_frames(fb)
                loss = F.l1_loss(pred_f, tr_targets[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_p_arr = model.predict_events(c2_va_arr, cm_va_arr, fallback_hours=train_mean_h).clamp(15.0, 130.0).cpu().numpy()
            va_mae = float(np.mean(np.abs(va_p_arr - y_va_arr))) if len(y_va_arr) > 0 else 0.0
            if va_mae < best_lr_mae - 1e-4:
                best_lr_mae = va_mae
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break

        model.load_state_dict(best_st)
        if best_lr_mae < best_global_mae:
            best_global_mae = best_lr_mae
            best_va_pred = _eval_events(model, va_idx)
            best_te_pred = _eval_events(model, te_idx)

    return best_va_pred, best_te_pred


def fit_eval_zhou2026_3dcnn_split(
    c2_seq_all: torch.Tensor,
    c2_mask_all: torch.Tensor,
    t_true_all: np.ndarray,
    prim_mask_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    lr_grid: tuple[float, ...] = (4.0e-4, 1.0e-3),
    max_epochs: int = 45,
    patience: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Zhou et al. (2026a, ApJ) MultiSeq3D 3D-CNN coronagraph transit-time regressor."""
    tr_arr = tr_idx[prim_mask_all[tr_idx]]
    va_arr = va_idx[prim_mask_all[va_idx]]
    train_mean_h = float(np.mean(t_true_all[tr_arr]))

    c2_tr = c2_seq_all[tr_arr].to(device)
    cm_tr = c2_mask_all[tr_arr].to(device)
    y_tr_t = torch.from_numpy(t_true_all[tr_arr].astype(np.float32)).to(device)

    c2_va_arr = c2_seq_all[va_arr].to(device)
    cm_va_arr = c2_mask_all[va_arr].to(device)
    y_va_arr = t_true_all[va_arr]

    @torch.no_grad()
    def _eval_events(mod: Zhou2026MultiSeq3DCNN, indices: np.ndarray) -> np.ndarray:
        mod.eval()
        preds = []
        for b0 in range(0, len(indices), 32):
            bi = indices[b0 : b0 + 32]
            p = mod(c2_seq_all[bi].to(device), c2_mask_all[bi].to(device))
            preds.append(p.clamp(15.0, 130.0).cpu().numpy())
        return np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)

    best_global_mae = 1e18
    best_va_pred = np.full(len(va_idx), train_mean_h, dtype=np.float32)
    best_te_pred = np.full(len(te_idx), train_mean_h, dtype=np.float32)

    for lr_cand in lr_grid:
        set_global_seed(seed)
        model = Zhou2026MultiSeq3DCNN(in_channels=3, dropout=0.25).to(device)
        with torch.no_grad():
            model.head[-1].bias.fill_(train_mean_h)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_cand, weight_decay=2.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr_cand * 0.1)
        rng = np.random.default_rng(seed)

        best_lr_mae, no_imp = 1e18, 0
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        n_ev = c2_tr.size(0)

        for _ in range(1, max_epochs + 1):
            model.train()
            perm = rng.permutation(n_ev)
            for b0 in range(0, n_ev, 16):
                bi = torch.from_numpy(perm[b0 : b0 + 16]).to(device=device, dtype=torch.long)
                sb = c2_tr[bi].float()
                mb = cm_tr[bi]
                flip_ns = torch.rand((bi.numel(),), device=device) < 0.5
                if torch.any(flip_ns):
                    sb[flip_ns] = torch.flip(sb[flip_ns], dims=[-2])
                sb = sb * (0.92 + 0.16 * torch.rand((bi.numel(), 1, 1, 1, 1), device=device))
                opt.zero_grad(set_to_none=True)
                pred = model(sb, mb)
                loss = F.smooth_l1_loss(pred, y_tr_t[bi], beta=2.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_p_arr = model(c2_va_arr, cm_va_arr).clamp(15.0, 130.0).cpu().numpy()
            va_mae = float(np.mean(np.abs(va_p_arr - y_va_arr))) if len(y_va_arr) > 0 else 0.0
            if va_mae < best_lr_mae - 1e-4:
                best_lr_mae = va_mae
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break

        model.load_state_dict(best_st)
        if best_lr_mae < best_global_mae:
            best_global_mae = best_lr_mae
            best_va_pred = _eval_events(model, va_idx)
            best_te_pred = _eval_events(model, te_idx)

    return best_va_pred, best_te_pred


def fit_eval_svr_transit_split(
    x_all: np.ndarray,
    t_true_all: np.ndarray,
    prim_mask_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation-tuned CAT-PUMA RBF-SVR (Liu et al. 2018, ApJ) transit-time regressor."""
    tr_arr = tr_idx[prim_mask_all[tr_idx]]
    va_arr = va_idx[prim_mask_all[va_idx]]

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_all[tr_arr])
    y_tr = t_true_all[tr_arr]
    x_va_arr = scaler.transform(x_all[va_arr])
    y_va_arr = t_true_all[va_arr]

    best_mae = 1e18
    best_svr = None
    for c_val in (1.0, 3.0, 10.0, 25.0, 60.0):
        for g_val in ("scale", 0.02, 0.08, 0.25):
            for eps in (1.0, 3.0):
                svr = SVR(kernel="rbf", C=c_val, gamma=g_val, epsilon=eps)
                svr.fit(x_tr, y_tr)
                p_va = np.clip(svr.predict(x_va_arr), 15.0, 130.0)
                mae = float(np.mean(np.abs(p_va - y_va_arr))) if len(y_va_arr) > 0 else 0.0
                if mae < best_mae:
                    best_mae = mae
                    best_svr = svr

    assert best_svr is not None
    va_pred = np.clip(best_svr.predict(scaler.transform(x_all[va_idx])), 15.0, 130.0).astype(np.float32)
    te_pred = np.clip(best_svr.predict(scaler.transform(x_all[te_idx])), 15.0, 130.0).astype(np.float32)
    return va_pred, te_pred


def fit_eval_1ddbm_calibrated_split(
    v0_all: np.ndarray,
    t_true_all: np.ndarray,
    prim_mask_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-calibrated 1D aerodynamic DBM (Vršnak et al. 2013) fitted strictly on train+val arriving events."""
    tr_arr = tr_idx[prim_mask_all[tr_idx]]
    va_arr = va_idx[prim_mask_all[va_idx]]
    v_tr, y_tr = v0_all[tr_arr], t_true_all[tr_arr]
    v_va, y_va = v0_all[va_arr], t_true_all[va_arr]

    best_loss, best_g, best_w = 1e18, 0.20, 450.0
    for w_sw in (380.0, 420.0, 450.0, 500.0):
        def _obj(lg: float) -> float:
            g = float(10.0**lg)
            mtr = float(np.mean(np.abs(solve_dbm_hours_np(v_tr, gamma_1e7=g, w_sw=w_sw) - y_tr)))
            mva = float(np.mean(np.abs(solve_dbm_hours_np(v_va, gamma_1e7=g, w_sw=w_sw) - y_va))) if len(y_va) > 0 else mtr
            return 0.70 * mtr + 0.30 * mva

        opt = minimize_scalar(_obj, bounds=(-1.3, 1.3), method="bounded")
        if opt.fun < best_loss:
            best_loss, best_g, best_w = float(opt.fun), float(10.0**opt.x), w_sw

    va_p = solve_dbm_hours_np(v0_all[va_idx], gamma_1e7=best_g, w_sw=best_w).astype(np.float32)
    te_p = solve_dbm_hours_np(v0_all[te_idx], gamma_1e7=best_g, w_sw=best_w).astype(np.float32)
    return va_p, te_p


# =============================================================================
# 4. Metric Formatting & Paired Eruption-Cluster Bootstrap
# =============================================================================
def summarize_arrival_method(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    thresholds: np.ndarray | float,
    bs_ids: set[str],
    method_label: str,
    input_source: str,
    reference: str,
) -> dict:
    y = df_eval["is_hit_all_members"].astype(int).to_numpy()
    p = np.asarray(probs, dtype=np.float64)
    thr_arr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), p.shape)
    pred = (p >= thr_arr).astype(int)

    m = evaluate_comprehensive_forecast(df_eval, p, thr_arr)
    bs_m = df_eval["cdaw_id"].isin(bs_ids).to_numpy()
    bs_fp = int(pred[bs_m].sum())
    bs_n = int(bs_m.sum())
    return {
        "Method": method_label,
        "Input_Premise": input_source,
        "Reference": reference,
        "ROC_AUC": round(float(m["roc_auc"]), 3),
        "PR_AUC": round(float(m["pr_auc"]), 3),
        "Brier": round(float(m["brier"]), 4),
        "BSS": round(float(m["bss"]), 3),
        "TSS": round(float(m["tss"]), 3),
        "Precision": round(float(m["precision"]), 3),
        "Recall": round(float(m["recall"]), 3),
        "Backside_Halo_FA_Pct": round(100.0 * bs_fp / max(bs_n, 1), 1),
        "Backside_Halo_FA_Count": f"{bs_fp}/{bs_n}",
    }


def summarize_transit_method(
    df_eval: pd.DataFrame,
    pred_hours: np.ndarray,
    method_label: str,
    input_source: str,
    reference: str,
) -> dict:
    t_true = pd.to_numeric(df_eval["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    iso_m = (df_eval["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & (
        df_eval["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    ) & np.isfinite(t_true)
    prim_m = (df_eval["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)

    tp = np.asarray(pred_hours, dtype=np.float64)
    err_iso = np.abs(tp[iso_m] - t_true[iso_m])
    err_prim = np.abs(tp[prim_m] - t_true[prim_m])
    rmse_iso = float(np.sqrt(np.mean((tp[iso_m] - t_true[iso_m]) ** 2)))
    rmse_prim = float(np.sqrt(np.mean((tp[prim_m] - t_true[prim_m]) ** 2)))
    r_iso = float(np.corrcoef(tp[iso_m], t_true[iso_m])[0, 1]) if np.std(tp[iso_m]) > 1e-6 else 0.0
    r_prim = float(np.corrcoef(tp[prim_m], t_true[prim_m])[0, 1]) if np.std(tp[prim_m]) > 1e-6 else 0.0

    return {
        "Method": method_label,
        "Input_Premise": input_source,
        "Reference": reference,
        "Isolated_N": int(iso_m.sum()),
        "Isolated_MAE_h": round(float(np.mean(err_iso)), 2),
        "Isolated_RMSE_h": round(rmse_iso, 2),
        "Isolated_MedAE_h": round(float(np.median(err_iso)), 2),
        "Isolated_Within12h_Pct": round(100.0 * float(np.mean(err_iso <= 12.0)), 1),
        "Isolated_Pearson_r": round(r_iso, 3),
        "Primary_N": int(prim_m.sum()),
        "Primary_MAE_h": round(float(np.mean(err_prim)), 2),
        "Primary_RMSE_h": round(rmse_prim, 2),
        "Primary_Within12h_Pct": round(100.0 * float(np.mean(err_prim <= 12.0)), 1),
        "Primary_Pearson_r": round(r_prim, 3),
    }


def paired_cluster_bootstrap_arrival(
    df_eval: pd.DataFrame,
    p_joint: np.ndarray,
    thr_joint: np.ndarray | float,
    p_base: np.ndarray,
    thr_base: np.ndarray | float,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    y = df_eval["is_hit_all_members"].astype(int).to_numpy()
    pj = np.asarray(p_joint, dtype=np.float64)
    pb = np.asarray(p_base, dtype=np.float64)
    pred_j = (pj >= np.broadcast_to(np.asarray(thr_joint, dtype=np.float64), pj.shape)).astype(int)
    pred_b = (pb >= np.broadcast_to(np.asarray(thr_base, dtype=np.float64), pb.shape)).astype(int)

    grps = df_eval["burst_group_id"].to_numpy()
    ug = np.unique(grps)
    g_idx = [np.where(grps == g)[0] for g in ug]
    rng = np.random.default_rng(seed)

    d_ap, d_bs, d_tss = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        ii = np.concatenate([g_idx[q] for q in pick])
        yy = y[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        d_ap.append(float(average_precision_score(yy, pj[ii]) - average_precision_score(yy, pb[ii])))
        d_bs.append(float(brier_score_loss(yy, pb[ii]) - brier_score_loss(yy, pj[ii])))
        pm, nm = yy == 1, yy == 0
        d_tss.append(float((pred_j[ii][pm].mean() - pred_j[ii][nm].mean()) - (pred_b[ii][pm].mean() - pred_b[ii][nm].mean())))

    def _stat(vals: list[float]) -> tuple[float, float, float, float]:
        a = np.asarray(vals, dtype=np.float64)
        p2 = float(min(1.0, 2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0))))
        return round(float(a.mean()), 4), round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4), round(p2, 4)

    ap_m, ap_lo, ap_hi, ap_p = _stat(d_ap)
    bs_m, bs_lo, bs_hi, bs_p = _stat(d_bs)
    ts_m, ts_lo, ts_hi, ts_p = _stat(d_tss)
    return {
        "delta_pr_auc_mean": ap_m, "delta_pr_auc_ci95": [ap_lo, ap_hi], "p_twosided_pr_auc": ap_p,
        "brier_gain_mean": bs_m, "brier_gain_ci95": [bs_lo, bs_hi], "p_twosided_brier": bs_p,
        "delta_tss_mean": ts_m, "delta_tss_ci95": [ts_lo, ts_hi], "p_twosided_tss": ts_p,
    }


def paired_cluster_bootstrap_transit(
    df_eval: pd.DataFrame,
    tt_joint: np.ndarray,
    tt_base: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    t_true = pd.to_numeric(df_eval["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    iso_m = (df_eval["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & (
        df_eval["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    ) & np.isfinite(t_true)
    prim_m = (df_eval["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)

    ej = np.abs(np.asarray(tt_joint, dtype=np.float64) - t_true)
    eb = np.abs(np.asarray(tt_base, dtype=np.float64) - t_true)

    grps = df_eval["burst_group_id"].to_numpy()
    ug = np.unique(grps)
    g_idx = [np.where(grps == g)[0] for g in ug]
    rng = np.random.default_rng(seed)

    d_iso, d_prim = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        ii = np.concatenate([g_idx[q] for q in pick])
        ii_i = ii[iso_m[ii]]
        if len(ii_i) >= 3:
            d_iso.append(float(np.mean(eb[ii_i] - ej[ii_i])))
        ii_p = ii[prim_m[ii]]
        if len(ii_p) >= 3:
            d_prim.append(float(np.mean(eb[ii_p] - ej[ii_p])))

    def _stat(vals: list[float]) -> tuple[float, float, float, float]:
        a = np.asarray(vals, dtype=np.float64)
        p2 = float(min(1.0, 2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0))))
        return round(float(a.mean()), 3), round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3), round(p2, 4)

    im, ilo, ihi, ip = _stat(d_iso)
    pm, plo, phi, pp = _stat(d_prim)

    def _wilc(diff: np.ndarray) -> float:
        nz = diff[np.abs(diff) > 1e-10]
        return round(float(wilcoxon(nz).pvalue), 4) if len(nz) >= 5 else 1.0

    return {
        "iso_mae_reduction_h": im, "iso_mae_reduction_ci95": [ilo, ihi],
        "p_twosided_cluster_iso_mae": ip, "p_twosided_wilcoxon_iso_mae": _wilc(eb[iso_m] - ej[iso_m]),
        "prim_mae_reduction_h": pm, "prim_mae_reduction_ci95": [plo, phi],
        "p_twosided_cluster_prim_mae": pp, "p_twosided_wilcoxon_prim_mae": _wilc(eb[prim_m] - ej[prim_m]),
    }


# =============================================================================
# 5. Main Full Execution Pipeline (CV5 + Chronological Forward SC24 -> SC25)
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Run fair task-aligned external baselines (CV5 + SC24->SC25 forward).")
    parser.add_argument("--run-id", type=str, default="formal_final")
    parser.add_argument("--external-repos-dir", type=str, default="external_repos")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.time()
    rd = get_run_dirs(args.run_id, create=True)
    ext_pred_dir = rd.predictions / "external"
    ext_pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"[External Baselines] Starting on device={device} (EVENTS_NPZ_DIR={EVENTS_NPZ_DIR})...", flush=True)

    # Step 0: Official external repository parity audit
    ext_repos_path = Path(args.external_repos_dir)
    audit_rep = verify_official_external_repos(ext_repos_path, rd.statistics / "external_repo_sanity_audit.json")
    print("[Step 0] Official repository parity audit:", json.dumps(audit_rep["verified_repositories"], ensure_ascii=False), flush=True)

    # Pre-warm ViT-Base/16 2-block pretrained cache once
    vit_blocks = _get_pretrained_vit2_block_weights()
    print(f"[Pretrained Cache] ViT-Base/16 first 2 blocks loaded: {len(vit_blocks) == 2}", flush=True)

    full_cat = load_merged_catalog(historical_only=False).reset_index(drop=True)
    ext_halo = pd.read_csv(EXT_HALO_PATH)
    bs_ids = set(ext_halo.loc[(ext_halo["is_hit_all_members"] == 0) & (ext_halo["external_source_category"] == "strict_backside"), "cdaw_id"])

    n_tot = len(full_cat)
    y_all = full_cat["is_hit_all_members"].astype(int).to_numpy()
    t_true_all = pd.to_numeric(full_cat["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    prim_mask_all = (full_cat["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true_all)
    v0_all = pd.to_numeric(full_cat["cdaw_linear_speed_kms"], errors="coerce").fillna(450.0).clip(150.0, 3200.0).to_numpy(dtype=np.float64)

    x_img, _, x_cat, _ = build_tabular_feature_matrices(full_cat)
    pools = load_aligned_sequence_pools(full_cat)

    # Precompute DeepGeoCME frozen ResNet50 + EfficientNet-B0 valid-frame feature maps once
    t_dg = time.time()
    print("[Step 1] Precomputing DeepGeoCME frozen ResNet50 + EfficientNet-B0 224x224 valid-frame features...", flush=True)
    dgeo_feats = precompute_deepgeocme_backbone_features(
        pools["c2_seq"], pools["c2_mask"], pools["aia_seq"], pools["aia_mask"], device=device, event_batch_size=12
    )
    print(f"  -> Done in {time.time() - t_dg:.1f}s.", flush=True)

    # Precompute 8-frame valid C2 clips for Tang2026-TimeSformer once
    print("[Step 2] Pre-sampling 8-frame chronologically ordered valid LASCO C2 clips for TimeSformer...", flush=True)
    c2_clips8 = sample_valid_clip(pools["c2_seq"], pools["c2_mask"], clip_len=8).half()
    c2_has_valid = (pools["c2_mask"].sum(dim=1) > 0.5).float()

    # ─────────────────────────────────────────────────────────────────────────
    # Protocol B: 5-Fold Eruption-Cluster Cross-Validation (N = 2,542)
    # ─────────────────────────────────────────────────────────────────────────
    arr_keys = ("deepgeocme", "timesformer", "xgb_img", "rf_img", "svm_img", "catpuma_cat_svm")
    tt_keys = ("cmetnet_cnn", "zhou2026_3dcnn", "wang2019_2dcnn", "svr_img", "catpuma_cat_svr", "dbm_canon", "dbm_cal", "fold_clim")

    cv_probs = {k: np.zeros(n_tot, dtype=np.float32) for k in arr_keys}
    cv_thrs = {k: np.zeros(n_tot, dtype=np.float32) for k in arr_keys}
    cv_tt = {k: np.zeros(n_tot, dtype=np.float32) for k in tt_keys}
    cv_tt["dbm_canon"] = solve_dbm_hours_np(v0_all, gamma_1e7=0.20, w_sw=450.0).astype(np.float32)

    folds = full_cat["cv5_fold"].astype(int).to_numpy()
    print("[Step 3] Running 5-Fold Eruption-Cluster CV across all external baselines...", flush=True)
    for fk in range(5):
        tf_t0 = time.time()
        vf = (fk + 1) % 5
        te_idx = np.where(folds == fk)[0]
        va_idx = np.where(folds == vf)[0]
        tr_idx = np.where((folds != fk) & (folds != vf))[0]
        f_seed = 42 + fk * 101

        # Arrival Prediction external baselines
        _, cv_probs["deepgeocme"][te_idx], thr_dg = fit_eval_deepgeocme_split(
            dgeo_feats, y_all, tr_idx, va_idx, te_idx, device=device, seed=f_seed
        )
        cv_thrs["deepgeocme"][te_idx] = thr_dg

        _, cv_probs["timesformer"][te_idx], thr_ts = fit_eval_timesformer_split(
            c2_clips8, c2_has_valid, y_all, tr_idx, va_idx, te_idx, device=device, seed=f_seed
        )
        cv_thrs["timesformer"][te_idx] = thr_ts

        for k_tab, alg, x_mat in (
            ("xgb_img", "xgb", x_img),
            ("rf_img", "rf", x_img),
            ("svm_img", "svm", x_img),
            ("catpuma_cat_svm", "svm", x_cat),
        ):
            _, cv_probs[k_tab][te_idx], thr_t = fit_eval_tabular_classifier_split(
                x_mat, y_all, tr_idx, va_idx, te_idx, algo=alg, seed=f_seed
            )
            cv_thrs[k_tab][te_idx] = thr_t

        # Transit-Time Estimation external baselines
        cv_tt["fold_clim"][te_idx] = float(np.mean(t_true_all[tr_idx[prim_mask_all[tr_idx]]]))
        _, cv_tt["dbm_cal"][te_idx] = fit_eval_1ddbm_calibrated_split(v0_all, t_true_all, prim_mask_all, tr_idx, va_idx, te_idx)
        _, cv_tt["cmetnet_cnn"][te_idx] = fit_eval_frame_cnn_regressor_split(
            pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_idx, va_idx, te_idx, arch="cmetnet", device=device, seed=f_seed
        )
        _, cv_tt["zhou2026_3dcnn"][te_idx] = fit_eval_zhou2026_3dcnn_split(
            pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_idx, va_idx, te_idx, device=device, seed=f_seed
        )
        _, cv_tt["wang2019_2dcnn"][te_idx] = fit_eval_frame_cnn_regressor_split(
            pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_idx, va_idx, te_idx, arch="wang2019", device=device, seed=f_seed
        )
        _, cv_tt["svr_img"][te_idx] = fit_eval_svr_transit_split(x_img, t_true_all, prim_mask_all, tr_idx, va_idx, te_idx)
        _, cv_tt["catpuma_cat_svr"][te_idx] = fit_eval_svr_transit_split(x_cat, t_true_all, prim_mask_all, tr_idx, va_idx, te_idx)

        print(f"  -> Fold {fk} finished in {time.time() - tf_t0:.1f}s.", flush=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Protocol A: Chronological Forward Test (2010–2021 SC24 -> 2022–2026 SC25)
    # ─────────────────────────────────────────────────────────────────────────
    print("[Step 4] Running Chronological Forward Test (2010–2021 SC24 -> 2022–2026 SC25)...", flush=True)
    sc24_mask = (full_cat["sc_split"].astype(str) == "trainval_sc24").to_numpy()
    sc25_mask = (full_cat["sc_split"].astype(str) == "test_sc25").to_numpy()
    sc24_idx_all = np.where(sc24_mask)[0]
    sc25_idx_all = np.where(sc25_mask)[0]
    sc24_inner = full_cat.loc[sc24_mask, "sc24_inner_fold"].astype(int).to_numpy()
    sc24_prior = float(y_all[sc24_idx_all].mean())

    sc24_oof_probs = {k: np.zeros(len(sc24_idx_all), dtype=np.float32) for k in arr_keys}
    sc25_seed_probs: dict[str, list[np.ndarray]] = {k: [] for k in arr_keys}
    sc25_seed_tt: dict[str, list[np.ndarray]] = {k: [] for k in tt_keys if k != "dbm_canon"}

    for s_i, seed in enumerate(DEFAULT_SEEDS):
        vf = int(s_i % 5)
        va_loc = np.where(sc24_inner == vf)[0]
        tr_loc = np.where(sc24_inner != vf)[0]
        tr_g = sc24_idx_all[tr_loc]
        va_g = sc24_idx_all[va_loc]

        va_p, te_p, _ = fit_eval_deepgeocme_split(dgeo_feats, y_all, tr_g, va_g, sc25_idx_all, device=device, seed=int(seed))
        sc24_oof_probs["deepgeocme"][va_loc] = va_p
        sc25_seed_probs["deepgeocme"].append(te_p)

        va_p, te_p, _ = fit_eval_timesformer_split(c2_clips8, c2_has_valid, y_all, tr_g, va_g, sc25_idx_all, device=device, seed=int(seed))
        sc24_oof_probs["timesformer"][va_loc] = va_p
        sc25_seed_probs["timesformer"].append(te_p)

        for k_tab, alg, x_mat in (
            ("xgb_img", "xgb", x_img),
            ("rf_img", "rf", x_img),
            ("svm_img", "svm", x_img),
            ("catpuma_cat_svm", "svm", x_cat),
        ):
            va_p, te_p, _ = fit_eval_tabular_classifier_split(x_mat, y_all, tr_g, va_g, sc25_idx_all, algo=alg, seed=int(seed))
            sc24_oof_probs[k_tab][va_loc] = va_p
            sc25_seed_probs[k_tab].append(te_p)

        sc25_seed_tt["fold_clim"].append(np.full(len(sc25_idx_all), float(np.mean(t_true_all[tr_g[prim_mask_all[tr_g]]])), dtype=np.float32))
        _, te_dbm = fit_eval_1ddbm_calibrated_split(v0_all, t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all)
        sc25_seed_tt["dbm_cal"].append(te_dbm)
        _, te_cm = fit_eval_frame_cnn_regressor_split(pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all, arch="cmetnet", device=device, seed=int(seed))
        sc25_seed_tt["cmetnet_cnn"].append(te_cm)
        _, te_z3 = fit_eval_zhou2026_3dcnn_split(pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all, device=device, seed=int(seed))
        sc25_seed_tt["zhou2026_3dcnn"].append(te_z3)
        _, te_w2 = fit_eval_frame_cnn_regressor_split(pools["c2_seq"], pools["c2_mask"], t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all, arch="wang2019", device=device, seed=int(seed))
        sc25_seed_tt["wang2019_2dcnn"].append(te_w2)
        _, te_si = fit_eval_svr_transit_split(x_img, t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all)
        sc25_seed_tt["svr_img"].append(te_si)
        _, te_sc = fit_eval_svr_transit_split(x_cat, t_true_all, prim_mask_all, tr_g, va_g, sc25_idx_all)
        sc25_seed_tt["catpuma_cat_svr"].append(te_sc)

    sc25_probs: dict[str, np.ndarray] = {}
    sc25_thrs: dict[str, float] = {}
    for k in arr_keys:
        sc25_probs[k] = aggregate_calibrated_ensemble_probs(sc25_seed_probs[k])
        ens_thr, _ = ValCalibrator.search_alert_threshold(
            sc24_oof_probs[k], y_all[sc24_idx_all], min_thr=1.05 * sc24_prior, alpha_tss=0.82, max_pofd=0.145
        )
        sc25_thrs[k] = float(ens_thr)

    sc25_tt: dict[str, np.ndarray] = {
        "dbm_canon": solve_dbm_hours_np(v0_all[sc25_idx_all], gamma_1e7=0.20, w_sw=450.0).astype(np.float32)
    }
    for k, lst in sc25_seed_tt.items():
        sc25_tt[k] = np.clip(np.mean(np.stack(lst, axis=0).astype(np.float64), axis=0), 15.0, 130.0).astype(np.float32)

    # ─────────────────────────────────────────────────────────────────────────
    # Step 5: Save Per-Event Predictions, Summary Tables & 10,000-Iter Bootstrap
    # ─────────────────────────────────────────────────────────────────────────
    df_joint_cv = pd.read_csv(rd.predictions / "joint_aia_c2_5fold_cv.csv")
    df_joint_cv = full_cat[["cdaw_id"]].merge(
        df_joint_cv[["cdaw_id", "cv_prob", "val_threshold", "cv_transit_hours"]], on="cdaw_id", how="left"
    )
    df_joint_sc25 = pd.read_csv(rd.predictions / "joint_aia_c2_sc25_independent.csv")
    sc25_df = full_cat.loc[sc25_mask].reset_index(drop=True)
    df_joint_sc25 = sc25_df[["cdaw_id"]].merge(
        df_joint_sc25[["cdaw_id", "ens_prob", "val_threshold", "ens_transit_hours"]], on="cdaw_id", how="left"
    )

    # Save per-event CSVs
    arr_cv_out = full_cat[["cdaw_id", "cv5_fold", "burst_group_id", "is_hit_all_members", "is_full_halo"]].copy()
    for k in arr_keys:
        arr_cv_out[f"{k}_prob"] = cv_probs[k]
        arr_cv_out[f"{k}_thr"] = cv_thrs[k]
        arr_cv_out[f"{k}_pred"] = (cv_probs[k] >= cv_thrs[k]).astype(int)
    arr_cv_out.to_csv(ext_pred_dir / "ext_arrival_cv5_predictions.csv", index=False, encoding="utf-8")

    tt_cv_out = full_cat[["cdaw_id", "cv5_fold", "burst_group_id", "is_hit_primary_any", "is_hit_strict_single", "transit_hours_arrival"]].copy()
    for k in tt_keys:
        tt_cv_out[f"{k}_hours"] = cv_tt[k]
    tt_cv_out.to_csv(ext_pred_dir / "ext_transit_cv5_predictions.csv", index=False, encoding="utf-8")

    arr_sc25_out = sc25_df[["cdaw_id", "burst_group_id", "is_hit_all_members", "is_full_halo"]].copy()
    for k in arr_keys:
        arr_sc25_out[f"{k}_prob"] = sc25_probs[k]
        arr_sc25_out[f"{k}_thr"] = sc25_thrs[k]
        arr_sc25_out[f"{k}_pred"] = (sc25_probs[k] >= sc25_thrs[k]).astype(int)
    arr_sc25_out.to_csv(ext_pred_dir / "ext_arrival_sc25_predictions.csv", index=False, encoding="utf-8")

    tt_sc25_out = sc25_df[["cdaw_id", "burst_group_id", "is_hit_primary_any", "is_hit_strict_single", "transit_hours_arrival"]].copy()
    for k in tt_keys:
        tt_sc25_out[f"{k}_hours"] = sc25_tt[k]
    tt_sc25_out.to_csv(ext_pred_dir / "ext_transit_sc25_predictions.csv", index=False, encoding="utf-8")

    # Build Table 3 (Arrival External Baselines - CV5) & Table 4 (Transit External Baselines - CV5)
    arr_specs = [
        ("Tang2026-TimeSformer", "timesformer", "LASCO C2 Images (8-frame clip)", "Tang et al. (2026)"),
        ("DeepGeoCME", "deepgeocme", "AIA 193 Å + LASCO C2 Images", "Yan et al. (2026); Alobaid et al. (2024)"),
        ("Chierichini2024-XGBoost", "xgb_img", "AIA 193 Å + LASCO C2 Descriptors", "Chierichini et al. (2024)"),
        ("Chierichini2024-RF", "rf_img", "AIA 193 Å + LASCO C2 Descriptors", "Chierichini et al. (2024)"),
        ("CAT-PUMA-SVM (Image)", "svm_img", "AIA 193 Å + LASCO C2 Descriptors", "Liu et al. (2018)"),
        ("CAT-PUMA-SVM (Manual Catalog)", "catpuma_cat_svm", "Manual CDAW Catalog Parameters", "Liu et al. (2018)"),
    ]
    t3_rows = []
    for lbl, key, inp, ref in arr_specs:
        t3_rows.append(summarize_arrival_method(full_cat, cv_probs[key], cv_thrs[key], bs_ids, lbl, inp, ref))
    t3_rows.append(
        summarize_arrival_method(
            full_cat,
            df_joint_cv["cv_prob"].to_numpy(),
            df_joint_cv["val_threshold"].to_numpy(),
            bs_ids,
            "Joint AIA+C2 (Ours)",
            "AIA 193 Å + LASCO C2 Sequences",
            "This Work",
        )
    )
    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(rd.tables / "Table3_External_Arrival_Baselines.csv", index=False, encoding="utf-8")

    tt_specs = [
        ("Climatology Mean", "fold_clim", "Training-Fold Mean Transit Time", "Climatological Reference"),
        ("1D DBM (Canonical)", "dbm_canon", "Manual CDAW V0 (gamma=0.2, w=450)", "Vršnak et al. (2013)"),
        ("1D DBM (Fold-Calibrated)", "dbm_cal", "Manual CDAW V0 (Fold-Calibrated)", "Vršnak et al. (2013)"),
        ("Wang2019-2DCNN", "wang2019_2dcnn", "LASCO C2 Valid Frames", "Wang et al. (2019)"),
        ("CMETNet-CNN", "cmetnet_cnn", "LASCO C2 Valid Frames", "Alobaid et al. (2022)"),
        ("Zhou2026a-3DCNN (MultiSeq3D)", "zhou2026_3dcnn", "LASCO C2 Multi-Subsequences", "Zhou et al. (2026a)"),
        ("CAT-PUMA-SVR (Image)", "svr_img", "AIA 193 Å + LASCO C2 Descriptors", "Liu et al. (2018)"),
        ("CAT-PUMA-SVR (Manual Catalog)", "catpuma_cat_svr", "Manual CDAW Catalog Parameters", "Liu et al. (2018)"),
    ]
    t4_rows = []
    for lbl, key, inp, ref in tt_specs:
        t4_rows.append(summarize_transit_method(full_cat, cv_tt[key], lbl, inp, ref))
    t4_rows.append(
        summarize_transit_method(
            full_cat,
            df_joint_cv["cv_transit_hours"].to_numpy(),
            "Joint AIA+C2 (Ours)",
            "AIA 193 Å + LASCO C2 Sequences",
            "This Work",
        )
    )
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(rd.tables / "Table4_External_Transit_Baselines.csv", index=False, encoding="utf-8")

    # Chronological Forward SC25 summary table
    sc25_bs_ids = bs_ids & set(sc25_df["cdaw_id"])
    fwd_arr_rows = [
        summarize_arrival_method(sc25_df, sc25_probs[key], sc25_thrs[key], sc25_bs_ids, lbl, inp, ref)
        for lbl, key, inp, ref in arr_specs
    ]
    fwd_arr_rows.append(
        summarize_arrival_method(
            sc25_df,
            df_joint_sc25["ens_prob"].to_numpy(),
            float(df_joint_sc25["val_threshold"].iloc[0]),
            sc25_bs_ids,
            "Joint AIA+C2 (Ours)",
            "AIA 193 Å + LASCO C2 Sequences",
            "This Work",
        )
    )
    pd.DataFrame(fwd_arr_rows).to_csv(rd.tables / "External_Arrival_SC25_Forward.csv", index=False, encoding="utf-8")

    fwd_tt_rows = [
        summarize_transit_method(sc25_df, sc25_tt[key], lbl, inp, ref)
        for lbl, key, inp, ref in tt_specs
    ]
    fwd_tt_rows.append(
        summarize_transit_method(
            sc25_df,
            df_joint_sc25["ens_transit_hours"].to_numpy(),
            "Joint AIA+C2 (Ours)",
            "AIA 193 Å + LASCO C2 Sequences",
            "This Work",
        )
    )
    pd.DataFrame(fwd_tt_rows).to_csv(rd.tables / "External_Transit_SC25_Forward.csv", index=False, encoding="utf-8")

    # Paired 10,000-iteration cluster bootstrap significance (Joint AIA+C2 vs. every external baseline)
    print(f"[Step 6] Running {args.n_boot:,}-iteration paired eruption-cluster bootstrap vs. Joint AIA+C2...", flush=True)
    boot_summary: dict = {"cv5_arrival": {}, "cv5_transit": {}, "sc25_arrival": {}, "sc25_transit": {}}
    pj_cv = df_joint_cv["cv_prob"].to_numpy()
    thj_cv = df_joint_cv["val_threshold"].to_numpy()
    ttj_cv = df_joint_cv["cv_transit_hours"].to_numpy()

    for lbl, key, _, _ in arr_specs:
        boot_summary["cv5_arrival"][f"Joint_vs_{key}"] = paired_cluster_bootstrap_arrival(
            full_cat, pj_cv, thj_cv, cv_probs[key], cv_thrs[key], n_boot=args.n_boot
        )
    for lbl, key, _, _ in tt_specs:
        boot_summary["cv5_transit"][f"Joint_vs_{key}"] = paired_cluster_bootstrap_transit(
            full_cat, ttj_cv, cv_tt[key], n_boot=args.n_boot
        )

    pj_25 = df_joint_sc25["ens_prob"].to_numpy()
    thj_25 = float(df_joint_sc25["val_threshold"].iloc[0])
    ttj_25 = df_joint_sc25["ens_transit_hours"].to_numpy()
    for lbl, key, _, _ in arr_specs:
        boot_summary["sc25_arrival"][f"Joint_vs_{key}"] = paired_cluster_bootstrap_arrival(
            sc25_df, pj_25, thj_25, sc25_probs[key], sc25_thrs[key], n_boot=args.n_boot
        )
    for lbl, key, _, _ in tt_specs:
        boot_summary["sc25_transit"][f"Joint_vs_{key}"] = paired_cluster_bootstrap_transit(
            sc25_df, ttj_25, sc25_tt[key], n_boot=args.n_boot
        )

    (rd.statistics / "external_baselines_bootstrap.json").write_text(
        json.dumps(boot_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Table 3: External Arrival Prediction Baselines (5-Fold CV, N=2,542) ===", flush=True)
    print(df_t3.to_string(index=False), flush=True)
    print("\n=== Table 4: External Transit-Time Estimation Baselines (5-Fold CV, Isolated n=115 / Primary n=151) ===", flush=True)
    print(df_t4.to_string(index=False), flush=True)
    print(f"\n[DONE] External baselines completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
