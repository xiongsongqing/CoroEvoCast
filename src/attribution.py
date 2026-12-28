# -*- coding: utf-8 -*-
"""
Pixel-level and temporal Integrated Gradients (IG; Sundararajan et al. 2017)
physical attribution utilities with completeness verification (src/attribution.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

from src.calibration import ValCalibrator
from src.config import DEFAULT_SEEDS, GRID_CENTERS_23, RunDirectories
from src.dataset import CMESequenceDataset
from src.model import CoroEvoCast
from src.trainer import load_saved_checkpoint_and_calibrator


def load_strict_ensemble_models(
    run_dirs: RunDirectories,
    exp_name: str,
    device: torch.device,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tag_prefix: str = "sc24",
) -> list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]]:
    """Load all expected seed checkpoints and calibrators; raise FileNotFoundError if any file is missing."""
    ckpt_dir = run_dirs.checkpoints / exp_name
    loaded = []
    for s_idx, seed in enumerate(seeds):
        v_fold = s_idx % 5
        cp = ckpt_dir / f"{exp_name}_{tag_prefix}_s{seed}_f{v_fold}.pt"
        cal_p = ckpt_dir / f"{exp_name}_{tag_prefix}_s{seed}_f{v_fold}_calibration.json"
        model, cal, _, sp_stats, wd_stats = load_saved_checkpoint_and_calibrator(cp, cal_p, device)
        loaded.append((seed, model, cal, sp_stats, wd_stats))
    if len(loaded) != len(seeds):
        raise RuntimeError(f"[{exp_name}] Incomplete checkpoint set: {len(loaded)} != {len(seeds)}")
    return loaded


def compute_temporal_ig_with_completeness(
    models_5: list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]],
    eval_df: pd.DataFrame,
    ds_eval: CMESequenceDataset,
    device: torch.device,
    m_steps: int = 20,
    batch_size: int = 16,
    save_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute 23-step dual-source Integrated Gradients (zero quiet-corona baseline X' = 0) and completeness residuals."""
    hit_indices = np.where(eval_df["is_hit_all_members"].astype(int).to_numpy() == 1)[0]
    if len(hit_indices) == 0:
        raise ValueError("No arriving CME events found in eval_df for Integrated Gradients.")

    hit_ids = [str(eval_df["cdaw_id"].iloc[int(i)]) for i in hit_indices]
    c2_hits = torch.stack([ds_eval[int(i)]["c2_seq"] for i in hit_indices], dim=0)
    c2m_hits = torch.stack([ds_eval[int(i)]["c2_mask"] for i in hit_indices], dim=0)
    aia_hits = torch.stack([ds_eval[int(i)]["aia_seq"] for i in hit_indices], dim=0)
    aiam_hits = torch.stack([ds_eval[int(i)]["aia_mask"] for i in hit_indices], dim=0)

    n_hits = len(hit_indices)
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    s1_aia_seeds, s1_c2_seeds, s2_c2_seeds, s2_aia_seeds = [], [], [], []
    per_seed_event_s1_signed, per_seed_event_s1_fdiff = [], []
    per_seed_event_s2_signed, per_seed_event_s2_fdiff = [], []
    per_seed_step_abs_s1_aia, per_seed_step_abs_s1_c2 = [], []
    per_seed_step_abs_s2_aia, per_seed_step_abs_s2_c2 = [], []

    for _, model, _, _, _ in models_5:
        model.eval()
        assert model.transit_head is not None
        s1_c2_num = np.zeros(23, dtype=np.float64)
        s1_aia_num = np.zeros(23, dtype=np.float64)
        s2_c2_num = np.zeros(23, dtype=np.float64)
        s2_aia_num = np.zeros(23, dtype=np.float64)
        c2_cnt = np.zeros(23, dtype=np.float64)
        aia_cnt = np.zeros(23, dtype=np.float64)

        ev_s1_sig_l, ev_s1_fd_l, ev_s2_sig_l, ev_s2_fd_l = [], [], [], []
        ev_s1_abs_a_l, ev_s1_abs_c_l, ev_s2_abs_a_l, ev_s2_abs_c_l = [], [], [], []

        for b0 in range(0, n_hits, batch_size):
            b1 = min(n_hits, b0 + batch_size)
            c2_b = c2_hits[b0:b1].to(device=device, dtype=torch.float32)
            cm_b = c2m_hits[b0:b1].to(device=device, dtype=torch.float32)
            aia_b = aia_hits[b0:b1].to(device=device, dtype=torch.float32)
            am_b = aiam_hits[b0:b1].to(device=device, dtype=torch.float32)
            has_aia_b = (am_b.sum(dim=1) > 0.5).float()

            with torch.no_grad():
                c2_zero, aia_zero = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
                zc_1, za_1 = model.encode_c2(c2_b, cm_b), model.encode_aia(aia_b, am_b)
                zc_0, za_0 = model.encode_c2(c2_zero, cm_b), model.encode_aia(aia_zero, am_b)
                fdiff_1 = (model.classify_from_latents(zc_1, za_1, cm_b, am_b, c2_seq=c2_b) - model.classify_from_latents(zc_0, za_0, cm_b, am_b, c2_seq=c2_zero)).cpu().numpy()
                fdiff_2 = (model.transit_head.predict_log_transit_from_latents_only(zc_1, za_1, has_aia=has_aia_b) - model.transit_head.predict_log_transit_from_latents_only(zc_0, za_0, has_aia=has_aia_b)).cpu().numpy()

            gc1_acc, ga1_acc = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
            gc2_acc, ga2_acc = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
            for alpha in alphas:
                c2_in = (c2_b * alpha).detach().requires_grad_(True)
                aia_in = (aia_b * alpha).detach().requires_grad_(True)
                z_c2, z_aia = model.encode_c2(c2_in, cm_b), model.encode_aia(aia_in, am_b)
                logits_s1 = model.classify_from_latents(z_c2, z_aia, cm_b, am_b, c2_seq=c2_in)
                gc1, ga1 = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
                gc1_acc += gc1.detach()
                ga1_acc += ga1.detach()
                s2_logt = model.transit_head.predict_log_transit_from_latents_only(z_c2, z_aia, has_aia=has_aia_b)
                gc2, ga2 = torch.autograd.grad(s2_logt.sum(), (c2_in, aia_in))
                gc2_acc += gc2.detach()
                ga2_acc += ga2.detach()

            ig1_c2, ig1_aia = c2_b * gc1_acc / float(m_steps), aia_b * ga1_acc / float(m_steps)
            ig2_c2, ig2_aia = c2_b * gc2_acc / float(m_steps), aia_b * ga2_acc / float(m_steps)
            cm_v, am_v = (cm_b > 0.5).float(), (am_b > 0.5).float()

            ev_s1_sig_l.append((ig1_c2.sum(dim=(1, 2, 3, 4)) + ig1_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy())
            ev_s1_fd_l.append(fdiff_1)
            ev_s2_sig_l.append((ig2_c2.sum(dim=(1, 2, 3, 4)) + ig2_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy())
            ev_s2_fd_l.append(fdiff_2)

            step_abs_1c = (ig1_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            step_abs_1a = (ig1_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()
            step_abs_2c = (ig2_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            step_abs_2a = (ig2_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()

            ev_s1_abs_c_l.append(step_abs_1c); ev_s1_abs_a_l.append(step_abs_1a)
            ev_s2_abs_c_l.append(step_abs_2c); ev_s2_abs_a_l.append(step_abs_2a)
            s1_c2_num += step_abs_1c.sum(axis=0); s1_aia_num += step_abs_1a.sum(axis=0)
            s2_c2_num += step_abs_2c.sum(axis=0); s2_aia_num += step_abs_2a.sum(axis=0)
            c2_cnt += cm_v.sum(dim=0).cpu().numpy(); aia_cnt += am_v.sum(dim=0).cpu().numpy()

        c2_d, aia_d = np.maximum(c2_cnt, 1.0), np.maximum(aia_cnt, 1.0)
        s1_c2_raw, s1_aia_raw = s1_c2_num / c2_d, s1_aia_num / aia_d
        s2_c2_raw, s2_aia_raw = s2_c2_num / c2_d, s2_aia_num / aia_d
        tot1 = max(float(s1_c2_raw.sum() + s1_aia_raw.sum()), 1e-8)
        tot2 = max(float(s2_c2_raw.sum() + s2_aia_raw.sum()), 1e-8)
        s1_c2_seeds.append(s1_c2_raw / tot1 * 100.0); s1_aia_seeds.append(s1_aia_raw / tot1 * 100.0)
        s2_c2_seeds.append(s2_c2_raw / tot2 * 100.0); s2_aia_seeds.append(s2_aia_raw / tot2 * 100.0)
        per_seed_event_s1_signed.append(np.concatenate(ev_s1_sig_l)); per_seed_event_s1_fdiff.append(np.concatenate(ev_s1_fd_l))
        per_seed_event_s2_signed.append(np.concatenate(ev_s2_sig_l)); per_seed_event_s2_fdiff.append(np.concatenate(ev_s2_fd_l))
        per_seed_step_abs_s1_aia.append(np.concatenate(ev_s1_abs_a_l, axis=0)); per_seed_step_abs_s1_c2.append(np.concatenate(ev_s1_abs_c_l, axis=0))
        per_seed_step_abs_s2_aia.append(np.concatenate(ev_s2_abs_a_l, axis=0)); per_seed_step_abs_s2_c2.append(np.concatenate(ev_s2_abs_c_l, axis=0))

    s1a_m, s1c_m = np.stack(s1_aia_seeds, 0), np.stack(s1_c2_seeds, 0)
    s2c_m, s2a_m = np.stack(s2_c2_seeds, 0), np.stack(s2_aia_seeds, 0)
    df_ig = pd.DataFrame({
        "step_idx": np.arange(23),
        "minutes_from_t0": GRID_CENTERS_23,
        "hours_from_t0": np.round(np.array(GRID_CENTERS_23, dtype=np.float64) / 60.0, 2),
        "Step1_Global_AIA_Pct": np.round(s1a_m.mean(axis=0), 4),
        "Step1_Global_AIA_Std": np.round(s1a_m.std(axis=0, ddof=0), 4),
        "Step1_Global_C2_Pct": np.round(s1c_m.mean(axis=0), 4),
        "Step1_Global_C2_Std": np.round(s1c_m.std(axis=0, ddof=0), 4),
        "Step2_Dual_C2_Pct": np.round(s2c_m.mean(axis=0), 4),
        "Step2_Dual_C2_Std": np.round(s2c_m.std(axis=0, ddof=0), 4),
        "Step2_Dual_AIA_Pct": np.round(s2a_m.mean(axis=0), 4),
        "Step2_Dual_AIA_Std": np.round(s2a_m.std(axis=0, ddof=0), 4),
    })

    s1_sig, s1_fd = np.stack(per_seed_event_s1_signed, 0), np.stack(per_seed_event_s1_fdiff, 0)
    s2_sig, s2_fd = np.stack(per_seed_event_s2_signed, 0), np.stack(per_seed_event_s2_fdiff, 0)
    s1_abs_res, s2_abs_res = np.abs(s1_sig - s1_fd), np.abs(s2_sig - s2_fd)
    s1_nontrivial, s2_nontrivial = np.abs(s1_fd) >= 0.10, np.abs(s2_fd) >= 0.05

    audit_meta = {
        "n_positive_events": int(n_hits),
        "n_seeds_verified": len(models_5),
        "m_integration_steps": int(m_steps),
        "baseline": "zero_quiet_corona_tensor (X' = 0)",
        "stage1_target": "classify_from_latents() classification logit",
        "stage2_target": "Dual-stream frozen neural encoder pathway to ln(T)",
        "stage1_aia_share_pct": round(float(df_ig["Step1_Global_AIA_Pct"].sum()), 2),
        "stage1_c2_share_pct": round(float(df_ig["Step1_Global_C2_Pct"].sum()), 2),
        "stage2_c2_share_pct": round(float(df_ig["Step2_Dual_C2_Pct"].sum()), 2),
        "stage2_aia_share_pct": round(float(df_ig["Step2_Dual_AIA_Pct"].sum()), 2),
        "completeness_stage1_median_abs_residual": round(float(np.median(s1_abs_res)), 5),
        "completeness_stage1_median_rel_err_pct": round(float(np.median(s1_abs_res[s1_nontrivial] / np.abs(s1_fd[s1_nontrivial])) * 100.0), 3) if np.any(s1_nontrivial) else 0.0,
        "completeness_stage2_median_abs_residual": round(float(np.median(s2_abs_res)), 5),
        "completeness_stage2_median_rel_err_pct": round(float(np.median(s2_abs_res[s2_nontrivial] / np.abs(s2_fd[s2_nontrivial])) * 100.0), 3) if np.any(s2_nontrivial) else 0.0,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_dir / "raw_per_seed_per_event_ig.npz",
            cdaw_ids=np.array(hit_ids),
            seeds=np.array([m[0] for m in models_5], dtype=np.int32),
            s1_signed_sum=s1_sig, s1_fdiff=s1_fd, s2_signed_sum=s2_sig, s2_fdiff=s2_fd,
            s1_step_abs_aia=np.stack(per_seed_step_abs_s1_aia, 0), s1_step_abs_c2=np.stack(per_seed_step_abs_s1_c2, 0),
            s2_step_abs_aia=np.stack(per_seed_step_abs_s2_aia, 0), s2_step_abs_c2=np.stack(per_seed_step_abs_s2_c2, 0),
        )
        (save_dir / "ig_completeness_audit.json").write_text(json.dumps(audit_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return df_ig, audit_meta


def compute_spatial_ig_maps(
    models_5: list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]],
    c2_seq_np: np.ndarray,
    c2_mask_np: np.ndarray,
    aia_seq_np: np.ndarray,
    aia_mask_np: np.ndarray,
    device: torch.device,
    m_steps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pixel-level spatial IG maps for arrival prediction (AIA) and transit-time encoding (LASCO C2)."""
    t, _, h, w = c2_seq_np.shape
    c2_t = torch.from_numpy(c2_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    cm_t = torch.from_numpy(c2_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    aia_t = torch.from_numpy(aia_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    am_t = torch.from_numpy(aia_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    has_aia_t = (am_t.sum(dim=1) > 0.5).float()

    ig_c2_total = np.zeros((t, h, w), dtype=np.float32)
    ig_aia_total = np.zeros((t, h, w), dtype=np.float32)
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    for _, model, _, _, _ in models_5:
        model.eval()
        assert model.transit_head is not None
        gc_acc, ga_acc = torch.zeros_like(c2_t), torch.zeros_like(aia_t)
        for alpha in alphas:
            c2_in = (c2_t * alpha).detach().requires_grad_(True)
            aia_in = (aia_t * alpha).detach().requires_grad_(True)
            zc, za = model.encode_c2(c2_in, cm_t), model.encode_aia(aia_in, am_t)
            logits_s1 = model.classify_from_latents(zc, za, cm_t, am_t, c2_seq=c2_in)
            (_, ga) = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
            ga_acc += ga.detach()
            s2_logt = model.transit_head.predict_log_transit_from_latents_only(zc, za, has_aia=has_aia_t)
            (gc,) = torch.autograd.grad(s2_logt.sum(), (c2_in,))
            gc_acc += gc.detach()

        ig_c2_total += (c2_t * gc_acc / float(m_steps)).abs().sum(dim=2).squeeze(0).cpu().numpy() / float(len(models_5))
        ig_aia_total += torch.clamp(aia_t * ga_acc / float(m_steps), min=0.0).sum(dim=2).squeeze(0).cpu().numpy() / float(len(models_5))
    return ig_c2_total, ig_aia_total


def _fov_peak_ig(ig_2d: np.ndarray, mode: str) -> float:
    h, w = ig_2d.shape
    yy, xx = np.meshgrid(np.linspace(-0.5, 0.5, h), np.linspace(-0.5, 0.5, w), indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    fov = ((rr >= 0.195) & (rr <= 0.485)) if mode == "c2" else (rr <= 0.435)
    sm = gaussian_filter(ig_2d * fov.astype(np.float32), sigma=2.3)
    vals = sm[fov]
    return float(np.percentile(vals, 99.6)) if vals.size > 0 else 0.0


def _normalize_fov_ig(ig_2d: np.ndarray, mode: str, ref_peak: float) -> np.ndarray:
    h, w = ig_2d.shape
    yy, xx = np.meshgrid(np.linspace(-0.5, 0.5, h), np.linspace(-0.5, 0.5, w), indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    fov = ((rr >= 0.195) & (rr <= 0.485)) if mode == "c2" else (rr <= 0.435)
    sm = gaussian_filter(ig_2d * fov.astype(np.float32), sigma=2.3)
    vals = sm[fov]
    p996 = float(np.percentile(vals, 99.6)) if vals.size > 0 else 0.0
    amp = float(np.clip(p996 / max(ref_peak, 1e-6), 0.0, 1.0))
    if vals.size == 0 or p996 <= 1e-8 or amp < 0.08:
        return np.zeros_like(sm)
    p74 = float(np.percentile(vals, 74.0))
    return np.clip((sm - p74) / max(p996 - p74, 1e-6), 0.0, 1.0) * amp * fov.astype(np.float32)
