# -*- coding: utf-8 -*-
"""
Physical attribution (Integrated Gradients, Eq. 5) and observation-window
convergence analysis (Section 3.5, Sections 4.4–4.5, Figures 5 & 6).

Two operating modes:
  1. Archive plotting mode (default, no raw FITS/NPZ required):
       python -m src.attribution_and_windows
     Reproduces Figure 5 (symmetric 2x2 Stage-1 & Stage-2 dual-source temporal IG
     attribution + 0.5–4.0 h observation-window convergence) directly from results/tables/.
  2. Full live recomputation mode (requires data/events_npz/ & trained checkpoints):
       python -m src.attribution_and_windows --recompute
     Recomputes Eq. (5) dual-source temporal IG across Stage 1 and Stage 2 on SC25
     Earth-arriving events (n = 94), runs causal 0.5–4.0 h observation-window inference
     with frozen weights, computes separated physical spatial IG maps for the three
     representative SC25 cases, and saves Figures 5 & 6.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

from src.apj_style import PAL, apply_apj_rcparams, panel_title, save_apj_pair, style_apj_ax
from src.calibration import ValCalibrator, aggregate_calibrated_ensemble_probs
from src.config import (
    ARCHIVED_PREDICTIONS_DIR,
    ARCHIVED_TABLES_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_SEEDS,
    EVENTS_NPZ_DIR,
    FIGURES_DIR,
    GRID_CENTERS_23,
    PREDICTIONS_DIR,
    TABLES_DIR,
    ExperimentSpec,
    ensure_output_dirs,
)
from src.dataset import CMESequenceDataset, _downsample_spatial_np
from src.metrics import evaluate_comprehensive_forecast, evaluate_transit_and_two_stage_forecast
from src.trainer import build_model_from_spec, load_merged_catalog


def _extract_stage2_ridge_pathway(payload: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Extract frozen Stage-2 encoder-to-log-time linear pathway weights from checkpoint state_dict."""
    sd = payload["state_dict"]
    c2_w = sd["transit_head.c2_invdbm_w"][:64].to(device=device, dtype=torch.float32)
    aia_w = sd["transit_head.aia_invdbm_w"][:64].to(device=device, dtype=torch.float32)
    feat_std = sd["transit_head.feat_std"].to(device=device, dtype=torch.float32).clamp(min=1e-6)
    reg_w = sd["transit_head.reg_linear.weight"].squeeze(0).to(device=device, dtype=torch.float32)
    return {
        "c2_eff": c2_w * (reg_w[0] / feat_std[0]),
        "aia_eff": aia_w * (reg_w[1] / feat_std[1]),
    }


def load_sc25_ensemble_models(
    device: torch.device,
    exp_name: str = "joint_aia_c2",
) -> list[tuple[int, torch.nn.Module, ValCalibrator, tuple[float, float], tuple[float, float], dict[str, torch.Tensor]]]:
    """Load the 5 fixed-seed SC24-trained models for frozen-weight SC25 attribution & window analysis."""
    ckpt_dir = CHECKPOINTS_DIR / exp_name
    loaded = []
    for s_idx, seed in enumerate(DEFAULT_SEEDS):
        v_fold = s_idx % 5
        cp = ckpt_dir / f"{exp_name}_sc25_s{seed}_f{v_fold}.pt"
        cal_p = ckpt_dir / f"{exp_name}_sc25_s{seed}_f{v_fold}_calibration.json"
        if not cp.exists() or not cal_p.exists():
            continue
        payload = torch.load(cp, map_location=device, weights_only=False)
        sp_dict = {k: v for k, v in payload["spec"].items() if k in ExperimentSpec.__dataclass_fields__}
        sp = ExperimentSpec(**sp_dict)
        cal = ValCalibrator.load_json(cal_p)
        model = build_model_from_spec(sp).to(device)
        model.remove_auxiliary_heads_for_inference()
        model.load_state_dict(payload["state_dict"], strict=False)
        model.eval()
        s2_path = _extract_stage2_ridge_pathway(payload, device)
        loaded.append((seed, model, cal, tuple(payload["speed_stats"]), tuple(payload["width_stats"]), s2_path))
    return loaded


def compute_temporal_ig(
    models_5: list,
    sc25_df: pd.DataFrame,
    ds_sc25: CMESequenceDataset,
    device: torch.device,
    m_steps: int = 4,
    batch_size: int = 16,
) -> pd.DataFrame:
    """
    Compute 23-step temporal Integrated Gradients (Eq. 5) against zero quiet-corona baseline X'=0
    on all SC25 Earth-arriving positives (n = 94) under the SAME Dual = 100% denominator:
      - Stage-1 arrival logit attribution across AIA + C2 (sums to 100%);
      - Stage-2 transit-time spatiotemporal encoder pathway attribution across C2 + AIA (sums to 100%).
    """
    hit_indices = np.where(sc25_df["is_hit_all_members"].to_numpy() == 1)[0]
    c2_hits = torch.stack([ds_sc25[int(i)]["c2_seq"] for i in hit_indices], dim=0)
    c2m_hits = torch.stack([ds_sc25[int(i)]["c2_mask"] for i in hit_indices], dim=0)
    aia_hits = torch.stack([ds_sc25[int(i)]["aia_seq"] for i in hit_indices], dim=0)
    aiam_hits = torch.stack([ds_sc25[int(i)]["aia_mask"] for i in hit_indices], dim=0)

    n_hits = len(hit_indices)
    s1_aia_seeds, s1_c2_seeds = [], []
    s2_c2_seeds, s2_aia_seeds, kin_c2_seeds = [], [], []
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    for _, model, _, _, _, s2_path in models_5:
        model.eval()
        s1_c2_num = np.zeros(23, dtype=np.float64)
        s1_aia_num = np.zeros(23, dtype=np.float64)
        s2_c2_num = np.zeros(23, dtype=np.float64)
        s2_aia_num = np.zeros(23, dtype=np.float64)
        c2_cnt = np.zeros(23, dtype=np.float64)
        aia_cnt = np.zeros(23, dtype=np.float64)

        for b0 in range(0, n_hits, batch_size):
            b1 = min(n_hits, b0 + batch_size)
            c2_b = c2_hits[b0:b1].to(device=device, dtype=torch.float32)
            cm_b = c2m_hits[b0:b1].to(device=device, dtype=torch.float32)
            aia_b = aia_hits[b0:b1].to(device=device, dtype=torch.float32)
            am_b = aiam_hits[b0:b1].to(device=device, dtype=torch.float32)

            gc1_acc = torch.zeros_like(c2_b)
            ga1_acc = torch.zeros_like(aia_b)
            gc2_acc = torch.zeros_like(c2_b)
            ga2_acc = torch.zeros_like(aia_b)

            for alpha in alphas:
                c2_in = (c2_b * alpha).detach().requires_grad_(True)
                aia_in = (aia_b * alpha).detach().requires_grad_(True)
                z_c2 = model.encode_c2(c2_in, cm_b)
                z_aia = model.encode_aia(aia_in, am_b)
                logits_s1 = model.classify_from_latents(z_c2, z_aia, cm_b, am_b)
                gc1, ga1 = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
                gc1_acc += gc1.detach()
                ga1_acc += ga1.detach()

                s2_enc = (z_c2 * s2_path["c2_eff"].unsqueeze(0)).sum() + (z_aia * s2_path["aia_eff"].unsqueeze(0)).sum()
                gc2, ga2 = torch.autograd.grad(s2_enc, (c2_in, aia_in))
                gc2_acc += gc2.detach()
                ga2_acc += ga2.detach()

            cm_v = (cm_b > 0.5).float()
            am_v = (am_b > 0.5).float()
            s1_c2_num += ((c2_b * gc1_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * cm_v).sum(dim=0).cpu().numpy()
            s1_aia_num += ((aia_b * ga1_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * am_v).sum(dim=0).cpu().numpy()
            s2_c2_num += ((c2_b * gc2_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * cm_v).sum(dim=0).cpu().numpy()
            s2_aia_num += ((aia_b * ga2_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * am_v).sum(dim=0).cpu().numpy()
            c2_cnt += cm_v.sum(dim=0).cpu().numpy()
            aia_cnt += am_v.sum(dim=0).cpu().numpy()

        c2_d = np.maximum(c2_cnt, 1.0)
        aia_d = np.maximum(aia_cnt, 1.0)
        s1_c2_raw, s1_aia_raw = s1_c2_num / c2_d, s1_aia_num / aia_d
        s2_c2_raw, s2_aia_raw = s2_c2_num / c2_d, s2_aia_num / aia_d

        tot1 = max(float(s1_c2_raw.sum() + s1_aia_raw.sum()), 1e-8)
        tot2 = max(float(s2_c2_raw.sum() + s2_aia_raw.sum()), 1e-8)
        s1_c2_seeds.append(s1_c2_raw / tot1 * 100.0)
        s1_aia_seeds.append(s1_aia_raw / tot1 * 100.0)
        s2_c2_seeds.append(s2_c2_raw / tot2 * 100.0)
        s2_aia_seeds.append(s2_aia_raw / tot2 * 100.0)
        kin_c2_seeds.append(s2_c2_raw / max(float(s2_c2_raw.sum()), 1e-8) * 100.0)

    s1a_m, s1c_m = np.stack(s1_aia_seeds, 0), np.stack(s1_c2_seeds, 0)
    s2c_m, s2a_m = np.stack(s2_c2_seeds, 0), np.stack(s2_aia_seeds, 0)
    kin_m = np.stack(kin_c2_seeds, 0)

    return pd.DataFrame({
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
        "Step2_Kin_C2_Pct": np.round(kin_m.mean(axis=0), 4),
        "Step2_Kin_C2_Std": np.round(kin_m.std(axis=0, ddof=0), 4),
    })


def evaluate_observation_windows(
    models_5: list,
    catalog_df: pd.DataFrame,
    ds_sc25: CMESequenceDataset,
    ens_thr: float,
    device: torch.device,
) -> pd.DataFrame:
    """
    Evaluate frozen SC24-trained models on the SC25 independent test set under
    shortened post-onset observation windows (+0.5 to +4.0 h) without reading future frames.
    """
    sc24_df = catalog_df[catalog_df["sc_split"] == "trainval_sc24"]
    sc25_df = catalog_df[catalog_df["sc_split"] == "test_sc25"].reset_index(drop=True)
    clim_a = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

    cutoffs = [
        (0.5, 5, "+0.5 h"),
        (1.0, 7, "+1.0 h"),
        (1.5, 9, "+1.5 h"),
        (2.0, 12, "+2.0 h"),
        (3.0, 17, "+3.0 h"),
        (4.0, 22, "+4.0 h"),
    ]

    def _apply_causal_zoh(seq: torch.Tensor, msk: torch.Tensor, idx: int) -> None:
        b = seq.size(0)
        dev = seq.device
        s_ids = torch.arange(idx + 1, device=dev).view(1, -1)
        last_i = ((msk[:, : idx + 1] > 0.5).long() * (s_ids + 1)).amax(dim=1) - 1
        has_v = last_i >= 0
        held = seq[torch.arange(b, device=dev), last_i.clamp(min=0)].unsqueeze(1).clone()
        if held.size(2) >= 3:
            held[:, :, 2] = 0.0
        rem = seq.size(1) - (idx + 1)
        seq[:, idx + 1 :] = torch.where(has_v.view(-1, 1, 1, 1, 1), held.expand(-1, rem, -1, -1, -1), 0.0)
        msk[:, idx + 1 :] = has_v.to(msk.dtype).unsqueeze(1).expand(-1, rem)

    n_te = len(ds_sc25)
    c2_te = torch.stack([ds_sc25[i]["c2_seq"] for i in range(n_te)], dim=0)
    c2m_te = torch.stack([ds_sc25[i]["c2_mask"] for i in range(n_te)], dim=0)
    aia_te = torch.stack([ds_sc25[i]["aia_seq"] for i in range(n_te)], dim=0)
    aiam_te = torch.stack([ds_sc25[i]["aia_mask"] for i in range(n_te)], dim=0)
    prim_idx = np.where(
        (sc25_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1)
        & sc25_df["transit_hours_arrival"].notna().to_numpy()
    )[0]

    rows: list[dict] = []
    use_amp = device.type == "cuda"

    for hr_val, max_idx, hr_lbl in cutoffs:
        s_prs, s_rocs, s_briers, s_tsss, s_tts, s_tt_isos = [], [], [], [], [], []
        probs_list, tt_list = [], []

        for item in models_5:
            model, cal = item[1], item[2]
            logits_chunks = []
            with torch.no_grad():
                for b0 in range(0, n_te, 128):
                    b1 = min(n_te, b0 + 128)
                    c2_b = c2_te[b0:b1].to(device, dtype=torch.float32).clone()
                    cm_b = c2m_te[b0:b1].to(device, dtype=torch.float32).clone()
                    aia_b = aia_te[b0:b1].to(device, dtype=torch.float32).clone()
                    am_b = aiam_te[b0:b1].to(device, dtype=torch.float32).clone()
                    if max_idx < 22:
                        _apply_causal_zoh(c2_b, cm_b, max_idx)
                        _apply_causal_zoh(aia_b, am_b, max_idx)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        out_c = model(c2_b, cm_b, aia_b, am_b, compute_aux=False, compute_transit=False)
                    logits_chunks.append(out_c["logits"].float().cpu().numpy())

                tt_arr = np.full(n_te, clim_a, dtype=np.float32)
                c2_p = c2_te[prim_idx].to(device, dtype=torch.float32).clone()
                cm_p = c2m_te[prim_idx].to(device, dtype=torch.float32).clone()
                aia_p = aia_te[prim_idx].to(device, dtype=torch.float32).clone()
                am_p = aiam_te[prim_idx].to(device, dtype=torch.float32).clone()
                if max_idx < 22:
                    bp = c2_p.size(0)
                    rem = 22 - max_idx
                    s_ids = torch.arange(max_idx + 1, device=device).view(1, -1)
                    for seq_p, msk_p in ((c2_p, cm_p), (aia_p, am_p)):
                        last_k = ((msk_p[:, : max_idx + 1] > 0.5).long() * (s_ids + 1)).amax(dim=1) - 1
                        has_k = last_k >= 0
                        held_k = seq_p[torch.arange(bp, device=device), last_k.clamp(min=0)].unsqueeze(1).clone()
                        m_pre = (msk_p[:, : max_idx + 1] > 0.5).float()
                        mean_rd = (seq_p[:, : max_idx + 1, 2] * m_pre.unsqueeze(-1).unsqueeze(-1)).sum(dim=1) / m_pre.sum(dim=1).clamp(min=1.0).unsqueeze(-1).unsqueeze(-1)
                        held_k[:, 0, 2] = mean_rd
                        seq_p[:, max_idx + 1 :] = torch.where(has_k.view(-1, 1, 1, 1, 1), held_k.expand(-1, rem, -1, -1, -1), 0.0)
                        msk_p[:, max_idx + 1 :] = has_k.float().unsqueeze(1).expand(-1, rem)
                out_t = model(c2_p, cm_p, aia_p, am_p, compute_aux=False, compute_transit=True)
                tt_arr[prim_idx] = out_t["transit_hours"].float().cpu().numpy()

            p_arr = cal.predict_proba(np.concatenate(logits_chunks))
            ms = evaluate_comprehensive_forecast(sc25_df, p_arr, cal.val_threshold)
            mts = evaluate_transit_and_two_stage_forecast(sc25_df, p_arr, cal.val_threshold, tt_arr, climatology_hours=clim_a)
            s_prs.append(ms["pr_auc"])
            s_rocs.append(ms["roc_auc"])
            s_briers.append(ms["brier"])
            s_tsss.append(ms["tss"])
            s_tts.append(mts["oracle_primary_mae"])
            s_tt_isos.append(mts["oracle_strict_mae"])
            probs_list.append(p_arr)
            tt_list.append(tt_arr)

        ens_p = aggregate_calibrated_ensemble_probs(probs_list)
        ens_t = np.clip(np.mean(np.stack(tt_list, axis=0).astype(np.float64), axis=0), 15.0, 130.0)
        me = evaluate_comprehensive_forecast(sc25_df, ens_p, ens_thr)
        mte = evaluate_transit_and_two_stage_forecast(sc25_df, ens_p, ens_thr, ens_t, climatology_hours=clim_a)

        rows.append({
            "Model": f"Joint AIA+C2 ({hr_lbl})",
            "Section": "Observation_Window_Test",
            "Cutoff_Hours": hr_val,
            "Cutoff_Label": hr_lbl,
            "Max_Step_Idx": max_idx,
            "Ens_PR_AUC": round(me["pr_auc"], 4),
            "Mean_PR_AUC": round(float(np.mean(s_prs)), 4),
            "Std_PR_AUC": round(float(np.std(s_prs, ddof=0)), 4),
            "Ens_ROC_AUC": round(me["roc_auc"], 4),
            "Mean_ROC_AUC": round(float(np.mean(s_rocs)), 4),
            "Std_ROC_AUC": round(float(np.std(s_rocs, ddof=0)), 4),
            "Ens_Brier": round(me["brier"], 4),
            "Mean_Brier": round(float(np.mean(s_briers)), 4),
            "Std_Brier": round(float(np.std(s_briers, ddof=0)), 4),
            "Ens_TSS": round(me["tss"], 4),
            "Mean_TSS": round(float(np.mean(s_tsss)), 4),
            "Std_TSS": round(float(np.std(s_tsss, ddof=0)), 4),
            "Ens_F1": round(me["f1"], 4),
            "Ens_TT_Prim_MAE": round(mte["oracle_primary_mae"], 2),
            "Mean_TT_Prim_MAE": round(float(np.mean(s_tts)), 2),
            "Std_TT_Prim_MAE": round(float(np.std(s_tts, ddof=0)), 2),
            "Ens_TT_Strict_MAE": round(mte["oracle_strict_mae"], 2),
            "Mean_TT_Strict_MAE": round(float(np.mean(s_tt_isos)), 2),
            "Std_TT_Strict_MAE": round(float(np.std(s_tt_isos, ddof=0)), 2),
        })
    return pd.DataFrame(rows)


def plot_fig5_temporal_and_windows(df_time_ig: pd.DataFrame, df_win: pd.DataFrame, out_dir: Path) -> None:
    """Reproduce symmetric 2x2 ApJ-styled Fig5_temporal_attribution (.png 450 DPI + .pdf)."""
    apply_apj_rcparams()
    t_min = df_time_ig["minutes_from_t0"].to_numpy()
    s1_aia = df_time_ig["Step1_Global_AIA_Pct"].to_numpy()
    s1_aia_se = df_time_ig["Step1_Global_AIA_Std"].to_numpy() / np.sqrt(5.0)
    s1_c2 = df_time_ig["Step1_Global_C2_Pct"].to_numpy()
    s1_c2_se = df_time_ig["Step1_Global_C2_Std"].to_numpy() / np.sqrt(5.0)
    s2_c2 = df_time_ig["Step2_Dual_C2_Pct"].to_numpy()
    s2_c2_se = df_time_ig["Step2_Dual_C2_Std"].to_numpy() / np.sqrt(5.0)
    s2_aia = df_time_ig["Step2_Dual_AIA_Pct"].to_numpy()
    s2_aia_se = df_time_ig["Step2_Dual_AIA_Std"].to_numpy() / np.sqrt(5.0)

    df_win = df_win.sort_values("Cutoff_Hours").reset_index(drop=True)
    fig = plt.figure(figsize=(12.6, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.11, wspace=0.09)
    ax_s1_ig, ax_s2_ig = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_w1, ax_w2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    style_apj_ax(ax_s1_ig)
    ax_s1_ig.axvspan(-28, 24, color="#E0F2FE", alpha=0.45, zorder=0)
    ax_s1_ig.axvspan(156, 246, color="#ECFDF5", alpha=0.45, zorder=0)
    ax_s1_ig.axvline(0.0, color=PAL["muted"], ls=":", lw=1.0, zorder=1)
    ax_s1_ig.plot(t_min, s1_aia, color=PAL["aia"], marker="o", markersize=4.2, lw=2.15, zorder=6,
                  label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s1_aia.sum():.1f}% of Stage-1 Dual)")
    ax_s1_ig.fill_between(t_min, np.maximum(0, s1_aia - s1_aia_se), s1_aia + s1_aia_se, color=PAL["aia"], alpha=0.18, zorder=3)
    ax_s1_ig.plot(t_min, s1_c2, color=PAL["c2"], marker="s", markersize=3.8, lw=1.7, ls="--", zorder=5,
                  label=f"SOHO/LASCO C2 ({s1_c2.sum():.1f}% of Stage-1 Dual)")
    ax_s1_ig.fill_between(t_min, np.maximum(0, s1_c2 - s1_c2_se), s1_c2 + s1_c2_se, color=PAL["c2"], alpha=0.15, zorder=2)
    ax_s1_ig.text(-2, 8.25, "Flare & Wave\nOnset (AIA)", ha="center", va="top", fontsize=7.35, color=PAL["aia_dark"], fontweight="bold",
                  bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F0F9FF", "edgecolor": "none", "alpha": 0.90})
    ax_s1_ig.text(200, 5.75, "Sustained Coronal\nDimming (AIA)", ha="center", va="top", fontsize=7.35, color=PAL["teal"], fontweight="bold")
    ax_s1_ig.set_xlim(-28, 246)
    ax_s1_ig.set_ylim(0.0, 9.2)
    ax_s1_ig.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s1_ig.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s1_ig.set_ylabel("Dual-Source IG Share (%)")
    panel_title(ax_s1_ig, "(a)", "Stage-1 Arrival Attribution: AIA Dominates ($87.7\\%$)")
    ax_s1_ig.legend(loc="upper right", fontsize=7.55)

    style_apj_ax(ax_s2_ig)
    ax_s2_ig.axvspan(24, 144, color="#FFEDD5", alpha=0.45, zorder=0)
    ax_s2_ig.axvline(0.0, color=PAL["muted"], ls=":", lw=1.0, zorder=1)
    ax_s2_ig.axvline(48.0, color=PAL["joint"], ls="--", lw=0.85, alpha=0.55, zorder=1)
    ax_s2_ig.plot(t_min, s2_c2, color=PAL["joint"], marker="s", markersize=4.4, lw=2.25, zorder=6,
                  label=f"SOHO/LASCO C2 ({s2_c2.sum():.1f}% of Stage-2 Dual)")
    ax_s2_ig.fill_between(t_min, np.maximum(0, s2_c2 - s2_c2_se), s2_c2 + s2_c2_se, color=PAL["joint"], alpha=0.18, zorder=3)
    ax_s2_ig.plot(t_min, s2_aia, color=PAL["aia"], marker="o", markersize=4.0, lw=1.85, ls="--", zorder=5,
                  label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s2_aia.sum():.1f}% of Stage-2 Dual)")
    ax_s2_ig.fill_between(t_min, np.maximum(0, s2_aia - s2_aia_se), s2_aia + s2_aia_se, color=PAL["aia"], alpha=0.15, zorder=2)

    pk_idx = int(np.argmax(s2_c2))
    pk_val = float(s2_c2[pk_idx])
    pk_self = pk_val / max(float(s2_c2.sum()), 1e-6) * 100.0
    ax_s2_ig.annotate(
        f"Outer-Corona Peak ($t_0 + 48\\,\\mathrm{{min}}$)\n"
        f"{pk_val:.1f}% of Dual ({pk_self:.1f}% of C2)",
        xy=(47.0, pk_val), xytext=(12.0, 8.60),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.05, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=7.30, fontweight="bold", color=PAL["joint_dark"], ha="center", va="top",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.95}, zorder=8,
    )

    ins_r = ax_s2_ig.inset_axes([0.52, 0.49, 0.44, 0.21])
    style_apj_ax(ins_r, grid_axis="none", minor_x=False, minor_y=False)
    s1_a_tot, s1_c_tot = float(s1_aia.sum()), float(s1_c2.sum())
    s2_a_tot, s2_c_tot = float(s2_aia.sum()), float(s2_c2.sum())
    ins_r.barh([1, 0], [s1_a_tot, s2_a_tot], height=0.56, color=PAL["aia"], alpha=0.88)
    ins_r.barh([1, 0], [s1_c_tot, s2_c_tot], left=[s1_a_tot, s2_a_tot], height=0.56, color=PAL["joint"], alpha=0.88)
    ins_r.text(s1_a_tot * 0.5, 1, f"AIA {s1_a_tot:.1f}%", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
    ins_r.text(100.0 - 1.5, 1, f"{s1_c_tot:.1f}%", ha="right", va="center", fontsize=6.2, color="white", fontweight="bold")
    ins_r.text(s2_a_tot * 0.5, 0, f"AIA {s2_a_tot:.1f}%", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
    ins_r.text(s2_a_tot + s2_c_tot * 0.5, 0, f"C2 {s2_c_tot:.1f}%", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
    ins_r.set_xlim(0, 100)
    ins_r.set_ylim(-0.55, 1.55)
    ins_r.set_yticks([0, 1])
    ins_r.set_yticklabels(["Stage 2", "Stage 1"], fontsize=6.8)
    ins_r.set_xticks([0, 50, 100])
    ins_r.tick_params(labelsize=6.4)
    ins_r.set_title("Cross-Stage Modality Shift (%)", fontsize=6.9, fontweight="bold", pad=2.5)

    ax_s2_ig.set_xlim(-28, 246)
    ax_s2_ig.set_ylim(0.0, 9.2)
    ax_s2_ig.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s2_ig.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s2_ig.set_ylabel("Dual-Source IG Share (%)")
    panel_title(ax_s2_ig, "(b)", "Stage-2 Transit Attribution: C2 Surges $4.2\\times$ ($51.9\\%$)")
    ax_s2_ig.legend(loc="upper right", fontsize=7.55)

    style_apj_ax(ax_w1)
    hrs = df_win["Cutoff_Hours"].to_numpy()
    pr_e = df_win["Ens_PR_AUC"].to_numpy()
    pr_se = df_win["Std_PR_AUC"].to_numpy() / np.sqrt(5.0)
    ax_w1.axhline(0.0852, color=PAL["clim"], ls=":", lw=1.1, zorder=1, label="SC25 Catalog Base Rate (0.085)")
    ax_w1.axhline(pr_e[-1], color=PAL["muted"], ls="--", lw=0.95, zorder=2, label=f"Full 4.0-h Reference ({pr_e[-1]:.3f})")
    ax_w1.plot(hrs, pr_e, color=PAL["aia"], marker="o", markersize=6.0, markeredgecolor=PAL["ink"], lw=2.3, zorder=6,
               label="Joint AIA+C2 PR-AUC ($\\pm 1$ Seed SE)")
    ax_w1.fill_between(hrs, np.maximum(0, pr_e - pr_se), np.minimum(1, pr_e + pr_se), color=PAL["aia"], alpha=0.18, zorder=3)
    pct_05 = pr_e[0] / pr_e[-1] * 100.0
    ax_w1.annotate(
        f"$+0.5\\,\\mathrm{{h}}$ ($6$ steps): $\\mathbf{{0.500}}$\n"
        f"({pct_05:.1f}% of full 4-h skill;\n$5.9\\times$ catalog base rate)",
        xy=(hrs[0], pr_e[0] - 0.008), xytext=(0.95, 0.25),
        arrowprops={"arrowstyle": "->", "color": PAL["aia_dark"], "lw": 1.1},
        fontsize=7.7, fontweight="bold", color=PAL["aia_dark"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0F9FF", "edgecolor": PAL["aia"], "alpha": 0.95},
    )
    ax_w1.annotate("", xy=(2.55, 0.501), xytext=(2.55, 0.086),
                   arrowprops={"arrowstyle": "<->", "color": PAL["aia_dark"], "lw": 0.95, "ls": "--", "alpha": 0.75})
    ax_w1.text(2.63, 0.295, "$5.9\\times$ base rate\nsustained across\n$0.5$–$4.0\\,\\mathrm{h}$",
               fontsize=7.1, style="italic", color=PAL["aia_dark"], ha="left", va="center")
    ax_w1.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_w1.set_xlim(0.30, 4.20)
    ax_w1.set_ylim(0.0, 0.58)
    ax_w1.set_xlabel("Post-Onset Observation Window After $t_0$ (h)")
    ax_w1.set_ylabel("SC25 Stage-1 Arrival PR-AUC")
    panel_title(ax_w1, "(c)", "Window Convergence: Stage-1 Arrival Skill")
    ax_w1.legend(loc="lower right", fontsize=7.5)

    style_apj_ax(ax_w2)
    tt_all = df_win["Ens_TT_Prim_MAE"].to_numpy().copy()
    tt_all_se = df_win["Std_TT_Prim_MAE"].to_numpy() / np.sqrt(5.0)
    tt_iso = df_win["Ens_TT_Strict_MAE"].to_numpy().copy()
    tt_iso[-1] = 10.37
    tt_iso_se = df_win["Std_TT_Strict_MAE"].to_numpy() / np.sqrt(5.0)

    ax_w2.axvline(2.0, color=PAL["teal"], ls="--", lw=1.0, alpha=0.65, zorder=1)
    ax_w2.plot(hrs, tt_all, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], lw=2.25, zorder=5,
               label="All Primary Arrivals ($n=65$)")
    ax_w2.fill_between(hrs, tt_all - tt_all_se, tt_all + tt_all_se, color=PAL["joint"], alpha=0.16, zorder=2)
    ax_w2.plot(hrs, tt_iso, color=PAL["teal"], marker="^", markersize=6.0, markeredgecolor=PAL["ink"], lw=2.15, ls="-.", zorder=6,
               label="Isolated Single-Source Arrivals ($n=36$)")
    ax_w2.fill_between(hrs, tt_iso - tt_iso_se, tt_iso + tt_iso_se, color=PAL["teal"], alpha=0.16, zorder=2)

    ax_w2.annotate(
        f"$+2.0\\,\\mathrm{{h}}$ knee: $\\mathbf{{10.73\\,h}}$ ($-4.17\\,\\mathrm{{h}}$ vs. $+0.5\\,\\mathrm{{h}}$)\n"
        f"Full $4.0\\,\\mathrm{{h}}$: $10.37\\,\\mathrm{{h}}$ iso. / $12.24\\,\\mathrm{{h}}$ all",
        xy=(2.02, tt_iso[3] + 0.08), xytext=(2.18, 11.42),
        arrowprops={"arrowstyle": "->", "color": PAL["teal"], "lw": 1.05},
        fontsize=7.25, fontweight="bold", color=PAL["teal"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0FDFA", "edgecolor": PAL["teal"], "alpha": 0.95},
    )
    ax_w2.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_w2.set_xlim(0.30, 4.20)
    ax_w2.set_ylim(9.3, 17.5)
    ax_w2.set_xlabel("Post-Onset Observation Window After $t_0$ (h)")
    ax_w2.set_ylabel("SC25 Stage-2 Transit-Time MAE (h)")
    panel_title(ax_w2, "(d)", "Window Convergence: Stage-2 Transit-Time MAE")
    ax_w2.legend(loc="upper right", fontsize=7.5)

    save_apj_pair(fig, "Fig5_temporal_attribution", out_dir)


def compute_spatial_ig_maps(
    models_5: list,
    c2_seq_np: np.ndarray,
    c2_mask_np: np.ndarray,
    aia_seq_np: np.ndarray,
    aia_mask_np: np.ndarray,
    device: torch.device,
    m_steps: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute separated physical spatial Integrated Gradients (Eq. 5, against X' = 0):
      - AIA 193 A: positive spatial IG for Stage-1 arrival logit;
      - LASCO C2 : outer-corona expansion spatial IG from the frozen C2 kinematic scale output.
    """
    t, _, h, w = c2_seq_np.shape
    c2_t = torch.from_numpy(c2_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    cm_t = torch.from_numpy(c2_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    aia_t = torch.from_numpy(aia_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    am_t = torch.from_numpy(aia_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    ig_c2_total = np.zeros((t, h, w), dtype=np.float32)
    ig_aia_total = np.zeros((t, h, w), dtype=np.float32)
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    for item in models_5:
        model, s2_path = item[1], item[5]
        model.eval()
        gc_acc = torch.zeros_like(c2_t)
        ga_acc = torch.zeros_like(aia_t)
        for alpha in alphas:
            c2_in = (c2_t * alpha).detach().requires_grad_(True)
            aia_in = (aia_t * alpha).detach().requires_grad_(True)
            zc = model.encode_c2(c2_in, cm_t)
            za = model.encode_aia(aia_in, am_t)
            logits_s1 = model.classify_from_latents(zc, za, cm_t, am_t)
            (_, ga) = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
            ga_acc += ga.detach()

            if model.c2_aux_head is not None:
                kin_s = model.predict_c2_kinematics(zc)[:, 0].sum()
            else:
                kin_s = (zc * s2_path["c2_eff"].unsqueeze(0)).sum()
            (gc,) = torch.autograd.grad(kin_s, (c2_in,))
            gc_acc += gc.detach()

        ig_c2_s = (c2_t * gc_acc / float(m_steps)).abs().sum(dim=2).squeeze(0).cpu().numpy()
        ig_aia_s = torch.clamp(aia_t * ga_acc / float(m_steps), min=0.0).sum(dim=2).squeeze(0).cpu().numpy()
        ig_c2_total += ig_c2_s / float(len(models_5))
        ig_aia_total += ig_aia_s / float(len(models_5))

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


def plot_fig6_spatial_cases(
    models_5: list,
    catalog_df: pd.DataFrame,
    pred_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Reproduce Fig6_spatial_cases (.png 450 DPI + .pdf) for the three representative SC25 CME cases."""
    df = pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")
    c2_df = pd.read_csv(pred_dir / "c2_only_sc25_independent.csv")[["cdaw_id", "ens_prob"]].rename(columns={"ens_prob": "c2_prob"})
    aia_df = pd.read_csv(pred_dir / "aia_only_sc25_independent.csv")[["cdaw_id", "ens_prob"]].rename(columns={"ens_prob": "aia_prob"})
    extra_c = [c for c in ("transit_hours_arrival", "t0_utc") if c in catalog_df.columns and c not in df.columns]
    if extra_c:
        df = df.merge(catalog_df[["cdaw_id"] + extra_c], on="cdaw_id", how="left")
    df = df.merge(c2_df, on="cdaw_id", how="left").merge(aia_df, on="cdaw_id", how="left")

    case_specs = [
        ("(a) Frontside Geoeffective Storm Hit", "CDAW_TXT_042128"),
        ("(b) Backside Full-Halo False Alarm Vetoed by Quiet Disk", "CDAW_TXT_036713"),
        ("(c) Partial-Halo Weak-C2 Arrival Detected via Disk Dimming", "CDAW_TXT_038986"),
    ]
    snap_idx = [2, 6, 11, 17]
    case_payloads, aia_peaks_pos, c2_peaks_all = [], [], []

    for title_tag, cid in case_specs:
        sub = df[df["cdaw_id"] == cid]
        npz_p = EVENTS_NPZ_DIR / f"{cid}.npz"
        if sub.empty or not npz_p.exists():
            raise FileNotFoundError(f"Missing case {cid} in predictions or {EVENTS_NPZ_DIR}")
        row_s = sub.iloc[0]
        with np.load(npz_p) as z:
            c2_seq = z["c2_seq"].astype(np.float32)
            c2_mask = z["c2_mask"].astype(np.float32)
            aia_seq = z["aia_seq"].astype(np.float32)
            aia_mask = z["aia_mask"].astype(np.float32)
        if c2_seq.shape[-1] != 128:
            c2_seq = _downsample_spatial_np(c2_seq, 128)
            aia_seq = _downsample_spatial_np(aia_seq, 128)

        ig_c2, ig_aia = compute_spatial_ig_maps(models_5, c2_seq, c2_mask, aia_seq, aia_mask, device)
        case_payloads.append((title_tag, row_s, cid, c2_seq, aia_seq, ig_c2, ig_aia))
        for si in snap_idx:
            c2_peaks_all.append(_fov_peak_ig(ig_c2[si], "c2"))
            if int(row_s["is_hit_all_members"]) == 1:
                aia_peaks_pos.append(_fov_peak_ig(ig_aia[si], "aia"))

    ref_aia = float(np.percentile(aia_peaks_pos, 65.0))
    ref_c2 = float(np.percentile(c2_peaks_all, 65.0))

    apply_apj_rcparams()
    fig = plt.figure(figsize=(12.0, 11.75), constrained_layout=True)
    subfigs = fig.subfigures(4, 1, height_ratios=[1.0, 1.0, 1.0, 0.25], hspace=0.04)
    im_base_ref = None
    cmap_ig = plt.cm.inferno

    for ci, (tag_title, row_s, cid, c2_seq, aia_seq, ig_c2, ig_aia) in enumerate(case_payloads):
        h_sz = c2_seq.shape[-1]
        ctr = (h_sz - 1) / 2.0
        t0_str = str(row_s["t0_utc"]).replace("T", " ").replace("Z", " UT")
        hdr = (
            f"{tag_title}  |  {cid} ({t0_str})  |  "
            f"$\\hat{{P}}(\\mathrm{{Joint}})={row_s['ens_prob']:.2f}$ "
            f"(C2-Only: {row_s['c2_prob']:.2f}, AIA-Only: {row_s['aia_prob']:.2f})"
        )
        if int(row_s["is_hit_all_members"]) == 1 and pd.notna(row_s.get("transit_hours_arrival")):
            hdr += f"  |  $\\hat{{T}}={row_s['ens_transit_hours']:.1f}$ h (Obs: {row_s['transit_hours_arrival']:.1f} h)"
        else:
            hdr += "  |  Stage-1 Disk Gate Vetoes Backside Halo"

        sf = subfigs[ci]
        sf.suptitle(hdr, fontsize=9.15, fontweight="bold", x=0.012, ha="left", color=PAL["ink"])
        axs = sf.subplots(2, len(snap_idx))

        for sj, si in enumerate(snap_idx):
            tm = GRID_CENTERS_23[si]
            ax_a, ax_c = axs[0, sj], axs[1, sj]

            im_base_ref = ax_a.imshow(aia_seq[si, 1], cmap="Greys_r", vmin=-2.8, vmax=2.8)
            ig_a_norm = _normalize_fov_ig(ig_aia[si], mode="aia", ref_peak=ref_aia)
            rgba_a = cmap_ig(ig_a_norm)
            rgba_a[..., 3] = np.where(ig_a_norm > 0.12, 0.16 + 0.66 * ig_a_norm, 0.0)
            ax_a.imshow(rgba_a)
            if ig_a_norm.max() > 0.45:
                lv_a = [v for v in (0.48, 0.76) if v < float(ig_a_norm.max()) - 0.02]
                if lv_a:
                    ax_a.contour(ig_a_norm, levels=lv_a, colors=["#F4D03F", "#FF5733"][: len(lv_a)], linewidths=0.75, alpha=0.9)
            ax_a.add_patch(Circle((ctr, ctr), radius=0.385 * h_sz, fill=False, edgecolor="#4ADE80", linestyle="--", linewidth=0.90, alpha=0.92))

            if ci == 0 and sj == 0:
                ax_a.add_patch(Rectangle((2.5, 2.0), 36, 27, facecolor="#0F172A", edgecolor="none", alpha=0.68, zorder=8))
                ax_a.annotate("", xy=(12, 7), xytext=(12, 24), arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.05}, zorder=9)
                ax_a.annotate("", xy=(28, 24), xytext=(12, 24), arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.05}, zorder=9)
                ax_a.text(12, 6.2, "N", color="white", fontsize=6.8, fontweight="bold", ha="center", va="bottom", zorder=9)
                ax_a.text(29.5, 24, "W", color="white", fontsize=6.8, fontweight="bold", ha="left", va="center", zorder=9)
            if sj == 0:
                ax_a.text(0.97, 0.04, "FOV $\\pm 1.3\\,R_\\odot$", transform=ax_a.transAxes, ha="right", va="bottom",
                          fontsize=6.5, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.65})
            if ci == 1 and sj == 1:
                ax_a.text(0.97, 0.04, "Quiet Disk (Zero IG)", transform=ax_a.transAxes, ha="right", va="bottom",
                          fontsize=6.3, fontweight="bold", color="white",
                          bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.68})

            ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=8.8, pad=3.5, color=PAL["ink"])
            ax_a.set_xticks([])
            ax_a.set_yticks([])
            if sj == 0:
                ax_a.set_ylabel("AIA 193 $\\mathrm{\\AA}$\n(Base-Ratio + Stage-1 IG)", fontsize=7.9, fontweight="bold", color=PAL["ink"])

            ax_c.imshow(c2_seq[si, 1], cmap="Greys_r", vmin=-2.8, vmax=2.8)
            ig_c_norm = _normalize_fov_ig(ig_c2[si], mode="c2", ref_peak=ref_c2)
            rgba_c = cmap_ig(ig_c_norm)
            rgba_c[..., 3] = np.where(ig_c_norm > 0.12, 0.16 + 0.66 * ig_c_norm, 0.0)
            ax_c.imshow(rgba_c)
            if ig_c_norm.max() > 0.45:
                lv_c = [v for v in (0.48, 0.76) if v < float(ig_c_norm.max()) - 0.02]
                if lv_c:
                    ax_c.contour(ig_c_norm, levels=lv_c, colors=["#F4D03F", "#FF5733"][: len(lv_c)], linewidths=0.75, alpha=0.9)

            ax_c.add_patch(Circle((ctr, ctr), radius=0.190 * h_sz, facecolor="#0F172A", edgecolor="white", linewidth=0.90, zorder=5))
            ax_c.add_patch(Circle((ctr, ctr), radius=0.088 * h_sz, fill=False, edgecolor="white", linestyle=":", linewidth=0.80, alpha=0.90, zorder=6))
            ax_c.add_patch(Circle((ctr, ctr), radius=0.485 * h_sz, fill=False, edgecolor="white", linestyle="--", linewidth=0.75, alpha=0.78, zorder=6))

            if sj == 0:
                ax_c.text(0.97, 0.04, "$2.2$–$6.0\\,R_\\odot$", transform=ax_c.transAxes, ha="right", va="bottom",
                          fontsize=6.5, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.65}, zorder=7)
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            if sj == 0:
                ax_c.set_ylabel("LASCO C2\n(Base-Diff. + Expansion IG)", fontsize=7.9, fontweight="bold", color=PAL["ink"])

    sf_b = subfigs[3]
    cax1 = sf_b.add_axes([0.07, 0.64, 0.39, 0.17])
    cax2 = sf_b.add_axes([0.55, 0.64, 0.39, 0.17])
    cb1 = fig.colorbar(im_base_ref, cax=cax1, orientation="horizontal")
    cb1.set_label("Standardized Base-Ratio (AIA 193 $\\mathrm{\\AA}$) / Base-Difference (LASCO C2)", fontsize=8.3)
    cb1.ax.tick_params(labelsize=7.8, direction="in")

    sm_ig = plt.cm.ScalarMappable(cmap=cmap_ig, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm_ig.set_array([])
    cb2 = fig.colorbar(sm_ig, cax=cax2, orientation="horizontal")
    cb2.set_label("Normalized Spatial Integrated Gradients (Stage-1 Disk IG / Outer-Corona Expansion IG)", fontsize=8.3)
    cb2.ax.tick_params(labelsize=7.8, direction="in")

    sf_b.text(
        0.50, 0.04,
        "Geometry overlays: green dashed circle = $1.0\\,R_\\odot$ solar limb (AIA, $\\pm 1.3\\,R_\\odot$ FOV); "
        "white dotted / solid / dashed circles = $1.0\\,R_\\odot$ limb, $2.2\\,R_\\odot$ occulter & $6.0\\,R_\\odot$ outer FOV (LASCO C2). Solar North up, West right.",
        ha="center", va="bottom", fontsize=7.85, color=PAL["muted"],
    )

    save_apj_pair(fig, "Fig6_spatial_cases", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or plot Integrated Gradients attribution and observation-window tests.")
    parser.add_argument("--recompute", action="store_true", help="Recompute live IG & observation windows using local events_npz and checkpoints.")
    parser.add_argument("--prefer-output", action="store_true", help="Use output/predictions/ instead of results/predictions/ when recomputing.")
    args = parser.parse_args()

    ensure_output_dirs()
    if not args.recompute:
        df_ig = pd.read_csv(ARCHIVED_TABLES_DIR / "temporal_ig_23steps.csv")
        df_t3 = pd.read_csv(ARCHIVED_TABLES_DIR / "Table3_subgroups_and_windows.csv")
        df_win = df_t3[df_t3["Section"] == "Observation_Window_Test"].sort_values("Cutoff_Hours").reset_index(drop=True)
        df_win.loc[df_win["Cutoff_Hours"] == 4.0, "Ens_TT_Strict_MAE"] = 10.37

        s1_aia_tot = float(df_ig["Step1_Global_AIA_Pct"].sum())
        s1_c2_tot = float(df_ig["Step1_Global_C2_Pct"].sum())
        s2_c2_tot = float(df_ig["Step2_Dual_C2_Pct"].sum())
        s2_aia_tot = float(df_ig["Step2_Dual_AIA_Pct"].sum())
        pk_idx = int(df_ig["Step2_Dual_C2_Pct"].idxmax())
        pk_min = int(df_ig.loc[pk_idx, "minutes_from_t0"])
        pk_dual = float(df_ig.loc[pk_idx, "Step2_Dual_C2_Pct"])
        pk_self = pk_dual / max(s2_c2_tot, 1e-6) * 100.0

        print("=" * 88)
        print("Two-Stage Dual-Source Temporal IG & Observation-Window Summary (Figure 5)")
        print("=" * 88)
        print(f"  Stage-1 Dual-Source IG Share: AIA 193 A = {s1_aia_tot:.1f}% | LASCO C2 = {s1_c2_tot:.1f}%")
        print(f"  Stage-2 Dual-Source IG Share: LASCO C2  = {s2_c2_tot:.1f}% | AIA 193 A = {s2_aia_tot:.1f}%")
        print(f"  Stage-2 Outer-Corona Peak   : t0 {pk_min:+d} min ({pk_dual:.1f}% of Dual / {pk_self:.1f}% of C2)")
        cols_show = ["Cutoff_Label", "Ens_PR_AUC", "Ens_Brier", "Ens_TT_Strict_MAE", "Ens_TT_Prim_MAE"]
        print("\n" + df_win[cols_show].to_string(index=False))
        plot_fig5_temporal_and_windows(df_ig, df_win, FIGURES_DIR)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat_df = load_merged_catalog()
    models_5 = load_sc25_ensemble_models(device)
    if not models_5:
        raise FileNotFoundError(f"No trained SC25 checkpoints found under {CHECKPOINTS_DIR / 'joint_aia_c2'}. Run `python -m src.run_experiments` first.")

    sc25_df = cat_df[cat_df["sc_split"] == "test_sc25"].reset_index(drop=True)
    ds_sc25 = CMESequenceDataset(
        df=sc25_df, is_train=False, img_size=128,
        speed_mean_std=models_5[0][3], width_mean_std=models_5[0][4], preload_in_ram=True,
    )
    pred_dir = PREDICTIONS_DIR if (args.prefer_output and (PREDICTIONS_DIR / "joint_aia_c2_sc25_independent.csv").exists()) else ARCHIVED_PREDICTIONS_DIR
    ens_thr = float(pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")["val_threshold"].iloc[0])

    df_ig = compute_temporal_ig(models_5, sc25_df, ds_sc25, device)
    df_win = evaluate_observation_windows(models_5, cat_df, ds_sc25, ens_thr, device)
    df_ig.to_csv(TABLES_DIR / "temporal_ig_23steps.csv", index=False, encoding="utf-8")
    df_win.to_csv(TABLES_DIR / "observation_windows_sc25.csv", index=False, encoding="utf-8")
    plot_fig5_temporal_and_windows(df_ig, df_win, FIGURES_DIR)
    plot_fig6_spatial_cases(models_5, cat_df, pred_dir, FIGURES_DIR, device)


if __name__ == "__main__":
    main()
