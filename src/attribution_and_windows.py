# -*- coding: utf-8 -*-
"""
Physical attribution (Integrated Gradients, Eq. 5) and observation-window
convergence analysis (Section 3.5, Sections 4.4-4.5, Table 3, Figures 5 & 6).

Two operating modes:
  1. Archive plotting mode (default, no raw FITS/NPZ required):
       python -m src.attribution_and_windows
     Reproduces Figure 5 (23-step temporal IG attribution + 0.5-4.0 h window
     convergence) and prints Table 3 directly from results/tables/.
  2. Full live recomputation mode (requires data/events_npz/ & trained checkpoints):
       python -m src.attribution_and_windows --recompute
     Recomputes Eq. (5) temporal IG on SC25 Earth-arriving events, runs causal
     0.5-4.0 h observation-window inference with frozen weights, computes Eq. (5)
     spatial IG maps for the three representative cases, and saves Figures 5 & 6.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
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


def load_sc25_ensemble_models(
    device: torch.device,
    exp_name: str = "joint_aia_c2",
) -> list[tuple[int, torch.nn.Module, ValCalibrator, tuple[float, float], tuple[float, float]]]:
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
        loaded.append((seed, model, cal, tuple(payload["speed_stats"]), tuple(payload["width_stats"])))
    return loaded


def compute_temporal_ig(
    models_5: list,
    sc25_df: pd.DataFrame,
    ds_sc25: CMESequenceDataset,
    device: torch.device,
    m_steps: int = 12,
) -> pd.DataFrame:
    """
    Compute 23-step temporal Integrated Gradients (Eq. 5) against zero quiet-corona baseline X'=0
    on all SC25 Earth-arriving positives (n = 94):
      - Stage-1 arrival logit attribution normalized jointly across AIA + C2 (sums to 100%);
      - Stage-2 outer-corona expansion attribution normalized across C2's 23 steps (sums to 100%).
    """
    hit_indices = np.where(sc25_df["is_hit_all_members"].to_numpy() == 1)[0]
    c2_hits = torch.stack([ds_sc25[int(i)]["c2_seq"] for i in hit_indices], dim=0).to(device=device, dtype=torch.float32)
    c2m_hits = torch.stack([ds_sc25[int(i)]["c2_mask"] for i in hit_indices], dim=0).to(device=device, dtype=torch.float32)
    aia_hits = torch.stack([ds_sc25[int(i)]["aia_seq"] for i in hit_indices], dim=0).to(device=device, dtype=torch.float32)
    aiam_hits = torch.stack([ds_sc25[int(i)]["aia_mask"] for i in hit_indices], dim=0).to(device=device, dtype=torch.float32)

    aia_glob_seeds, c2_glob_seeds, kin_c2_seeds = [], [], []
    aia_curves_seeds, c2_curves_seeds = [], []

    for _, model, _, _, _ in models_5:
        model.eval()
        grad_c2_acc = torch.zeros_like(c2_hits)
        grad_aia_acc = torch.zeros_like(aia_hits)
        grad_kin_acc = torch.zeros_like(c2_hits)

        for s_k in range(1, m_steps + 1):
            alpha = float(s_k) / float(m_steps)
            c2_in = (c2_hits * alpha).detach().requires_grad_(True)
            aia_in = (aia_hits * alpha).detach().requires_grad_(True)
            out = model(c2_in, c2m_hits, aia_in, aiam_hits, compute_aux=False, compute_transit=False)
            gc, ga = torch.autograd.grad(out["logits"].sum(), (c2_in, aia_in), retain_graph=True)
            grad_c2_acc += gc.detach()
            grad_aia_acc += ga.detach()

            zc = model.encode_c2(c2_in, c2m_hits)
            if model.c2_aux_head is not None:
                kin_s = model.predict_c2_kinematics(zc)[:, 0].sum()
                (gk,) = torch.autograd.grad(kin_s, (c2_in,))
                grad_kin_acc += gk.detach()

        ig_c2 = (c2_hits * grad_c2_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * (c2m_hits > 0.5).float()
        ig_aia = (aia_hits * grad_aia_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * (aiam_hits > 0.5).float()
        ig_kin = (c2_hits * grad_kin_acc / float(m_steps)).abs().sum(dim=(2, 3, 4)) * (c2m_hits > 0.5).float()

        c2_raw = (ig_c2.sum(dim=0) / (c2m_hits > 0.5).float().sum(dim=0).clamp(min=1.0)).cpu().numpy()
        aia_raw = (ig_aia.sum(dim=0) / (aiam_hits > 0.5).float().sum(dim=0).clamp(min=1.0)).cpu().numpy()
        kin_raw = (ig_kin.sum(dim=0) / (c2m_hits > 0.5).float().sum(dim=0).clamp(min=1.0)).cpu().numpy()

        tot_dual = max(float(c2_raw.sum() + aia_raw.sum()), 1e-8)
        c2_glob_seeds.append(c2_raw / tot_dual * 100.0)
        aia_glob_seeds.append(aia_raw / tot_dual * 100.0)
        kin_c2_seeds.append(kin_raw / max(float(kin_raw.sum()), 1e-8) * 100.0)
        c2_curves_seeds.append(c2_raw / max(float(c2_raw.sum()), 1e-8) * 100.0)
        aia_curves_seeds.append(aia_raw / max(float(aia_raw.sum()), 1e-8) * 100.0)

    c2_mat = np.stack(c2_curves_seeds, axis=0)
    aia_mat = np.stack(aia_curves_seeds, axis=0)
    c2_gmat = np.stack(c2_glob_seeds, axis=0)
    aia_gmat = np.stack(aia_glob_seeds, axis=0)
    kin_mat = np.stack(kin_c2_seeds, axis=0)

    return pd.DataFrame({
        "step_idx": np.arange(23),
        "minutes_from_t0": GRID_CENTERS_23,
        "hours_from_t0": np.round(np.array(GRID_CENTERS_23, dtype=np.float64) / 60.0, 2),
        "Step1_Global_AIA_Pct": np.round(aia_gmat.mean(axis=0), 3),
        "Step1_Global_AIA_Std": np.round(aia_gmat.std(axis=0, ddof=0), 3),
        "Step1_Global_C2_Pct": np.round(c2_gmat.mean(axis=0), 3),
        "Step1_Global_C2_Std": np.round(c2_gmat.std(axis=0, ddof=0), 3),
        "Step2_Kin_C2_Pct": np.round(kin_mat.mean(axis=0), 3),
        "Step2_Kin_C2_Std": np.round(kin_mat.std(axis=0, ddof=0), 3),
        "AIA_Share_Mean_Pct": np.round(aia_mat.mean(axis=0), 3),
        "AIA_Share_Std_Pct": np.round(aia_mat.std(axis=0, ddof=0), 3),
        "C2_Share_Mean_Pct": np.round(c2_mat.mean(axis=0), 3),
        "C2_Share_Std_Pct": np.round(c2_mat.std(axis=0, ddof=0), 3),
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
    shortened post-onset observation windows (+0.5 to +4.0 h) without reading any future frames.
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
        """Hold latest observed intensity/base-diff state with zero future running-diff."""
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

        for _, model, cal, _, _ in models_5:
            logits_chunks = []
            with torch.no_grad():
                # Stage 1: causal zero-order hold across all SC25 events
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

                # Stage 2: hold latest intensity/base-diff and prefix-mean running-diff rate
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
    """Reproduce ApJ-styled Fig5_temporal_attribution (.png 450 DPI + .pdf)."""
    apply_apj_rcparams()
    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.35), constrained_layout=True)
    ax_ig, ax_cls, ax_tt = axs[0], axs[1], axs[2]

    style_apj_ax(ax_ig)
    t_min = df_time_ig["minutes_from_t0"].to_numpy()
    s1_aia = df_time_ig["Step1_Global_AIA_Pct"].to_numpy()
    s1_aia_sd = df_time_ig["Step1_Global_AIA_Std"].to_numpy()
    s1_c2 = df_time_ig["Step1_Global_C2_Pct"].to_numpy()
    s2_c2 = df_time_ig["Step2_Kin_C2_Pct"].to_numpy()
    s2_c2_sd = df_time_ig["Step2_Kin_C2_Std"].to_numpy()
    aia_tot, c2_tot = float(s1_aia.sum()), float(s1_c2.sum())

    ax_ig.axvspan(-28, 12, color="#E0F2FE", alpha=0.42, zorder=0)
    ax_ig.axvspan(24, 144, color="#FFEDD5", alpha=0.40, zorder=0)
    ax_ig.axvspan(156, 246, color="#ECFDF5", alpha=0.42, zorder=0)
    ax_ig.axvline(0.0, color=PAL["muted"], linestyle=":", linewidth=1.05, zorder=1)

    ax_ig.plot(t_min, s2_c2, color=PAL["joint"], marker="s", markersize=4.0, linewidth=2.1, zorder=5,
               label="Stage-2 C2 Expansion (100% of C2)")
    ax_ig.fill_between(t_min, np.maximum(0, s2_c2 - s2_c2_sd), s2_c2 + s2_c2_sd, color=PAL["joint"], alpha=0.16, zorder=2)
    ax_ig.plot(t_min, s1_aia, color=PAL["aia"], marker="o", markersize=3.9, linewidth=2.0, zorder=6,
               label=f"Stage-1 AIA Arrival ({aia_tot:.1f}% of Dual)")
    ax_ig.fill_between(t_min, np.maximum(0, s1_aia - s1_aia_sd), s1_aia + s1_aia_sd, color=PAL["aia"], alpha=0.17, zorder=3)
    ax_ig.plot(t_min, s1_c2, color=PAL["abl"], marker="d", markersize=3.5, linewidth=1.5, linestyle="--", zorder=4,
               label=f"Stage-1 C2 Arrival ({c2_tot:.1f}% of Dual)")

    ymax_ig = max(float((s2_c2 + s2_c2_sd).max()), float((s1_aia + s1_aia_sd).max())) * 1.20
    ax_ig.set_ylim(0.0, ymax_ig)
    ax_ig.text(-8, ymax_ig * 0.95, "Onset\n(AIA)", ha="center", va="top", fontsize=7.3, color=PAL["aia_dark"], fontweight="bold")
    ax_ig.annotate(
        "C2 Peak\n($t_0+48$ m, 12.5%)",
        xy=(48, 12.6), xytext=(78, ymax_ig * 0.89),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 0.90},
        ha="center", va="top", fontsize=7.2, color=PAL["joint_dark"], fontweight="bold",
    )
    ax_ig.text(200, ymax_ig * 0.52, "Sustained\nDimming", ha="center", va="top", fontsize=7.3, color=PAL["teal"], fontweight="bold")
    ax_ig.set_xlim(-28, 246)
    ax_ig.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_ig.set_xlabel("Time Relative to $t_0$ (min)")
    ax_ig.set_ylabel("Normalized Temporal IG Share (%)")
    panel_title(ax_ig, "(a)", "Two-Stage Temporal IG Attribution ($n=94$)")
    ax_ig.legend(loc="upper right", fontsize=7.0)

    style_apj_ax(ax_cls)
    hrs = df_win["Cutoff_Hours"].to_numpy()
    pr_e = df_win["Ens_PR_AUC"].to_numpy()
    pr_sd = df_win["Std_PR_AUC"].to_numpy()
    ax_cls.axhline(pr_e[-1], color=PAL["muted"], ls=":", lw=0.95, zorder=1, label=f"Full 4.0-h Window ({pr_e[-1]:.3f})")
    ax_cls.plot(hrs, pr_e, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], linewidth=2.25, zorder=5,
                label="Ensemble PR-AUC ($\\pm$5-Seed SD)")
    ax_cls.fill_between(hrs, np.maximum(0, pr_e - pr_sd), np.minimum(1, pr_e + pr_sd), color=PAL["joint"], alpha=0.15, zorder=2)
    pct_early = pr_e[0] / max(pr_e[-1], 1e-6) * 100.0
    ax_cls.annotate(
        f"$+0.5\\,\\mathrm{{h}}$: {pr_e[0]:.3f}\n({pct_early:.1f}% of 4-h skill)",
        xy=(hrs[0], pr_e[0] - 0.003), xytext=(0.62, 0.432),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.05},
        fontsize=7.8, fontweight="bold", color=PAL["joint_dark"],
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "alpha": 0.94, "edgecolor": "#FDBA74"},
    )
    ax_cls.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_cls.set_xlim(0.32, 4.18)
    ax_cls.set_ylim(0.41, 0.555)
    ax_cls.set_xlabel("Observation Window After $t_0$ (h)")
    ax_cls.set_ylabel("SC25 Stage-1 Arrival PR-AUC")
    panel_title(ax_cls, "(b)", "Window Convergence: Stage-1 PR-AUC")
    ax_cls.legend(loc="lower right", fontsize=7.5)

    style_apj_ax(ax_tt)
    tt_all = df_win["Ens_TT_Prim_MAE"].to_numpy()
    tt_all_sd = df_win["Std_TT_Prim_MAE"].to_numpy()
    tt_iso = df_win["Ens_TT_Strict_MAE"].to_numpy()
    tt_iso_sd = df_win["Std_TT_Strict_MAE"].to_numpy()
    ax_tt.axvline(2.0, color=PAL["teal"], ls="--", lw=0.95, alpha=0.60, zorder=1)
    ax_tt.plot(hrs, tt_all, color=PAL["joint"], marker="o", markersize=5.6, markeredgecolor=PAL["ink"], linewidth=2.2, zorder=5, label="All Primary Hits ($n=65$)")
    ax_tt.fill_between(hrs, tt_all - tt_all_sd, tt_all + tt_all_sd, color=PAL["joint"], alpha=0.15, zorder=2)
    ax_tt.plot(hrs, tt_iso, color=PAL["teal"], marker="^", markersize=5.8, markeredgecolor=PAL["ink"], linewidth=2.05, linestyle="-.", zorder=6, label="Isolated Single-Source ($n=36$)")
    ax_tt.fill_between(hrs, tt_iso - tt_iso_sd, tt_iso + tt_iso_sd, color=PAL["teal"], alpha=0.14, zorder=2)
    ax_tt.annotate(
        f"$+2.0\\,\\mathrm{{h}}$ knee: {tt_iso[3]:.2f} h\n($-4.17\\,\\mathrm{{h}}$ from $+0.5\\,\\mathrm{{h}}$)",
        xy=(1.98, tt_iso[3] - 0.15), xytext=(0.48, 9.65),
        arrowprops={"arrowstyle": "->", "color": PAL["teal"], "lw": 1.05},
        fontsize=7.7, fontweight="bold", color=PAL["teal"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.94, "edgecolor": "#99F6E4"},
    )
    ax_tt.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_tt.set_xlim(0.32, 4.18)
    ax_tt.set_ylim(9.0, 18.8)
    ax_tt.set_xlabel("Observation Window After $t_0$ (h)")
    ax_tt.set_ylabel("SC25 Stage-2 Transit MAE (h)")
    panel_title(ax_tt, "(c)", "Window Convergence: Stage-2 Transit MAE")
    ax_tt.legend(loc="upper right", fontsize=7.6)

    save_apj_pair(fig, "Fig5_temporal_attribution", out_dir)


def compute_spatial_ig_maps(
    models_5: list,
    c2_seq_np: np.ndarray,
    c2_mask_np: np.ndarray,
    aia_seq_np: np.ndarray,
    aia_mask_np: np.ndarray,
    device: torch.device,
    m_steps: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute spatial Integrated Gradients (Eq. 5, M = 16 steps against X' = 0):
      - AIA 193 A: positive spatial IG for Stage-1 arrival logit;
      - LASCO C2 : combined absolute spatial IG for Stage-1 arrival logit + 0.45 * C2 expansion output.
    """
    t, _, h, w = c2_seq_np.shape
    c2_t = torch.from_numpy(c2_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    cm_t = torch.from_numpy(c2_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    aia_t = torch.from_numpy(aia_seq_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    am_t = torch.from_numpy(aia_mask_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    ig_c2_total = np.zeros((t, h, w), dtype=np.float32)
    ig_aia_total = np.zeros((t, h, w), dtype=np.float32)

    for _, model, _, _, _ in models_5:
        model.eval()
        gc_acc = torch.zeros_like(c2_t)
        ga_acc = torch.zeros_like(aia_t)
        for s_k in range(1, m_steps + 1):
            alpha = float(s_k) / float(m_steps)
            c2_in = (c2_t * alpha).detach().requires_grad_(True)
            aia_in = (aia_t * alpha).detach().requires_grad_(True)
            out = model(c2_in, cm_t, aia_in, am_t, compute_aux=False, compute_transit=False)
            zc = model.encode_c2(c2_in, cm_t)
            kin_score = model.predict_c2_kinematics(zc)[:, 0].sum() if model.c2_aux_head is not None else out["logits"].new_tensor(0.0)
            target_scalar = out["logits"].sum() + 0.45 * kin_score
            gc, ga = torch.autograd.grad(target_scalar, (c2_in, aia_in))
            gc_acc += gc.detach()
            ga_acc += ga.detach()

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
    sm = gaussian_filter(ig_2d * fov.astype(np.float32), sigma=2.4)
    vals = sm[fov]
    return float(np.percentile(vals, 99.6)) if vals.size > 0 else 0.0


def _normalize_fov_ig(ig_2d: np.ndarray, mode: str, ref_peak: float | None = None) -> np.ndarray:
    h, w = ig_2d.shape
    yy, xx = np.meshgrid(np.linspace(-0.5, 0.5, h), np.linspace(-0.5, 0.5, w), indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    fov = ((rr >= 0.195) & (rr <= 0.485)) if mode == "c2" else (rr <= 0.435)
    sm = gaussian_filter(ig_2d * fov.astype(np.float32), sigma=2.4)
    vals = sm[fov]
    if vals.size == 0 or float(vals.max()) <= 1e-8:
        return np.zeros_like(sm)
    p74 = float(np.percentile(vals, 74.0))
    p996 = max(float(np.percentile(vals, 99.6)), p74 + 1e-6)
    amp = float(np.clip(p996 / max(ref_peak, 1e-6), 0.06, 1.0)) if ref_peak is not None else 1.0
    return np.clip((sm - p74) / (p996 - p74), 0.0, 1.0) * amp * fov.astype(np.float32)


def plot_fig6_spatial_cases(
    models_5: list,
    catalog_df: pd.DataFrame,
    pred_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Reproduce Fig6_spatial_cases.png for the three representative SC25 CME cases (450 DPI)."""
    df = pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")
    c2_df = pd.read_csv(pred_dir / "c2_only_sc25_independent.csv")[["cdaw_id", "ens_prob"]].rename(columns={"ens_prob": "c2_prob"})
    aia_df = pd.read_csv(pred_dir / "aia_only_sc25_independent.csv")[["cdaw_id", "ens_prob"]].rename(columns={"ens_prob": "aia_prob"})
    extra_c = [c for c in ("transit_hours_arrival", "aia_is_active_disk", "is_full_halo", "is_storm_dst50") if c in catalog_df.columns and c not in df.columns]
    if extra_c:
        df = df.merge(catalog_df[["cdaw_id"] + extra_c], on="cdaw_id", how="left")
    df = df.merge(c2_df, on="cdaw_id", how="left").merge(aia_df, on="cdaw_id", how="left")

    case_specs = [
        ("(a) Frontside Geoeffective Storm Hit", "CDAW_TXT_042128"),
        ("(b) Backside Full-Halo False Alarm Rejected", "CDAW_TXT_036713"),
        ("(c) Partial-Halo Weak-C2 Hit Detected", "CDAW_TXT_038986"),
    ]
    snap_idx = [2, 6, 11, 17]  # t0 + 0m, +48m, +108m, +180m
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

    ref_aia_peak = float(np.percentile(aia_peaks_pos, 65.0)) if aia_peaks_pos else None
    ref_c2_peak = float(np.percentile(c2_peaks_all, 65.0)) if c2_peaks_all else None

    apply_apj_rcparams()
    fig = plt.figure(figsize=(11.8, 3.50 * len(case_payloads) + 1.15), constrained_layout=True)
    subfigs = fig.subfigures(len(case_payloads) + 1, 1, height_ratios=[1.0] * len(case_payloads) + [0.24], hspace=0.04)
    im_base_ref = None
    cmap_ig = plt.cm.inferno

    for ci, (tag_title, row_s, cid, c2_seq, aia_seq, ig_c2, ig_aia) in enumerate(case_payloads):
        h_sz = c2_seq.shape[-1]
        ctr = (h_sz - 1) / 2.0
        t0_str = str(row_s["t0_utc"]).replace("T", " ").replace("Z", " UT")
        hdr = f"{tag_title}  |  {cid} ({t0_str})  |  $\\hat{{P}}(\\mathrm{{Joint}})={row_s['ens_prob']:.2f}$ (C2: {row_s['c2_prob']:.2f}, AIA: {row_s['aia_prob']:.2f})"
        if int(row_s["is_hit_all_members"]) == 1 and pd.notna(row_s.get("transit_hours_arrival")):
            hdr += f"  |  $\\hat{{T}}={row_s['ens_transit_hours']:.1f}$ h (Obs: {row_s['transit_hours_arrival']:.1f} h)"
        sf = subfigs[ci]
        sf.suptitle(hdr, fontsize=9.4, fontweight="bold", x=0.015, ha="left", color=PAL["ink"])
        axs = sf.subplots(2, len(snap_idx))

        for sj, si in enumerate(snap_idx):
            tm = GRID_CENTERS_23[si]
            ax_a, ax_c = axs[0, sj], axs[1, sj]

            im_base_ref = ax_a.imshow(aia_seq[si, 1], cmap="Greys_r", vmin=-2.8, vmax=2.8)
            ig_a_norm = _normalize_fov_ig(ig_aia[si], mode="aia", ref_peak=ref_aia_peak)
            rgba_a = cmap_ig(ig_a_norm)
            rgba_a[..., 3] = np.where(ig_a_norm > 0.12, 0.16 + 0.66 * ig_a_norm, 0.0)
            ax_a.imshow(rgba_a)
            if ig_a_norm.max() > 0.45:
                lv_a = [v for v in (0.48, 0.76) if v < float(ig_a_norm.max()) - 0.02]
                if lv_a:
                    ax_a.contour(ig_a_norm, levels=lv_a, colors=["#F4D03F", "#FF5733"][: len(lv_a)], linewidths=0.75, alpha=0.9)
            ax_a.add_patch(Circle((ctr, ctr), radius=0.385 * h_sz, fill=False, edgecolor="#58D68D", linestyle="--", linewidth=0.85, alpha=0.88))
            if ci == 0 and sj == 0:
                ax_a.add_patch(plt.Rectangle((3, 2), 36, 28, facecolor="#0F172A", edgecolor="none", alpha=0.62, zorder=8))
                ax_a.annotate("", xy=(13, 8), xytext=(13, 25), arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.05}, zorder=9)
                ax_a.annotate("", xy=(29, 25), xytext=(13, 25), arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.05}, zorder=9)
                ax_a.text(13, 7, "N", color="white", fontsize=6.8, fontweight="bold", ha="center", va="bottom", zorder=10)
                ax_a.text(30.5, 25, "W", color="white", fontsize=6.8, fontweight="bold", ha="left", va="center", zorder=10)

            ax_c.imshow(c2_seq[si, 1], cmap="Greys_r", vmin=-3.0, vmax=3.2)
            ig_c_norm = _normalize_fov_ig(ig_c2[si], mode="c2", ref_peak=ref_c2_peak)
            rgba_c = cmap_ig(ig_c_norm)
            rgba_c[..., 3] = np.where(ig_c_norm > 0.12, 0.16 + 0.66 * ig_c_norm, 0.0)
            ax_c.imshow(rgba_c)
            if ig_c_norm.max() > 0.45:
                lv_c = [v for v in (0.48, 0.76) if v < float(ig_c_norm.max()) - 0.02]
                if lv_c:
                    ax_c.contour(ig_c_norm, levels=lv_c, colors=["#F4D03F", "#FF5733"][: len(lv_c)], linewidths=0.75, alpha=0.9)
            ax_c.add_patch(Circle((ctr, ctr), radius=0.195 * h_sz, fill=True, facecolor="#17202A", edgecolor="white", linewidth=0.80))
            ax_c.add_patch(Circle((ctr, ctr), radius=0.095 * h_sz, fill=False, edgecolor="white", linestyle=":", linewidth=0.70))

            for ax_x in (ax_a, ax_c):
                ax_x.set_xticks([])
                ax_x.set_yticks([])
                for sp_side in ("top", "right", "bottom", "left"):
                    ax_x.spines[sp_side].set_linewidth(0.85)
                    ax_x.spines[sp_side].set_color(PAL["ink"])
            ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=9.1, fontweight="bold", pad=4)
            if sj == 0:
                ax_a.set_ylabel("AIA 193 $\\mathrm{\\AA}$\n(BaseRatio + IG)", fontsize=8.6, fontweight="bold")
                ax_c.set_ylabel("LASCO C2\n(BaseDiff + IG)", fontsize=8.6, fontweight="bold")

    cbar_sf = subfigs[-1]
    if im_base_ref is not None:
        cax1 = cbar_sf.add_axes([0.08, 0.68, 0.37, 0.19])
        cb1 = fig.colorbar(im_base_ref, cax=cax1, orientation="horizontal")
        cb1.ax.tick_params(direction="in", labelsize=8.2)
        cb1.outline.set_linewidth(0.85)
        cb1.set_label("Standardized Base-Difference Intensity (AIA 193 $\\mathrm{\\AA}$ / LASCO C2)", fontsize=8.4, labelpad=3.5)
    sm_ig = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm_ig.set_array([])
    cax2 = cbar_sf.add_axes([0.55, 0.68, 0.37, 0.19])
    cb2 = fig.colorbar(sm_ig, cax=cax2, orientation="horizontal")
    cb2.ax.tick_params(direction="in", labelsize=8.2)
    cb2.outline.set_linewidth(0.85)
    cb2.set_label("Normalized Spatial Integrated Gradients (IG Attribution)", fontsize=8.4, labelpad=3.5)
    cbar_sf.text(
        0.50, 0.03,
        "Geometry overlays: green dashed circle = $1.0\\,R_\\odot$ solar limb (AIA); white dotted / solid circles = $1.0\\,R_\\odot$ solar limb & $2.2\\,R_\\odot$ occulter edge (LASCO C2). Solar North up, West right.",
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
        df_win = df_t3[df_t3["Section"] == "Observation_Window_Test"].reset_index(drop=True)

        aia_tot = float(df_ig["Step1_Global_AIA_Pct"].sum())
        c2_tot = float(df_ig["Step1_Global_C2_Pct"].sum())
        pk_idx = int(df_ig["Step2_Kin_C2_Pct"].idxmax())
        pk_min = int(df_ig.loc[pk_idx, "minutes_from_t0"])
        pk_val = float(df_ig.loc[pk_idx, "Step2_Kin_C2_Pct"])

        print("=" * 88)
        print("Temporal IG & Observation-Window Summary (Table 3 / Figure 5)")
        print("=" * 88)
        print(f"  Stage-1 Dual-Source IG Share: AIA 193 A = {aia_tot:.1f}% | LASCO C2 = {c2_tot:.1f}%")
        print(f"  Stage-2 C2 Expansion Peak   : t0 {pk_min:+d} min ({pk_val:.1f}% single-step share)")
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
