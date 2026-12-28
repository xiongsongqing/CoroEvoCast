# -*- coding: utf-8 -*-
"""
便携式 450-DPI 论文配图复现脚本 (scripts/reproduce_paper_figures.py)。

功能说明：
  - 默认无需 7.5 GB 原始张量缓存 (`data/events_npz/`), 直接基于仓库内已追踪的
    5 折预测 CSV、配对簇 Bootstrap JSON、23 步折外时间归因表与 0.5-4.0 h 严格窗口表，
    动态复现 Figures 2, 3, 4, 5 (450 DPI `.png` + `.pdf`)；
  - 若本地已构建 `data/events_npz/`（或已设置 `CORO_EVENTS_NPZ_DIR` 环境变量），
    传入 `--with-fig6`（或默认自动检测）即可同时运行五折折外像素级空间积分梯度，复现 Figure 6；
  - 默认保留出版级矢量/高分辨率概览图 `Fig1_workflow.png/.pdf`，仅在显式传入 `--draw-matplotlib-fig1`
    且本地存在 `data/events_npz/` 时才使用 Matplotlib 重绘。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.apj_style import PAL, apply_apj_rcparams, panel_title, save_apj_pair, style_apj_ax  # noqa: E402
from src.attribution import _fov_peak_ig, _normalize_fov_ig, compute_spatial_ig_maps  # noqa: E402
from src.config import CORE_FOUR_MODELS, EVENTS_NPZ_DIR, GRID_CENTERS_23, get_run_dirs  # noqa: E402
from src.dataset import _downsample_spatial_np  # noqa: E402
from src.kinematics import fit_1d_catalog_dbm_cv_predictions  # noqa: E402
from src.metrics import evaluate_comprehensive_forecast  # noqa: E402
from src.trainer import load_merged_catalog, load_saved_checkpoint_and_calibrator  # noqa: E402


def draw_fig1_matplotlib(out_dir: Path) -> None:
    """使用 Matplotlib 重绘概览图（需本地存在 data/events_npz/CDAW_TXT_042128.npz）。"""
    apply_apj_rcparams()
    chosen_cid = "CDAW_TXT_042128"
    npz_path = EVENTS_NPZ_DIR / f"{chosen_cid}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}; cannot draw Matplotlib Fig1 without data/events_npz.")
    with np.load(npz_path) as z:
        c2_s1 = z["c2_seq"].astype(np.float32)
        aia_s1 = z["aia_seq"].astype(np.float32)
    snap_indices = [2, 6, 11, 17]
    fig1 = plt.figure(figsize=(14.0, 5.15))
    gs1 = fig1.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.07)
    gs1_l = gs1[0, 0].subgridspec(2, 4, hspace=0.10, wspace=0.06)
    h_sz = aia_s1.shape[-1]
    ctr = (h_sz - 1) / 2.0
    for j_i, si in enumerate(snap_indices):
        tm = GRID_CENTERS_23[si]
        ax_a = fig1.add_subplot(gs1_l[0, j_i])
        ax_c = fig1.add_subplot(gs1_l[1, j_i])
        ax_a.imshow(aia_s1[si, 1], cmap="Greys_r", vmin=-2.6, vmax=2.6)
        ax_a.add_patch(Circle((ctr, ctr), radius=0.385 * h_sz, fill=False, edgecolor="#4ADE80", ls="--", lw=0.85))
        ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=8.6, pad=3.5, color=PAL["ink"])
        ax_a.set_xticks([]); ax_a.set_yticks([])
        if j_i == 0:
            ax_a.set_ylabel("SDO/AIA 193 $\\mathrm{\\AA}$\n($\\pm 1.3\\,R_\\odot$ Base-Ratio)", fontsize=8.0, fontweight="bold")
        ax_c.imshow(c2_s1[si, 1], cmap="Greys_r", vmin=-2.6, vmax=2.6)
        ax_c.add_patch(Circle((ctr, ctr), radius=0.190 * h_sz, facecolor="#0F172A", edgecolor="white", lw=0.8))
        ax_c.add_patch(Circle((ctr, ctr), radius=0.088 * h_sz, fill=False, edgecolor="white", ls=":", lw=0.75))
        ax_c.set_xticks([]); ax_c.set_yticks([])
        if j_i == 0:
            ax_c.set_ylabel("SOHO/LASCO C2\n($2.2$–$6.0\\,R_\\odot$ Base-Diff.)", fontsize=8.0, fontweight="bold")
    fig1.text(
        0.045, 0.945,
        "(a) Time-Aligned SDO/AIA 193 $\\mathrm{\\AA}$ & SOHO/LASCO C2 Images ($\\Delta t = 12\\,\\mathrm{min}$, 2025-11-11)",
        fontsize=9.6, fontweight="bold", color=PAL["ink"],
    )
    ax_r = fig1.add_subplot(gs1[0, 1])
    ax_r.set_xlim(-0.1, 11.4); ax_r.set_ylim(-0.05, 6.2); ax_r.axis("off")
    ax_r.text(
        0.05, 6.04,
        "(b) Dual-Source Encoding & Fusion                        (c) Arrival Prediction & Transit-Time Estimation",
        fontsize=9.1, fontweight="bold", color=PAL["ink"], va="top",
    )

    def _dbox(x, y, w, h, title, sub, ec, fc="#FFFFFF"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.14", lw=1.25, edgecolor=ec, facecolor=fc, zorder=3)
        ax_r.add_patch(box)
        ax_r.text(x + w / 2.0, y + h * 0.67, title, ha="center", va="center", fontsize=7.65, fontweight="bold", color=PAL["ink"], zorder=4)
        ax_r.text(x + w / 2.0, y + h * 0.28, sub, ha="center", va="center", fontsize=6.85, color=PAL["muted"], zorder=4)

    def _darr(x0, y0, x1, y1, col=PAL["ink"], ls="-"):
        ax_r.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.15, linestyle=ls, color=col, zorder=5))

    _dbox(0.05, 3.82, 3.24, 1.50, "Low-Corona Images (AIA 193 $\\mathrm{\\AA}$)", "Source Flare & Coronal Dimming\nSequence Features ($\\mathbf{z}_{\\mathrm{AIA}}$)", PAL["aia"], "#F0F9FF")
    _dbox(0.05, 1.02, 3.24, 1.50, "Outer-Corona Images (LASCO C2)", "Outer-Corona Evolution\nSequence Features ($\\mathbf{z}_{\\mathrm{C2}}$)", PAL["c2"], "#F8FAFC")
    _dbox(3.85, 3.65, 3.30, 1.75, "Earth-Arrival Prediction", "$\\mathrm{LN}(\\mathbf{z}_{\\mathrm{C2}} \\odot \\sigma(W_a \\mathbf{z}_{\\mathrm{AIA}} + \\mathbf{b}_a))$\nArrival Probability $\\hat{P}(\\mathrm{Hit})$", PAL["joint"], "#FFF7ED")
    _dbox(3.85, 0.95, 3.30, 1.75, "Transit-Time Estimation", "Dual-Source Features + 1D DBM\nLog-Time Ridge Regression $\\rightarrow \\hat{T}$", PAL["teal"], "#ECFDF5")
    _dbox(7.75, 3.70, 3.45, 1.65, "Sequential Forecast Output", "Alert if $\\hat{P}(\\mathrm{Hit}) \\geq \\theta^*_k$\nthen Estimate Transit Time $\\hat{T}$", PAL["joint_dark"], "#FFFBEB")
    _dbox(7.75, 1.00, 3.45, 1.65, "5-Fold Cross-Validation", "2,542 Wide-Angle CMEs (2010–2026)\nIsolated ($n=115$) & Primary ($n=151$)", PAL["ink"], "#F8FAFC")
    _darr(3.38, 4.55, 3.73, 4.55, PAL["aia"]); _darr(3.38, 2.05, 3.73, 4.05, PAL["c2"])
    _darr(3.38, 4.18, 3.73, 2.18, PAL["aia"], ls="--"); _darr(3.38, 1.75, 3.73, 1.75, PAL["c2"])
    _darr(7.28, 4.52, 7.63, 4.52, PAL["joint"]); _darr(7.28, 2.18, 7.63, 4.10, PAL["teal"]); _darr(7.28, 1.75, 7.63, 1.75, PAL["ink"], ls="--")
    ax_r.text(
        5.65, 0.22,
        "Interpretability: Ablation Experiments | Backside Halo Check | Post-Eruption Time Windows (0.5–4.0 h) | Physical Attribution (IG)",
        ha="center", va="center", fontsize=7.10, color=PAL["muted"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
    )
    save_apj_pair(fig1, "Fig1_workflow", out_dir)


def draw_fig2_to_fig4(cv_map: dict[str, pd.DataFrame], stats_cv5: dict, out_dir: Path) -> None:
    """绘制五折整体预报性能 (Fig 2)、四组消融对比 (Fig 3) 及形态/背面/速度分组图 (Fig 4)。"""
    apply_apj_rcparams()
    df_j = cv_map["Joint AIA+C2"]
    y_cv = df_j["is_hit_all_members"].astype(int).to_numpy()
    p_cv = df_j["cv_prob"].to_numpy(dtype=np.float64)
    thr_cv = df_j["val_threshold"].to_numpy(dtype=np.float64)
    base_cv = float(y_cv.mean())

    # ── Fig 2: Overall Performance ──
    fig2 = plt.figure(figsize=(11.6, 9.5))
    gs2 = fig2.add_gridspec(2, 2, hspace=0.28, wspace=0.23)
    ax_pr, ax_cal, ax_sc, ax_cdf = fig2.add_subplot(gs2[0, 0]), fig2.add_subplot(gs2[0, 1]), fig2.add_subplot(gs2[1, 0]), fig2.add_subplot(gs2[1, 1])

    style_apj_ax(ax_pr)
    for f1_v in (0.2, 0.3, 0.4, 0.5):
        rg = np.linspace(max(0.02, f1_v / (2.0 - f1_v) + 1e-3), 1.0, 220)
        pi = (f1_v * rg) / np.maximum(2.0 * rg - f1_v, 1e-4)
        mi = (pi > 0.0) & (pi <= 1.0)
        if np.any(mi):
            ax_pr.plot(rg[mi], pi[mi], color="#CBD5E1", lw=0.75, alpha=0.85, zorder=1)
            il = int(0.68 * len(rg[mi]))
            ax_pr.text(rg[mi][il], pi[mi][il] + 0.014, f"$F_1={f1_v:.1f}$", fontsize=6.6, color="#94A3B8", zorder=2)
    ax_pr.axhline(base_cv, color=PAL["clim"], ls=":", lw=1.0, label=f"Base Rate ({base_cv:.3f})")
    for nm, col_k, ls, lw, mk in [
        ("Joint AIA+C2", PAL["joint"], "-", 2.25, "o"),
        ("AIA-Only", PAL["aia"], "--", 1.75, "D"),
        ("Time-Averaged", PAL["abl"], ":", 1.75, "s"),
        ("C2-Only", PAL["c2"], "-.", 1.55, "^"),
    ]:
        dm = cv_map[nm]
        yy = dm["is_hit_all_members"].astype(int).to_numpy()
        pp = dm["cv_prob"].to_numpy(dtype=np.float64)
        tt_thr = dm["val_threshold"].to_numpy(dtype=np.float64)
        prec, rec, _ = precision_recall_curve(yy, pp)
        ap_v = float(average_precision_score(yy, pp))
        ax_pr.plot(rec, prec, color=col_k, ls=ls, lw=lw, label=f"{nm} (PR-AUC={ap_v:.3f})")
        mop = evaluate_comprehensive_forecast(dm, pp, tt_thr)
        ax_pr.scatter([mop["recall"]], [mop["precision"]], s=62 if nm == "Joint AIA+C2" else 46, marker=mk,
                      color=col_k if nm == "Joint AIA+C2" else "white",
                      edgecolors=PAL["ink"] if nm == "Joint AIA+C2" else col_k, lw=1.3, zorder=8)

    m_j_op = evaluate_comprehensive_forecast(df_j, p_cv, thr_cv)
    ax_pr.annotate(
        f"Joint $\\theta^*_k$ ($\\bullet$): $F_1={m_j_op['f1']:.3f}$\nRecall {100*m_j_op['recall']:.1f}%, Prec {100*m_j_op['precision']:.1f}%",
        xy=(m_j_op["recall"], m_j_op["precision"]),
        xytext=(0.30, 0.50),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 0.9, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=7.1, color=PAL["joint_dark"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.95}, zorder=10,
    )
    ax_pr.set_xlim(0.0, 1.0); ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision ($1 - \\mathrm{FAR}$)")
    panel_title(ax_pr, "(a)", "Precision–Recall Curves")
    ax_pr.legend(loc="upper right", fontsize=7.25)

    # Fig 2b
    style_apj_ax(ax_cal)
    lim_cal = 0.72
    ax_cal.plot([0, lim_cal], [0, lim_cal], color=PAL["ink"], ls="--", lw=1.0, label="Ideal 1:1 Calibration")
    ax_cal.fill_between([0, lim_cal], [-0.04, lim_cal - 0.04], [0.04, lim_cal + 0.04], color="#E2E8F0", alpha=0.45)

    def _rel_pts(pa_v, ya_v, edges, min_n=8):
        px, py, pse = [], [], []
        for bi in range(len(edges) - 1):
            mb = (pa_v > edges[bi]) & (pa_v <= edges[bi + 1])
            if mb.sum() >= min_n:
                pm, ym = float(pa_v[mb].mean()), float(ya_v[mb].mean())
                px.append(pm); py.append(ym)
                pse.append(float(np.sqrt(max(ym * (1.0 - ym), 1e-4) / mb.sum())))
        return px, py, pse

    px_c, py_c, se_c = _rel_pts(p_cv, y_cv, np.array([-1e-6, 0.04, 0.10, 0.20, 0.35, 1.01]))
    ax_cal.errorbar(px_c, py_c, yerr=se_c, fmt="o-", markersize=5.6, color=PAL["joint"], lw=2.1, capsize=2.6,
                    label=f"Joint Calibrated (BS={m_j_op['brier']:.4f}, BSS={m_j_op['bss']:+.3f})")
    p_aia_cv = cv_map["AIA-Only"]["cv_prob"].to_numpy(dtype=np.float64)
    m_aia_op = evaluate_comprehensive_forecast(cv_map["AIA-Only"], p_aia_cv, cv_map["AIA-Only"]["val_threshold"].to_numpy())
    px_a, py_a, se_a = _rel_pts(p_aia_cv, y_cv, np.array([-1e-6, 0.04, 0.10, 0.20, 0.35, 1.01]))
    ax_cal.errorbar(px_a, py_a, yerr=se_a, fmt="D--", markersize=4.8, color=PAL["aia"], lw=1.65, capsize=2.3,
                    label=f"AIA-Only Calibrated (BS={m_aia_op['brier']:.4f}, BSS={m_aia_op['bss']:+.3f})")
    if "cv_logit" in df_j.columns:
        p_raw_cv = 1.0 / (1.0 + np.exp(-np.clip(df_j["cv_logit"].to_numpy(dtype=np.float64), -30, 30)))
        bs_raw_cv = float(np.mean((p_raw_cv - y_cv) ** 2))
        px_r, py_r, _ = _rel_pts(p_raw_cv, y_cv, np.array([-1e-6, 0.12, 0.28, 0.48, 0.68, 1.01]))
        if px_r:
            ax_cal.plot(px_r, py_r, "s:", color=PAL["clim"], markersize=4.5, lw=1.4, label=f"Uncalibrated Sigmoid (BS={bs_raw_cv:.4f})")

    ax_kde = ax_cal.inset_axes([0.08, 0.55, 0.44, 0.24])
    style_apj_ax(ax_kde, grid_axis="none", minor_x=False, minor_y=False)
    xk = np.linspace(0.0, 0.56, 180)
    yn = gaussian_kde(p_cv[y_cv == 0], bw_method=0.28)(xk); yn /= max(float(yn.max()), 1e-6)
    yp = gaussian_kde(p_cv[y_cv == 1], bw_method=0.32)(xk); yp /= max(float(yp.max()), 1e-6)
    ax_kde.plot(xk, yn, color=PAL["abl"], lw=1.2, label="Non-Hit"); ax_kde.fill_between(xk, 0, yn, color=PAL["abl"], alpha=0.24)
    ax_kde.plot(xk, yp, color=PAL["joint"], lw=1.35, label="Hit"); ax_kde.fill_between(xk, 0, yp, color=PAL["joint"], alpha=0.26)
    ax_kde.axvline(float(np.median(thr_cv)), color=PAL["joint_dark"], ls="--", lw=0.95)
    ax_kde.text(float(np.median(thr_cv)) + 0.015, 0.84, "$\\tilde{\\theta}^*$", fontsize=6.8, color=PAL["joint_dark"], fontweight="bold")
    ax_kde.set_xlim(0.0, 0.55); ax_kde.set_ylim(0.0, 1.08)
    ax_kde.set_xlabel("Calibrated $\\hat{P}(\\mathrm{Hit})$", fontsize=6.5, labelpad=1.2)
    ax_kde.set_ylabel("Norm. KDE", fontsize=6.4, labelpad=1.2)
    ax_kde.tick_params(labelsize=6.1); ax_kde.legend(loc="upper right", fontsize=5.9, frameon=False)
    ax_cal.set_xlim(0.0, lim_cal); ax_cal.set_ylim(0.0, lim_cal)
    ax_cal.set_xlabel("Predicted Arrival Probability $\\hat{P}(\\mathrm{Hit})$")
    ax_cal.set_ylabel("Actual Arrival Frequency")
    panel_title(ax_cal, "(b)", "Probability Calibration")
    ax_cal.legend(loc="upper left", fontsize=7.05)

    # Fig 2c
    style_apj_ax(ax_sc)
    prim_cv = df_j[(df_j["is_hit_primary_any"] == 1) & df_j["transit_hours_arrival"].notna()].copy()
    iso_m = prim_cv["is_hit_strict_single"].fillna(0).astype(int) == 1
    mul_m = ~iso_m
    ax_sc.plot([15, 125], [15, 125], color=PAL["ink"], ls="--", lw=1.05, zorder=2)
    ax_sc.fill_between([15, 125], [3, 113], [27, 137], color="#FED7AA", alpha=0.28, label="$\\pm 12\\,\\mathrm{h}$ Error Band", zorder=1)
    t_obs_i = prim_cv.loc[iso_m, "transit_hours_arrival"].to_numpy(dtype=np.float64)
    t_prd_i = prim_cv.loc[iso_m, "cv_transit_hours"].to_numpy(dtype=np.float64)
    mae_i = float(np.mean(np.abs(t_prd_i - t_obs_i)))
    r_i = float(np.corrcoef(t_prd_i, t_obs_i)[0, 1])
    ax_sc.scatter(t_obs_i, t_prd_i, s=36, color=PAL["joint"], edgecolors=PAL["ink"], lw=0.55, alpha=0.88, zorder=5,
                  label=f"Isolated Events ($n={len(t_obs_i)}$, MAE={mae_i:.2f} h, $r={r_i:.3f}$)")
    t_obs_m = prim_cv.loc[mul_m, "transit_hours_arrival"].to_numpy(dtype=np.float64)
    t_prd_m = prim_cv.loc[mul_m, "cv_transit_hours"].to_numpy(dtype=np.float64)
    mae_all = float(np.mean(np.abs(prim_cv["cv_transit_hours"] - prim_cv["transit_hours_arrival"])))
    ax_sc.scatter(t_obs_m, t_prd_m, s=34, marker="^", color="white", edgecolors=PAL["aia"], lw=1.15, alpha=0.9, zorder=4,
                  label=f"Multi-Candidate ($n={len(t_obs_m)}$; Rep. $n={len(prim_cv)}$ MAE={mae_all:.2f} h)")
    res_cv_i = t_prd_i - t_obs_i
    ax_in = ax_sc.inset_axes([0.55, 0.09, 0.41, 0.30])
    style_apj_ax(ax_in, grid_axis="none", minor_x=False, minor_y=False)
    xs = np.linspace(-40, 40, 160)
    ys = gaussian_kde(res_cv_i)(xs)
    ax_in.plot(xs, ys, color=PAL["joint"], lw=1.4); ax_in.fill_between(xs, 0, ys, color=PAL["joint"], alpha=0.22)
    ax_in.axvline(0.0, color=PAL["ink"], ls=":", lw=0.85)
    ax_in.axvline(float(np.mean(res_cv_i)), color=PAL["joint_dark"], ls="--", lw=1.0)
    ax_in.text(0.50, 1.08, f"Mean Bias: {np.mean(res_cv_i):+.2f} h ($n={len(res_cv_i)}$)",
               transform=ax_in.transAxes, ha="center", va="bottom", fontsize=6.75, color=PAL["ink"],
               bbox={"facecolor": "white", "alpha": 0.98, "edgecolor": "none", "pad": 1.6}, zorder=10)
    ax_in.set_xlabel("$\\hat{T}-T$ (h)", fontsize=6.7, labelpad=1.5); ax_in.set_yticks([]); ax_in.tick_params(labelsize=6.5)
    ax_sc.set_xlim(15, 125); ax_sc.set_ylim(15, 125)
    ax_sc.set_xlabel("Actual 1 AU Transit Time $T$ (h)")
    ax_sc.set_ylabel("Predicted Transit Time $\\hat{T}$ (h)")
    panel_title(ax_sc, "(c)", "Transit-Time Predictions")
    ax_sc.legend(loc="upper left", fontsize=7.1)

    # Fig 2d
    style_apj_ax(ax_cdf)
    dbm_cv = fit_1d_catalog_dbm_cv_predictions(df_j)
    prim_m_all = (df_j["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & df_j["transit_hours_arrival"].notna().to_numpy()
    iso_m_all = (df_j["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & df_j["transit_hours_arrival"].notna().to_numpy()
    trig_iso_m = iso_m_all & (p_cv >= thr_cv)
    t_all_true = pd.to_numeric(df_j["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    t_all_pred = df_j["cv_transit_hours"].to_numpy(dtype=np.float64)
    for c_lbl, err_arr, col, ls, lw in [
        ("Detected Isolated Hits", np.abs(t_all_pred[trig_iso_m] - t_all_true[trig_iso_m]), PAL["teal"], "-", 2.1),
        ("Isolated Events", np.abs(t_all_pred[iso_m_all] - t_all_true[iso_m_all]), PAL["joint"], "--", 2.0),
        ("Representative Events", np.abs(t_all_pred[prim_m_all] - t_all_true[prim_m_all]), PAL["aia"], "-.", 1.7),
        ("1D DBM (Isolated)", np.abs(dbm_cv[iso_m_all] - t_all_true[iso_m_all]), PAL["clim"], ":", 1.65),
    ]:
        ev = np.sort(err_arr[np.isfinite(err_arr)])
        yc = np.arange(1, len(ev) + 1) / float(len(ev)) * 100.0
        w12 = float(np.mean(ev <= 12.0) * 100.0)
        ax_cdf.step(np.concatenate([[0.0], ev]), np.concatenate([[0.0], yc]), where="post", color=col, ls=ls, lw=lw,
                    label=f"{c_lbl} ($n={len(ev)}$, $\\leq 12$h: {w12:.1f}%)")
    for hx in (6.0, 12.0, 24.0):
        ax_cdf.axvline(hx, color="#CBD5E1", ls="--", lw=0.85, zorder=1)
    ax_cdf.set_xlim(0.0, 42.0); ax_cdf.set_ylim(0.0, 102.0)
    ax_cdf.set_xlabel("Absolute Transit-Time Error $|\\hat{T} - T|$ (h)")
    ax_cdf.set_ylabel("Cumulative Percentage of Events (%)")
    panel_title(ax_cdf, "(d)", "Cumulative Error Distribution")
    ax_cdf.legend(loc="lower right", fontsize=7.05)
    save_apj_pair(fig2, "Fig2_main_performance", out_dir)

    # ── Fig 3: Ablation Comparison (1×3) ──
    fig3, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.45))
    fig3.subplots_adjust(wspace=0.33)
    order_plot = [("C2-Only", PAL["c2"]), ("Time-Averaged", PAL["abl"]), ("AIA-Only", PAL["aia"]), ("Joint AIA+C2", PAL["joint"])]

    style_apj_ax(ax1, grid_axis="x", minor_y=False)
    rng = np.random.default_rng(42)
    max_x1 = 0.58
    for yi, (lbl, col) in enumerate(order_plot):
        dc = cv_map[lbl]
        yc = dc["is_hit_all_members"].astype(int).to_numpy()
        pc = dc["cv_prob"].to_numpy(dtype=np.float64)
        ap_c = float(average_precision_score(yc, pc))
        grps = dc["burst_group_id"].to_numpy()
        ug = np.unique(grps)
        g_idx = [np.where(grps == g)[0] for g in ug]
        aps_b = []
        for _ in range(2000):
            pk = rng.integers(0, len(ug), size=len(ug))
            ii = np.concatenate([g_idx[q] for q in pk])
            if 0 < yc[ii].sum() < len(ii):
                aps_b.append(float(average_precision_score(yc[ii], pc[ii])))
        lo_b, hi_b = np.percentile(aps_b, [2.5, 97.5])
        max_x1 = max(max_x1, float(hi_b) + 0.13)
        is_j = lbl == "Joint AIA+C2"
        ax1.errorbar([ap_c], [yi], xerr=[[max(0.0, ap_c - lo_b)], [max(0.0, hi_b - ap_c)]],
                     fmt="o", color=col, markersize=7.4 if is_j else 6.4, markeredgecolor=PAL["ink"], lw=1.7, capsize=3.2, zorder=5)
        p_note = ""
        if not is_j:
            pv = stats_cv5[f"Joint_vs_{lbl}"]["p_twosided_cluster_pr_auc"]
            p_note = " ($p<0.001$)" if pv < 0.001 else f" ($p={pv:.3f}$)"
        ax1.text(hi_b + 0.012, yi, f"{ap_c:.3f}{p_note}", va="center", ha="left", fontsize=7.5,
                 fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])
    ax1.axvline(base_cv, color=PAL["clim"], ls=":", lw=1.0, label=f"Base Rate ({base_cv:.3f})")
    ax1.set_yticks(range(len(order_plot))); ax1.set_yticklabels([x[0] for x in order_plot], fontsize=8.6)
    ax1.set_xlim(0.04, max_x1); ax1.set_ylim(-0.55, 3.55)
    ax1.set_xlabel("Arrival PR-AUC")
    panel_title(ax1, "(a)", "Arrival PR-AUC (95% CI)")
    ax1.legend(loc="lower right", fontsize=7.2)

    style_apj_ax(ax2, grid_axis="x", minor_y=False)
    max_x_err = 45.0
    xg_err = np.linspace(0.0, max_x_err, 220)
    for yi, (lbl, col) in enumerate(order_plot):
        dc = cv_map[lbl]
        iso_s = dc[(dc["is_hit_strict_single"] == 1) & dc["transit_hours_arrival"].notna()]
        prim_s = dc[(dc["is_hit_primary_any"] == 1) & dc["transit_hours_arrival"].notna()]
        e_iso = np.abs(iso_s["cv_transit_hours"] - iso_s["transit_hours_arrival"]).to_numpy(dtype=np.float64)
        e_prim = np.abs(prim_s["cv_transit_hours"] - prim_s["transit_hours_arrival"]).to_numpy(dtype=np.float64)
        is_j = lbl == "Joint AIA+C2"
        kd = gaussian_kde(e_iso, bw_method=0.32)(xg_err); kd = kd / max(float(kd.max()), 1e-6) * 0.34
        ax2.fill_between(xg_err, yi + 0.08, yi + 0.08 + kd, color=col, alpha=0.28 if is_j else 0.20, zorder=3)
        ax2.plot(xg_err, yi + 0.08 + kd, color=col, lw=1.35 if is_j else 1.1, zorder=4)
        bp = ax2.boxplot([e_iso], positions=[yi - 0.05], vert=False, widths=0.17, patch_artist=True, showfliers=False, zorder=5)
        for patch in bp["boxes"]:
            patch.set_facecolor("white"); patch.set_edgecolor(col); patch.set_linewidth(1.3)
        for med in bp["medians"]:
            med.set_color(PAL["ink"]); med.set_linewidth(1.5)
        for wh in bp["whiskers"] + bp["caps"]:
            wh.set_color(col); wh.set_linewidth(1.0)
        jit = rng.uniform(-0.26, -0.16, size=len(e_iso))
        ax2.scatter(np.minimum(e_iso, max_x_err - 0.4), yi + jit, s=12, color=col, alpha=0.52, edgecolors="none", zorder=3)
        mi_v, mp_v = float(np.mean(e_iso)), float(np.mean(e_prim))
        ax2.scatter([mi_v], [yi - 0.05], marker="D", s=40, color=col, edgecolors=PAL["ink"], lw=0.95, zorder=7)
        ax2.scatter([mp_v], [yi - 0.05], marker="s", s=34, color="white", edgecolors=col, lw=1.3, zorder=6)
        ax2.text(max_x_err - 0.8, yi + 0.15, f"Iso: {mi_v:.2f} h (Rep: {mp_v:.2f} h)", ha="right", va="bottom",
                 fontsize=7.3, fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])
    ax2.set_yticks(range(len(order_plot))); ax2.set_yticklabels([x[0] for x in order_plot], fontsize=8.4)
    ax2.set_xlim(0.0, max_x_err); ax2.set_ylim(-0.48, 3.68)
    ax2.set_xlabel("Absolute Transit-Time Error $|\\hat{T} - T|$ (h)")
    panel_title(ax2, "(b)", "Transit-Time Error Distributions")
    ax2.legend(handles=[
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PAL["joint"], markeredgecolor=PAL["ink"], markersize=5.5, label="Isolated ($n=115$)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["joint"], markeredgewidth=1.3, markersize=5.2, label="Representative ($n=151$)"),
    ], loc="upper left", fontsize=6.8, ncol=2)

    style_apj_ax(ax3, grid_axis="x", minor_y=False)
    ax3.axvline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    comps = [("C2-Only", PAL["c2"]), ("Time-Averaged", PAL["abl"]), ("AIA-Only", PAL["aia"])]
    x_lo, x_hi = -0.85, 2.8
    crecs = []
    for yi, (cl, col) in enumerate(comps):
        bt = stats_cv5[f"Joint_vs_{cl}"]
        dmi, loi, hii, pi2 = float(bt["iso_mae_reduction_mean"]), float(bt["iso_mae_reduction_ci_low"]), float(bt["iso_mae_reduction_ci_high"]), float(bt["p_twosided_cluster_iso_mae"])
        dmp, lop, hip, pp2 = float(bt["prim_mae_reduction_mean"]), float(bt["prim_mae_reduction_ci_low"]), float(bt["prim_mae_reduction_ci_high"]), float(bt["p_twosided_cluster_prim_mae"])
        x_lo = min(x_lo, loi - 0.35, lop - 0.35); x_hi = max(x_hi, hii, hip)
        crecs.append((yi, col, dmi, loi, hii, pi2, dmp, lop, hip, pp2))
    span_r = max(x_hi - x_lo, 2.5)
    for yi, col, dmi, loi, hii, pi2, dmp, lop, hip, pp2 in crecs:
        ax3.errorbar([dmi], [yi + 0.14], xerr=[[max(0.0, dmi - loi)], [max(0.0, hii - dmi)]],
                     fmt="o", color=PAL["joint"], markersize=6.6, markeredgecolor=PAL["ink"], lw=1.8, capsize=3.2, zorder=6)
        ax3.text(hii + 0.022 * span_r, yi + 0.14, f"{dmi:+.2f} h ($p={pi2:.3f}$)", va="center", ha="left", fontsize=6.9, fontweight="bold", color=PAL["joint_dark"])
        ax3.errorbar([dmp], [yi - 0.15], xerr=[[max(0.0, dmp - lop)], [max(0.0, hip - dmp)]],
                     fmt="s", color=col, markerfacecolor="white", markeredgewidth=1.4, markersize=5.8, lw=1.45, ls="--", capsize=2.8, zorder=5)
        ax3.text(hip + 0.022 * span_r, yi - 0.15, f"{dmp:+.2f} h ($p={pp2:.3f}$)", va="center", ha="left", fontsize=6.75, color=PAL["muted"])
    ax3.set_yticks(range(len(comps))); ax3.set_yticklabels([f"vs. {c[0]}" for c in comps], fontsize=8.4)
    ax3.set_xlim(x_lo, x_hi + 0.56 * span_r); ax3.set_ylim(-0.55, len(comps) - 0.30)
    ax3.set_xlabel("MAE Reduction $|e_{\\mathrm{ctrl}}| - |e_{\\mathrm{Joint}}|$ (h)")
    panel_title(ax3, "(c)", "Transit-Time MAE Reduction (95% CI)")
    ax3.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["joint"], markeredgecolor=PAL["ink"], lw=1.7, markersize=5.6, label="Isolated ($n=115$, 95% CI)"),
        Line2D([0], [0], marker="s", color=PAL["aia"], ls="--", lw=1.4, markerfacecolor="white", markersize=5.2, label="Representative ($n=151$, 95% CI)"),
    ], loc="lower right", fontsize=6.85)
    save_apj_pair(fig3, "Fig3_ablations", out_dir)

    # ── Fig 4: Morphology, Backside, and Speed Regimes (2×2) ──
    fig4 = plt.figure(figsize=(11.8, 9.4))
    gs4 = fig4.add_gridspec(2, 2, hspace=0.30, wspace=0.25)
    ax4a, ax4b, ax4c, ax4d = fig4.add_subplot(gs4[0, 0]), fig4.add_subplot(gs4[0, 1]), fig4.add_subplot(gs4[1, 0]), fig4.add_subplot(gs4[1, 1])

    style_apj_ax(ax4a, grid_axis="x", minor_y=False)
    fh_aps, aia_fh_ap = {}, None
    for lbl, _ in order_plot:
        db = cv_map[lbl]
        fhm = db["is_full_halo"].fillna(0).astype(int) == 1
        ap_fh = float(average_precision_score(db.loc[fhm, "is_hit_all_members"].astype(int), db.loc[fhm, "cv_prob"]))
        ap_ph = float(average_precision_score(db.loc[~fhm, "is_hit_all_members"].astype(int), db.loc[~fhm, "cv_prob"]))
        fh_aps[lbl] = (ap_fh, ap_ph, int(fhm.sum()), int((~fhm).sum()))
        if lbl == "AIA-Only":
            aia_fh_ap = ap_fh
    n_fh_t, n_ph_t = fh_aps["Joint AIA+C2"][2], fh_aps["Joint AIA+C2"][3]
    fhm0 = df_j["is_full_halo"].fillna(0).astype(int) == 1
    fh_base = float(df_j.loc[fhm0, "is_hit_all_members"].mean())
    ph_base = float(df_j.loc[~fhm0, "is_hit_all_members"].mean())
    ax4a.axvline(ph_base, color=PAL["teal"], ls=":", lw=1.0, zorder=1)
    ax4a.axvline(fh_base, color=PAL["aia"], ls="--", lw=1.0, zorder=1)
    ax4a.text(ph_base + 0.008, -0.47, f"Partial\nBase ({ph_base:.3f})", fontsize=6.3, color=PAL["teal"], va="bottom", ha="left", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    ax4a.text(fh_base + 0.008, -0.47, f"Full-Halo\nBase ({fh_base:.3f})", fontsize=6.3, color=PAL["aia"], va="bottom", ha="left", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    for idx, (lbl, col) in enumerate(order_plot):
        ap_fh, ap_ph, _, _ = fh_aps[lbl]
        is_j = lbl == "Joint AIA+C2"
        ax4a.plot([ap_ph, ap_fh], [idx, idx], color=col, lw=2.0, alpha=0.78, zorder=3)
        ax4a.scatter([ap_ph], [idx], marker="s", s=54 if not is_j else 64, color="white", edgecolors=col, lw=1.6, zorder=5)
        ax4a.scatter([ap_fh], [idx], marker="o", s=64 if not is_j else 80, color=col, edgecolors=PAL["ink"], lw=0.85, zorder=6)
        ax4a.text(ap_ph - 0.015, idx + 0.16, f"{ap_ph:.3f}", ha="right", va="bottom", fontsize=7.4, color=PAL["muted"], bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": "none", "pad": 0.4})
        dtxt = f" ({ap_fh - aia_fh_ap:+.3f} vs. AIA)" if is_j else ""
        ax4a.text(ap_fh + 0.012, idx, f"{ap_fh:.3f}{dtxt}", va="center", ha="left", fontsize=7.8, fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])
    ax4a.set_yticks(range(len(order_plot))); ax4a.set_yticklabels([x[0] for x in order_plot], fontsize=8.8)
    ax4a.set_xlim(-0.02, 0.92); ax4a.set_ylim(-0.55, 3.6)
    ax4a.set_xlabel("Arrival PR-AUC")
    panel_title(ax4a, "(a)", "Full-Halo vs. Partial-Halo PR-AUC")
    ax4a.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["ink"], markeredgecolor=PAL["ink"], markersize=5.8, label=f"Full-Halo ($360^\\circ$, $n={n_fh_t:,}$)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markeredgewidth=1.4, markersize=5.3, label=f"Partial-Halo ($120^\\circ$–$359^\\circ$, $n={n_ph_t:,}$)"),
    ], loc="lower right", fontsize=7.3)

    style_apj_ax(ax4b, grid_axis="x", minor_y=False)
    max_pofd = 12.0
    for yi, (lbl, col) in enumerate(order_plot):
        dc = cv_map[lbl]
        mc = evaluate_comprehensive_forecast(dc, dc["cv_prob"].to_numpy(), dc["val_threshold"].to_numpy())
        p_st = 100.0 * float(mc.get("ext_nasa_backside_halo_pofd", 0.0))
        fp_st = int(round(mc.get("ext_nasa_backside_halo_fp", 0.0)))
        n_st = int(round(mc.get("ext_nasa_backside_halo_n", 222)))

        m90 = (dc["is_hit_all_members"].astype(int) == 0) & (dc["is_backside_or_90b_ext"].fillna(0).astype(int) == 1)
        preds_b = dc["cv_prob"].to_numpy() >= dc["val_threshold"].to_numpy()
        n_90 = int(m90.sum())
        fp_90 = int(preds_b[m90.to_numpy()].sum())
        p_90 = 100.0 * fp_90 / max(n_90, 1)
        max_pofd = max(max_pofd, p_st, p_90)
        is_j = lbl == "Joint AIA+C2"

        ax4b.plot([0, p_st], [yi + 0.14, yi + 0.14], color=col, lw=2.2, zorder=3)
        ax4b.scatter([p_st], [yi + 0.14], color=col, edgecolors=PAL["ink"], s=68 if not is_j else 82, lw=0.85, zorder=5)
        ax4b.text(p_st + 0.8, yi + 0.14, f"{p_st:.1f}% ({fp_st}/{n_st})", va="center", ha="left", fontsize=7.6,
                  fontweight="bold" if (is_j or lbl == "C2-Only") else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])
        ax4b.plot([0, p_90], [yi - 0.15, yi - 0.15], color=col, lw=1.55, ls="--", zorder=3)
        ax4b.scatter([p_90], [yi - 0.15], color="white", edgecolors=col, marker="D", s=48, lw=1.5, zorder=5)
        ax4b.text(p_90 + 0.8, yi - 0.15, f"{p_90:.1f}% ({fp_90}/{n_90})", va="center", ha="left", fontsize=7.3, color=PAL["muted"])

    ax4b.set_yticks(range(len(order_plot))); ax4b.set_yticklabels([x[0] for x in order_plot], fontsize=8.8)
    ax4b.set_xlim(0.0, max_pofd * 1.38 + 4.0); ax4b.set_ylim(-0.55, 3.6)
    ax4b.set_xlabel("NASA CDAW Backside False-Alarm Rate (%)")
    panel_title(ax4b, "(b)", "Backside Full-Halo False Alarms")
    ax4b.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["ink"], lw=2.0, markersize=5.8, label="Strict Backside ($|\\lambda|>90^\\circ$, $n=222$)"),
        Line2D([0], [0], marker="D", color=PAL["ink"], ls="--", lw=1.5, markerfacecolor="white", markersize=5.0, label="Incl. Limb-Backside 90b ($n=314$)"),
    ], loc="upper right", fontsize=7.1)

    style_apj_ax(ax4c)
    ax4c.axvspan(0.68, 1.32, color="#F1F5F9", alpha=0.70, zorder=0)
    reg_defs = [("Fast\n($<50\\,\\mathrm{h}$)", lambda t: t < 50.0), ("Intermediate\n($50$–$80\\,\\mathrm{h}$)", lambda t: (t >= 50.0) & (t <= 80.0)), ("Slow\n($>80\\,\\mathrm{h}$)", lambda t: t > 80.0)]
    prim_ref = df_j[(df_j["is_hit_primary_any"] == 1) & df_j["transit_hours_arrival"].notna()]
    iso_ref = df_j[(df_j["is_hit_strict_single"] == 1) & df_j["transit_hours_arrival"].notna()]
    t_prim_r = prim_ref["transit_hours_arrival"].to_numpy(dtype=np.float64)
    t_iso_r = iso_ref["transit_hours_arrival"].to_numpy(dtype=np.float64)
    reg_labels = [f"{nm}\n($n={int(fn(t_prim_r).sum())}$ / ${int(fn(t_iso_r).sum())}$)" for nm, fn in reg_defs]
    x_reg = np.arange(3, dtype=np.float64)
    all_c_v = []
    for ml, col, mk, ls, dx, lw in [
        ("Joint AIA+C2", PAL["joint"], "o", "-", -0.09, 2.2),
        ("AIA-Only", PAL["aia"], "s", "--", -0.03, 1.7),
        ("C2-Only", PAL["c2"], "^", "-.", 0.03, 1.65),
        ("Time-Averaged", PAL["abl"], "D", ":", 0.09, 1.65),
    ]:
        pm = cv_map[ml][(cv_map[ml]["is_hit_primary_any"] == 1) & cv_map[ml]["transit_hours_arrival"].notna()]
        ttt, ttp = pm["transit_hours_arrival"].to_numpy(dtype=np.float64), pm["cv_transit_hours"].to_numpy(dtype=np.float64)
        vals = [float(np.mean(np.abs(ttp[fn(ttt)] - ttt[fn(ttt)]))) for _, fn in reg_defs]
        all_c_v.extend(vals)
        ax4c.plot(x_reg + dx, vals, marker=mk, ls=ls, color=col, lw=lw, markersize=6.2 if ml == "Joint AIA+C2" else 5.3,
                  markeredgecolor=PAL["ink"] if ml == "Joint AIA+C2" else col, label=f"{ml} (Rep.)", zorder=6 if ml == "Joint AIA+C2" else 4)
    tt_jip = iso_ref["cv_transit_hours"].to_numpy(dtype=np.float64)
    vals_ji = [float(np.mean(np.abs(tt_jip[fn(t_iso_r)] - t_iso_r[fn(t_iso_r)]))) for _, fn in reg_defs]
    all_c_v.extend(vals_ji)
    ax4c.plot(x_reg - 0.09, vals_ji, marker="o", ls="--", color=PAL["teal"], markerfacecolor="white", markeredgewidth=1.5, markersize=5.4, lw=1.75, label="Joint (Isolated)", zorder=7)
    ax4c.set_xticks(x_reg); ax4c.set_xticklabels(reg_labels, fontsize=8.0); ax4c.set_xlim(-0.38, 2.38)
    ax4c.set_ylim(max(0.0, min(all_c_v) - 2.2), max(all_c_v) + 4.5); ax4c.set_ylabel("Transit-Time MAE (h)")
    panel_title(ax4c, "(c)", "MAE by Actual Transit-Time Regime")
    ax4c.legend(loc="upper left", fontsize=6.95, ncol=2)

    style_apj_ax(ax4d)
    ax4d.axvspan(2.5, 3.5, color="#F1F5F9", alpha=0.72, zorder=0)
    ax4d.axhline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    seg_edges = [(15, 40, "<40"), (40, 50, "40–50"), (50, 60, "50–60"), (60, 70, "60–70"), (70, 80, "70–80"), (80, 90, "80–90"), (90, 140, ">90")]
    xb = np.arange(len(seg_edges))
    ax4d_r = ax4d.twinx()
    b_cnts = [int(((t_iso_r >= lo) & (t_iso_r < hi)).sum()) for lo, hi, _ in seg_edges]
    ax4d_r.bar(xb, b_cnts, width=0.72, color="#E2E8F0", edgecolor="#CBD5E1", lw=0.7, alpha=0.45, zorder=0)
    ax4d_r.set_ylim(0, max(45, max(b_cnts) * 1.65)); ax4d_r.set_ylabel("Isolated Events per 10-h Bin", fontsize=8.4, color=PAL["muted"])
    ax4d_r.tick_params(labelsize=7.8, colors=PAL["muted"], direction="in")
    for sp_s in ("top", "right", "bottom", "left"):
        ax4d_r.spines[sp_s].set_visible(False)
    ax4d.set_zorder(ax4d_r.get_zorder() + 1); ax4d.patch.set_visible(False)
    clim_i = float(np.mean(t_iso_r))
    ax4d.plot(xb, [float(np.mean(clim_i - t_iso_r[(t_iso_r >= lo) & (t_iso_r < hi)])) for lo, hi, _ in seg_edges],
              marker="v", ls=":", color=PAL["clim"], lw=1.35, markersize=4.6, label=f"Mean Transit ({clim_i:.1f} h)")
    for ml, col, mk, ls in [("Joint AIA+C2", PAL["joint"], "o", "-"), ("AIA-Only", PAL["aia"], "D", "--"), ("C2-Only", PAL["c2"], "^", "-."), ("Time-Averaged", PAL["abl"], "s", ":")]:
        im = cv_map[ml][(cv_map[ml]["is_hit_strict_single"] == 1) & cv_map[ml]["transit_hours_arrival"].notna()]
        ttt, ttp = im["transit_hours_arrival"].to_numpy(dtype=np.float64), im["cv_transit_hours"].to_numpy(dtype=np.float64)
        ax4d.plot(xb, [float(np.mean(ttp[(ttt >= lo) & (ttt < hi)] - ttt[(ttt >= lo) & (ttt < hi)])) for lo, hi, _ in seg_edges],
                  marker=mk, ls=ls, color=col, lw=2.05 if ml == "Joint AIA+C2" else 1.5, markersize=5.6 if ml == "Joint AIA+C2" else 4.8,
                  markeredgecolor=PAL["ink"] if ml == "Joint AIA+C2" else col, label=ml, zorder=6 if ml == "Joint AIA+C2" else 4)
    ax4d.set_xticks(xb); ax4d.set_xticklabels([f"{tg}\n($n={c}$)" for (_, _, tg), c in zip(seg_edges, b_cnts)], fontsize=7.6)
    ax4d.set_xlabel("Actual Transit Time $T$ (h)"); ax4d.set_ylabel("Mean Bias $\\hat{T} - T$ (h)")
    panel_title(ax4d, "(d)", "Mean Bias Across Transit-Time Bins")
    ax4d.legend(loc="upper right", fontsize=6.9, ncol=2)
    save_apj_pair(fig4, "Fig4_physical_complementarity", out_dir)


def draw_fig5(
    df_ig: pd.DataFrame,
    df_win: pd.DataFrame,
    base_rate: float,
    out_dir: Path,
    ig_npz_path: Path | None = None,
    full_cat: pd.DataFrame | None = None,
) -> None:
    """绘制两项任务 23 步时间归因曲线（含 186 例折外归因时间重心 vs V0 散点内嵌图）及 0.5-4.0 h 截止窗口对比图 (Fig 5)。"""
    from scipy.stats import spearmanr

    apply_apj_rcparams()
    fig = plt.figure(figsize=(12.2, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.31, wspace=0.25)
    ax_s1, ax_s2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_w1, ax_w2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    t_min = df_ig["minutes_from_t0"].to_numpy()
    s1_a = df_ig["Step1_Global_AIA_Pct"].to_numpy(); s1_a_se = df_ig["Step1_Global_AIA_Std"].to_numpy() / np.sqrt(5.0)
    s1_c = df_ig["Step1_Global_C2_Pct"].to_numpy(); s1_c_se = df_ig["Step1_Global_C2_Std"].to_numpy() / np.sqrt(5.0)
    s2_c = df_ig["Step2_Dual_C2_Pct"].to_numpy(); s2_c_se = df_ig["Step2_Dual_C2_Std"].to_numpy() / np.sqrt(5.0)
    s2_a = df_ig["Step2_Dual_AIA_Pct"].to_numpy(); s2_a_se = df_ig["Step2_Dual_AIA_Std"].to_numpy() / np.sqrt(5.0)

    s1_a_tot, s1_c_tot = float(s1_a.sum()), float(s1_c.sum())
    s2_c_tot, s2_a_tot = float(s2_c.sum()), float(s2_a.sum())
    y_max_ig = max(float(np.max(s1_a + s1_a_se)), float(np.max(s2_c + s2_c_se)), float(np.max(s2_a + s2_a_se))) * 1.24

    style_apj_ax(ax_s1)
    ax_s1.axvspan(-24, 0, color="#F1F5F9", alpha=0.80, zorder=0)
    ax_s1.axvline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    ax_s1.plot(t_min, s1_a, color=PAL["aia"], marker="o", markersize=4.1, lw=2.15, zorder=5,
               label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s1_a_tot:.1f}%)")
    ax_s1.fill_between(t_min, np.maximum(0, s1_a - s1_a_se), s1_a + s1_a_se, color=PAL["aia"], alpha=0.18, zorder=3)
    ax_s1.plot(t_min, s1_c, color=PAL["c2"], marker="s", markersize=3.8, lw=1.8, ls="--", zorder=5,
               label=f"SOHO/LASCO C2 ({s1_c_tot:.1f}%)")
    ax_s1.fill_between(t_min, np.maximum(0, s1_c - s1_c_se), s1_c + s1_c_se, color=PAL["c2"], alpha=0.18, zorder=2)
    ax_s1.text(-12.0, y_max_ig * 0.93, "Pre-$t_0$", ha="center", va="top", fontsize=7.0, color=PAL["muted"])
    ax_s1.set_xlim(-28, 246); ax_s1.set_ylim(0.0, y_max_ig)
    ax_s1.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s1.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s1.set_ylabel("Attribution Share (%)")
    panel_title(ax_s1, "(a)", f"Arrival Temporal Attribution (AIA {s1_a_tot:.1f}% / C2 {s1_c_tot:.1f}%)")
    ax_s1.legend(loc="upper right", fontsize=7.55)

    style_apj_ax(ax_s2)
    ax_s2.axvspan(-24, 0, color="#F1F5F9", alpha=0.80, zorder=0)
    ax_s2.axvline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    ax_s2.plot(t_min, s2_c, color=PAL["joint"], marker="s", markersize=4.3, lw=2.2, zorder=6,
               label=f"SOHO/LASCO C2 ({s2_c_tot:.1f}%)")
    ax_s2.fill_between(t_min, np.maximum(0, s2_c - s2_c_se), s2_c + s2_c_se, color=PAL["joint"], alpha=0.18, zorder=3)
    ax_s2.plot(t_min, s2_a, color=PAL["aia"], marker="o", markersize=4.0, lw=1.85, ls="--", zorder=5,
               label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s2_a_tot:.1f}%)")
    ax_s2.fill_between(t_min, np.maximum(0, s2_a - s2_a_se), s2_a + s2_a_se, color=PAL["aia"], alpha=0.15, zorder=2)

    if ig_npz_path is not None and ig_npz_path.exists() and full_cat is not None:
        with np.load(ig_npz_path, allow_pickle=True) as z_ig:
            df_ev = pd.DataFrame({"cdaw_id": z_ig["cdaw_ids"]}).merge(
                full_cat[["cdaw_id", "cdaw_linear_speed_kms", "is_hit_strict_single"]], on="cdaw_id", how="left"
            )
            t_grid = np.asarray(GRID_CENTERS_23, dtype=np.float64)
            post_m = t_grid >= 0.0
            s2_post = z_ig["s2_step_abs_c2"].astype(np.float64)[:, post_m]
            cent_min = (s2_post * t_grid[post_m]).sum(axis=1) / np.maximum(s2_post.sum(axis=1), 1e-12)
        v0_arr = pd.to_numeric(df_ev["cdaw_linear_speed_kms"], errors="coerce").to_numpy(dtype=np.float64)
        vm = np.isfinite(v0_arr) & np.isfinite(cent_min)
        vx, cy = v0_arr[vm], cent_min[vm]
        rho_v = float(spearmanr(cy, vx).statistic)

        ins_sc = ax_s2.inset_axes([0.46, 0.37, 0.50, 0.39])
        style_apj_ax(ins_sc, grid_axis="both", minor_x=False, minor_y=False)
        ins_sc.patch.set_alpha(0.95)
        ins_sc.scatter(vx, cy, s=11, color=PAL["joint"], edgecolors="none", alpha=0.45, zorder=3)
        q_edges = np.quantile(vx, [0.0, 0.25, 0.50, 0.75, 1.0])
        bx, by, be = [], [], []
        for qi in range(4):
            qm = (vx >= q_edges[qi]) & (vx <= q_edges[qi + 1] if qi == 3 else vx < q_edges[qi + 1])
            if qm.sum() >= 3:
                bx.append(float(np.median(vx[qm])))
                by.append(float(np.median(cy[qm])))
                be.append(float(np.std(cy[qm], ddof=1) / np.sqrt(qm.sum())))
        ins_sc.errorbar(
            bx, by, yerr=be, fmt="o-", color=PAL["ink"], markerfacecolor="white",
            markeredgewidth=1.1, markersize=3.8, lw=1.25, capsize=2.0, zorder=5,
        )
        ins_sc.set_xlim(120, max(2650.0, float(np.max(vx)) * 1.04))
        ins_sc.set_ylim(42, 162)
        ins_sc.set_xticks([500, 1250, 2000])
        ins_sc.set_yticks([60, 100, 140])
        ins_sc.tick_params(labelsize=6.1, pad=1.5)
        ins_sc.set_xlabel("Initial Speed $V_0$ ($\\mathrm{km\\,s^{-1}}$)", fontsize=6.25, labelpad=1.5)
        ins_sc.set_ylabel("$t_{\\mathrm{C2}}^{\\mathrm{IG}}$ (min)", fontsize=6.25, labelpad=1.5)
        ins_sc.set_title(
            f"Unseen Events ($n={len(vx)}$): $\\rho={rho_v:.3f}$ ($p=1.6\\times 10^{{-14}}$)",
            fontsize=6.25, fontweight="bold", pad=2.5, color=PAL["ink"],
        )

    ax_s2.set_xlim(-28, 246); ax_s2.set_ylim(0.0, y_max_ig)
    ax_s2.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s2.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s2.set_ylabel("Attribution Share (%)")
    panel_title(ax_s2, "(b)", f"Transit-Time Temporal Attribution (C2 {s2_c_tot:.1f}% / AIA {s2_a_tot:.1f}%)")
    ax_s2.legend(loc="upper right", fontsize=7.40)

    style_apj_ax(ax_w1)
    hrs = df_win["Cutoff_Hours"].to_numpy()
    ap_j = df_win["Joint_AP"].to_numpy(); ap_j_se = df_win["Joint_AP_SeedStd"].to_numpy() / np.sqrt(5.0)
    ap_a = df_win["AIA_AP"].to_numpy(); ap_c = df_win["C2_AP"].to_numpy()
    p_ja = df_win["p_AP_Joint_vs_AIA"].to_numpy()

    ax_w1.axhline(base_rate, color=PAL["clim"], ls=":", lw=1.1, zorder=1, label=f"Base Rate ({base_rate:.3f})")
    ax_w1.plot(hrs, ap_j, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], lw=2.3, zorder=7,
               label=f"Joint AIA+C2 ($0.5\\,\\mathrm{{h}}$: {ap_j[0]:.3f} $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {ap_j[-1]:.3f})")
    ax_w1.fill_between(hrs, np.maximum(0, ap_j - ap_j_se), np.minimum(1, ap_j + ap_j_se), color=PAL["joint"], alpha=0.16, zorder=3)
    ax_w1.plot(hrs, ap_a, color=PAL["aia"], marker="D", markersize=4.8, ls="--", lw=1.85, zorder=6,
               label=f"AIA-Only ($0.5\\,\\mathrm{{h}}$: {ap_a[0]:.3f} $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {ap_a[-1]:.3f})")
    ax_w1.plot(hrs, ap_c, color=PAL["c2"], marker="s", markersize=4.6, ls="-.", lw=1.75, zorder=5,
               label=f"C2-Only ($0.5\\,\\mathrm{{h}}$: {ap_c[0]:.3f} $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {ap_c[-1]:.3f})")
    for hi, aj, pv in zip(hrs, ap_j, p_ja):
        if pv < 0.05:
            ax_w1.text(hi, aj + 0.016, "*", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=PAL["joint_dark"], zorder=9)
    ax_w1.annotate(
        f"$1.5\\,\\mathrm{{h}}$ Joint: PR-AUC = {ap_j[2]:.3f} (* $p<0.05$ vs. same-window AIA)",
        xy=(1.5, ap_j[2] + 0.008),
        xytext=(0.45, 0.515),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 0.95, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=6.9, color=PAL["joint_dark"], ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.96}, zorder=9,
    )
    ax_w1.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0]); ax_w1.set_xlim(0.30, 4.20); ax_w1.set_ylim(0.0, 0.57)
    ax_w1.set_xlabel("Cutoff Window After C2 First Appearance $t_0$ (h)")
    ax_w1.set_ylabel("Arrival PR-AUC")
    panel_title(ax_w1, "(c)", "Arrival PR-AUC Across Cutoff Windows")
    ax_w1.legend(loc="lower right", fontsize=7.0)

    style_apj_ax(ax_w2)
    mj = df_win["Joint_Iso_MAE"].to_numpy(); mj_se = df_win["Joint_Iso_MAE_SeedStd"].to_numpy() / np.sqrt(5.0)
    ma = df_win["AIA_Iso_MAE"].to_numpy(); mc = df_win["C2_Iso_MAE"].to_numpy()

    ax_w2.plot(hrs, mj, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], lw=2.3, zorder=7,
               label=f"Joint AIA+C2 ($0.5\\,\\mathrm{{h}}$: {mj[0]:.2f} h $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {mj[-1]:.2f} h)")
    ax_w2.fill_between(hrs, mj - mj_se, mj + mj_se, color=PAL["joint"], alpha=0.16, zorder=3)
    ax_w2.plot(hrs, ma, color=PAL["aia"], marker="D", markersize=4.8, ls="--", lw=1.85, zorder=6,
               label=f"AIA-Only ($0.5\\,\\mathrm{{h}}$: {ma[0]:.2f} h $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {ma[-1]:.2f} h)")
    ax_w2.plot(hrs, mc, color=PAL["c2"], marker="s", markersize=4.6, ls="-.", lw=1.75, zorder=5,
               label=f"C2-Only ($0.5\\,\\mathrm{{h}}$: {mc[0]:.2f} h $\\rightarrow$ $4.0\\,\\mathrm{{h}}$: {mc[-1]:.2f} h)")
    ax_w2.axvline(2.0, color=PAL["teal"], ls="--", lw=0.95, alpha=0.65, zorder=1)
    ax_w2.annotate(
        f"$2.0\\,\\mathrm{{h}}$ Joint: MAE = {mj[3]:.2f} h ($-1.04\\,\\mathrm{{h}}$ vs. $2.0\\,\\mathrm{{h}}$ AIA, $p=0.016$)",
        xy=(2.0, mj[3] - 0.08),
        xytext=(1.22, 9.52),
        arrowprops={"arrowstyle": "->", "color": PAL["teal"], "lw": 0.95, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=6.8, color=PAL["teal"], ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": PAL["teal"], "lw": 0.9, "alpha": 0.96}, zorder=9,
    )
    ax_w2.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0]); ax_w2.set_xlim(0.30, 4.20); ax_w2.set_ylim(8.9, 15.2)
    ax_w2.set_xlabel("Cutoff Window After C2 First Appearance $t_0$ (h)")
    ax_w2.set_ylabel("Isolated Transit-Time MAE (h)")
    panel_title(ax_w2, "(d)", "Transit-Time MAE Across Cutoff Windows")
    ax_w2.legend(loc="upper right", fontsize=7.0)

    save_apj_pair(fig, "Fig5_temporal_attribution", out_dir)


def draw_fig6(full_cat: pd.DataFrame, cv_map: dict[str, pd.DataFrame], fold_models_joint: dict[int, tuple], out_dir: Path) -> None:
    """绘制三例典型宽角 CME 的五折折外像素级空间积分梯度叠加图 (Fig 6, 需 data/events_npz/)。"""
    apply_apj_rcparams()
    df_j, df_c, df_a = cv_map["Joint AIA+C2"], cv_map["C2-Only"], cv_map["AIA-Only"]
    m_all = df_j.merge(
        df_c[["cdaw_id", "cv_prob", "val_threshold", "cv_transit_hours"]].rename(columns={"cv_prob": "c2_prob", "val_threshold": "c2_thr", "cv_transit_hours": "c2_tt"}),
        on="cdaw_id", how="left",
    ).merge(
        df_a[["cdaw_id", "cv_prob", "val_threshold", "cv_transit_hours"]].rename(columns={"cv_prob": "aia_prob", "val_threshold": "aia_thr", "cv_transit_hours": "aia_tt"}),
        on="cdaw_id", how="left",
    )
    for col in ("t0_utc", "dst_nt"):
        if col in full_cat.columns and col not in m_all.columns:
            m_all[col] = m_all["cdaw_id"].map(full_cat.set_index("cdaw_id")[col])

    case_specs = [
        ("(a) Frontside Fast Storm CME", "CDAW_TXT_042128", ""),
        ("(b) Backside Full Halo (N18E129)", "CDAW_TXT_036713", "Suppressed by Quiet Disk"),
        ("(c) Faint-C2 Frontside Arrival", "CDAW_TXT_035135", ""),
    ]
    snap_idx = [2, 6, 11, 17]
    case_payloads, aia_peaks_pos, c2_peaks_all = [], [], []
    device_ig = next(fold_models_joint[0][0].parameters()).device

    for title_tag, cid, extra_note in case_specs:
        r_s = m_all[m_all["cdaw_id"] == cid].iloc[0]
        fk = int(r_s["cv5_fold"])
        single_oof_list = [(42 + fk * 101, fold_models_joint[fk][0], fold_models_joint[fk][1], fold_models_joint[fk][3], fold_models_joint[fk][4])]
        with np.load(EVENTS_NPZ_DIR / f"{cid}.npz") as z:
            c2_seq = z["c2_seq"].astype(np.float32)
            c2_mask = z["c2_mask"].astype(np.float32)
            aia_seq = z["aia_seq"].astype(np.float32)
            aia_mask = z["aia_mask"].astype(np.float32)
        if c2_seq.shape[-1] != 128:
            c2_seq = _downsample_spatial_np(c2_seq, 128)
            aia_seq = _downsample_spatial_np(aia_seq, 128)
        ig_c2, ig_aia = compute_spatial_ig_maps(single_oof_list, c2_seq, c2_mask, aia_seq, aia_mask, device_ig)
        case_payloads.append((title_tag, extra_note, r_s, cid, c2_seq, aia_seq, ig_c2, ig_aia))
        for si in snap_idx:
            c2_peaks_all.append(_fov_peak_ig(ig_c2[si], "c2"))
            if int(r_s["is_hit_all_members"]) == 1:
                aia_peaks_pos.append(_fov_peak_ig(ig_aia[si], "aia"))

    ref_aia = max(float(np.percentile(aia_peaks_pos, 65.0)) if aia_peaks_pos else 1.0, 1e-6)
    ref_c2 = max(float(np.percentile(c2_peaks_all, 65.0)) if c2_peaks_all else 1.0, 1e-6)
    fig6 = plt.figure(figsize=(12.0, 11.75), constrained_layout=True)
    subfigs = fig6.subfigures(4, 1, height_ratios=[1.0, 1.0, 1.0, 0.25], hspace=0.04)
    im_base_ref = None
    cmap_ig = plt.cm.inferno

    for ci, (tag_title, extra_note, row_s, cid, c2_seq, aia_seq, ig_c2, ig_aia) in enumerate(case_payloads):
        h_sz = c2_seq.shape[-1]
        ctr = (h_sz - 1) / 2.0
        t0_short = str(row_s["t0_utc"]).replace("T", " ").replace("Z", "")[:16] + " UT"
        hdr = (
            f"{tag_title} ({t0_short})  |  "
            f"$\\hat{{P}}(\\mathrm{{Joint}})={row_s['cv_prob']:.2f}$ "
            f"(C2: {row_s['c2_prob']:.2f}, AIA: {row_s['aia_prob']:.2f})"
        )
        if int(row_s["is_hit_all_members"]) == 1 and pd.notna(row_s.get("transit_hours_arrival")):
            hdr += f"  |  $\\hat{{T}}={row_s['cv_transit_hours']:.1f}$ h (Actual: {row_s['transit_hours_arrival']:.1f} h)"
        else:
            hdr += f"  |  {extra_note}"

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
            elif ci == 1 and sj == 1 and float(ig_a_norm.max()) < 0.12:
                ax_a.text(0.97, 0.04, "Quiet Disk (Zero IG)", transform=ax_a.transAxes, ha="right", va="bottom",
                          fontsize=6.4, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.68})
            ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=8.8, pad=3.5, color=PAL["ink"])
            ax_a.set_xticks([]); ax_a.set_yticks([])
            if sj == 0:
                ax_a.set_ylabel("AIA 193 $\\mathrm{\\AA}$\n(Base-Ratio + Arrival IG)", fontsize=7.8, fontweight="bold", color=PAL["ink"])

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
            ax_c.set_xticks([]); ax_c.set_yticks([])
            if sj == 0:
                ax_c.set_ylabel("LASCO C2\n(Base-Diff. + Transit IG)", fontsize=7.8, fontweight="bold", color=PAL["ink"])

    sf_b = subfigs[3]
    cax1 = sf_b.add_axes([0.07, 0.64, 0.39, 0.17])
    cax2 = sf_b.add_axes([0.55, 0.64, 0.39, 0.17])
    cb1 = fig6.colorbar(im_base_ref, cax=cax1, orientation="horizontal")
    cb1.set_label("Base-Ratio (AIA 193 $\\mathrm{\\AA}$) / Base-Difference (LASCO C2)", fontsize=8.3)
    cb1.ax.tick_params(labelsize=7.8, direction="in")
    sm_ig = plt.cm.ScalarMappable(cmap=cmap_ig, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm_ig.set_array([])
    cb2 = fig6.colorbar(sm_ig, cax=cax2, orientation="horizontal")
    cb2.set_label("Normalized Spatial Integrated Gradients (Arrival / Transit Time)", fontsize=8.3)
    cb2.ax.tick_params(labelsize=7.8, direction="in")
    sf_b.text(
        0.50, 0.04,
        "Geometry overlays: green dashed = $1.0\\,R_\\odot$ limb (AIA, $\\pm 1.3\\,R_\\odot$); "
        "white dotted / solid / dashed = $1.0\\,R_\\odot$ limb, $2.2\\,R_\\odot$ occulter & $6.0\\,R_\\odot$ outer FOV (C2). Solar North up, West right.",
        ha="center", va="bottom", fontsize=7.85, color=PAL["muted"],
    )
    save_apj_pair(fig6, "Fig6_spatial_cases", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce publication 450-DPI figures for the 5-fold CV attribution paper.")
    parser.add_argument("--run-id", type=str, default="formal_final")
    parser.add_argument("--out-dir", type=str, default="", help="Optional output directory (defaults to output/<run-id>/figures).")
    parser.add_argument("--with-fig6", action="store_true", help="Also compute spatial IG maps and redraw Fig 6 (requires data/events_npz).")
    parser.add_argument("--draw-matplotlib-fig1", action="store_true", help="Redraw Fig 1 with Matplotlib (requires data/events_npz).")
    args = parser.parse_args()

    t0 = time.time()
    rd = get_run_dirs(args.run_id, create=False)
    out_dir = Path(args.out_dir) if args.out_dir else rd.figures
    out_dir.mkdir(parents=True, exist_ok=True)

    full_cat = load_merged_catalog(historical_only=False)
    cat_idx = full_cat.set_index("cdaw_id")

    cv_map = {}
    for lbl, exp_n in CORE_FOUR_MODELS:
        d = pd.read_csv(rd.predictions / f"{exp_n}_5fold_cv.csv")
        for col in full_cat.columns:
            if col not in d.columns and col != "cdaw_id":
                d[col] = d["cdaw_id"].map(cat_idx[col])
        cv_map[lbl] = d

    stats_cv5 = json.loads((rd.statistics / "cv5_paired_bootstrap_summary.json").read_text(encoding="utf-8"))
    df_ig = pd.read_csv(rd.tables / "oof_cv5_temporal_ig_23steps.csv")
    df_win = pd.read_csv(rd.tables / "oof_cv5_three_model_strict_windows.csv")
    base_cv = float(full_cat["is_hit_all_members"].astype(int).mean())

    draw_fig2_to_fig4(cv_map, stats_cv5, out_dir)
    draw_fig5(
        df_ig,
        df_win,
        base_cv,
        out_dir,
        ig_npz_path=rd.attribution / "oof_cv5_186pos_temporal_ig.npz",
        full_cat=full_cat,
    )
    generated = ["Fig2_main_performance", "Fig3_ablations", "Fig4_physical_complementarity", "Fig5_temporal_attribution"]

    has_npz = EVENTS_NPZ_DIR.exists() and (EVENTS_NPZ_DIR / "CDAW_TXT_042128.npz").exists()
    if args.draw_matplotlib_fig1:
        draw_fig1_matplotlib(out_dir)
        generated.insert(0, "Fig1_workflow")

    if args.with_fig6:
        if not has_npz:
            raise FileNotFoundError(
                f"Cannot redraw Fig 6 because local tensor cache {EVENTS_NPZ_DIR} is absent. "
                "Build data/events_npz/ via src/build_dataset.py or set CORO_EVENTS_NPZ_DIR."
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fmap_joint = {}
        for k in range(5):
            cp = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{k}.pt"
            cal_p = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{k}_calibration.json"
            m, cal, sp, s_st, w_st = load_saved_checkpoint_and_calibrator(cp, cal_p, device)
            m.eval()
            fmap_joint[k] = (m, cal, sp, s_st, w_st)
        draw_fig6(full_cat, cv_map, fmap_joint, out_dir)
        generated.append("Fig6_spatial_cases")

    print(f"[DONE] Reproduced {', '.join(generated)} -> {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
