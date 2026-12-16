# -*- coding: utf-8 -*-
"""
Reproduce manuscript metrics (Tables 1-2), paired statistical tests (p <= 0.036),
and unified ApJ / Solar Physics Figures 2-4 directly from data/catalog.csv and results/predictions/.

Usage:
    python -m src.evaluate_and_plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import gaussian_kde, wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.apj_style import PAL, apply_apj_rcparams, panel_title, save_apj_pair, style_apj_ax
from src.config import (
    ARCHIVED_PREDICTIONS_DIR,
    ARCHIVED_TABLES_DIR,
    CATALOG_PATH,
    FEATURES_PATH,
    FIGURES_DIR,
    PREDICTIONS_DIR,
    ensure_output_dirs,
)
from src.metrics import evaluate_comprehensive_forecast

CONTROLLED_MODELS: list[tuple[str, str]] = [
    ("C2-Only", "c2_only"),
    ("AIA-Only", "aia_only"),
    ("Time-Averaged", "time_averaged"),
    ("Joint AIA+C2", "joint_aia_c2"),
]


def solve_1d_dbm_hours(v0_kms: float, w_sw: float = 450.0, gamma: float = 0.2e-7) -> float:
    """Analytical 1D DBM transit time (Eq. 3): R0 = 5 R_sun to 1 AU."""
    r_sun_km = 695700.0
    au_km = 149597870.7
    dist_km = au_km - 5.0 * r_sun_km
    v0 = float(np.clip(v0_kms, 120.0, 3500.0))
    dv = v0 - w_sw
    if abs(dv) < 1e-3:
        return dist_km / w_sw / 3600.0

    def f(t_sec: float) -> float:
        return w_sw * t_sec + (np.sign(dv) / gamma) * np.log(1.0 + gamma * abs(dv) * t_sec) - dist_km

    return float(brentq(f, 3600.0, 400.0 * 3600.0) / 3600.0)


def _load_catalog_with_active_disk() -> pd.DataFrame:
    cat = pd.read_csv(CATALOG_PATH)
    if FEATURES_PATH.exists():
        feats = pd.read_csv(FEATURES_PATH)
        if {"aia_valid_ratio", "aia_dim_area_full_max", "aia_dim_area_center_max", "aia_flare_p99_full", "aia_rd_abs_p95"}.issubset(feats.columns):
            active = (feats["aia_valid_ratio"] >= 6.0 / 23.0) & (
                (feats["aia_dim_area_full_max"] >= 0.0080)
                | (feats["aia_dim_area_center_max"] >= 0.0100)
                | (feats["aia_flare_p99_full"] >= 1.00)
                | (feats["aia_rd_abs_p95"] >= 0.250)
            )
            feats = feats[["cdaw_id"]].assign(aia_is_active_disk=active.astype(int))
            if "aia_is_active_disk" in cat.columns:
                cat = cat.drop(columns=["aia_is_active_disk"])
            cat = cat.merge(feats, on="cdaw_id", how="left")
    return cat


def _resolve_pred_dir(prefer_output: bool) -> Path:
    if prefer_output and (PREDICTIONS_DIR / "joint_aia_c2_5fold_cv.csv").exists():
        return PREDICTIONS_DIR
    return ARCHIVED_PREDICTIONS_DIR


def _cluster_bootstrap_prauc_onesided(
    y: np.ndarray,
    groups: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 3000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)
    diffs = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[i] for i in picked])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        diffs.append(float(average_precision_score(yb, p_a[idx]) - average_precision_score(yb, p_b[idx])))
    arr = np.asarray(diffs, dtype=np.float64)
    return float(arr.mean()), float((arr <= 0.0).mean())


def _cluster_bootstrap_ci(
    y: np.ndarray,
    groups: np.ndarray,
    p: np.ndarray,
    n_boot: int = 3000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)
    vals = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[i] for i in picked])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            vals.append(float(average_precision_score(yb, p[idx])))
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def summarize_and_verify(cat: pd.DataFrame, pred_dir: Path, n_boot: int = 3000) -> dict[str, pd.DataFrame]:
    print("=" * 92)
    print("1. Dataset Overview (Table 1)")
    print("=" * 92)
    for tag, sub in [
        ("SC24 (2010-2021)", cat[cat["sc_split"] == "trainval_sc24"]),
        ("SC25 (2022-2026)", cat[cat["sc_split"] == "test_sc25"]),
        ("Full Catalog", cat),
    ]:
        n_all = len(sub)
        n_pos = int(sub["is_hit_all_members"].sum())
        n_prim = int(sub["is_hit_primary_any"].sum())
        n_iso = int(sub["is_hit_strict_single"].sum())
        n_cl = int(sub["burst_group_id"].nunique())
        tt_mean = float(sub.loc[sub["is_hit_primary_any"] == 1, "transit_hours_arrival"].mean())
        print(
            f"  {tag:18s} | N={n_all:4d} | Hits={n_pos:3d} ({100*n_pos/n_all:.2f}%) | "
            f"Primary={n_prim:3d} | Isolated={n_iso:3d} | Clusters={n_cl:3d} | Mean TT={tt_mean:.2f} h"
        )

    print("\n" + "=" * 92)
    print("2. Controlled Evaluation Summary (Table 2)")
    print("=" * 92)

    cv_preds: dict[str, pd.DataFrame] = {}
    sc25_preds: dict[str, pd.DataFrame] = {}
    rows_cv, rows_sc25 = [], []

    p_base_cv = float(cat["is_hit_all_members"].mean())
    bs_clim_cv = p_base_cv * (1.0 - p_base_cv)
    sc25_cat = cat[cat["sc_split"] == "test_sc25"]
    p_base_sc25 = float(sc25_cat["is_hit_all_members"].mean())
    bs_clim_sc25 = p_base_sc25 * (1.0 - p_base_sc25)

    for lbl, exp_n in CONTROLLED_MODELS:
        db = pd.read_csv(pred_dir / f"{exp_n}_5fold_cv.csv")
        da = pd.read_csv(pred_dir / f"{exp_n}_sc25_independent.csv")
        for df_x in (db, da):
            for col in ("transit_hours_arrival", "is_full_halo", "aia_is_active_disk", "burst_group_id", "is_storm_dst100", "cdaw_linear_speed_kms"):
                if col not in df_x.columns and col in cat.columns:
                    df_x[col] = df_x["cdaw_id"].map(cat.set_index("cdaw_id")[col])
        cv_preds[lbl] = db
        sc25_preds[lbl] = da

        p_cv = db["cv_prob"].to_numpy()
        thr_cv = float(db["val_threshold"].median())
        m_cv = evaluate_comprehensive_forecast(db, p_cv, thr_cv)
        bss_cv = 1.0 - m_cv["brier"] / bs_clim_cv

        prim_cv = db[(db["is_hit_primary_any"] == 1) & db["transit_hours_arrival"].notna()]
        iso_cv = db[(db["is_hit_strict_single"] == 1) & db["transit_hours_arrival"].notna()]
        mae_prim_cv = float((prim_cv["cv_transit_hours"] - prim_cv["transit_hours_arrival"]).abs().mean())
        mae_iso_cv = float((iso_cv["cv_transit_hours"] - iso_cv["transit_hours_arrival"]).abs().mean())
        r_iso_cv = float(np.corrcoef(iso_cv["cv_transit_hours"], iso_cv["transit_hours_arrival"])[0, 1])

        rows_cv.append({
            "Model": lbl,
            "PR_AUC": round(m_cv["pr_auc"], 4),
            "ROC_AUC": round(m_cv["roc_auc"], 4),
            "Brier": round(m_cv["brier"], 4),
            "BSS": round(bss_cv, 3),
            "Backside_Halo_POFD_%": round(m_cv.get("backside_full_halo_pofd", np.nan) * 100.0, 2),
            "Iso115_MAE_h": round(mae_iso_cv, 2),
            "Prim151_MAE_h": round(mae_prim_cv, 2),
            "Iso115_r": round(r_iso_cv, 3),
        })

        p_a = da["ens_prob"].to_numpy()
        thr_a = float(da["val_threshold"].iloc[0])
        m_a = evaluate_comprehensive_forecast(da, p_a, thr_a)
        bss_a = 1.0 - m_a["brier"] / bs_clim_sc25

        prim_a = da[(da["is_hit_primary_any"] == 1) & da["transit_hours_arrival"].notna()]
        iso_a = da[(da["is_hit_strict_single"] == 1) & da["transit_hours_arrival"].notna()]
        mae_prim_a = float((prim_a["ens_transit_hours"] - prim_a["transit_hours_arrival"]).abs().mean())
        mae_iso_a = float((iso_a["ens_transit_hours"] - iso_a["transit_hours_arrival"]).abs().mean())
        bias_iso_a = float((iso_a["ens_transit_hours"] - iso_a["transit_hours_arrival"]).mean())
        mae_iso_debiased = float(((iso_a["ens_transit_hours"] - bias_iso_a) - iso_a["transit_hours_arrival"]).abs().mean())
        r_iso_a = float(np.corrcoef(iso_a["ens_transit_hours"], iso_a["transit_hours_arrival"])[0, 1])

        rows_sc25.append({
            "Model": lbl,
            "PR_AUC": round(m_a["pr_auc"], 4),
            "ROC_AUC": round(m_a["roc_auc"], 4),
            "Brier": round(m_a["brier"], 4),
            "BSS": round(bss_a, 3),
            "Backside_Halo_POFD_%": round(m_a.get("backside_full_halo_pofd", np.nan) * 100.0, 2),
            "Iso36_MAE_h": round(mae_iso_a, 2),
            "Iso36_Debiased_MAE_h": round(mae_iso_debiased, 2),
            "Prim65_MAE_h": round(mae_prim_a, 2),
            "Iso36_r": round(r_iso_a, 3),
        })

    df_cv_sum = pd.DataFrame(rows_cv)
    df_sc25_sum = pd.DataFrame(rows_sc25)
    print("\n[Full 5-Fold Burst-Cluster CV (N = 2,542)]")
    print(df_cv_sum.to_string(index=False))
    print("\n[SC25 Independent Test (N = 1,103)]")
    print(df_sc25_sum.to_string(index=False))

    j_cv = cv_preds["Joint AIA+C2"]
    iso_j = j_cv[(j_cv["is_hit_strict_single"] == 1) & j_cv["transit_hours_arrival"].notna()]
    det_iso = iso_j[iso_j["cv_prob"] >= iso_j["val_threshold"]]
    det_mae = float((det_iso["cv_transit_hours"] - det_iso["transit_hours_arrival"]).abs().mean())
    det_lead = float((det_iso["transit_hours_arrival"] - 4.0).median())
    print(
        f"\n[Two-Stage Operational Hits | Joint AIA+C2 5-Fold CV Isolated] "
        f"Detected n={len(det_iso)}/{len(iso_j)}, MAE={det_mae:.2f} h, Median Lead Time={det_lead:.1f} h"
    )

    print("\n" + "=" * 92)
    print(f"3. Paired One-Sided Significance Tests (Full 5-Fold CV, Joint AIA+C2 vs Controls, B={n_boot})")
    print("=" * 92)
    ref_cv = cv_preds["Joint AIA+C2"].sort_values("cdaw_id").reset_index(drop=True)
    y_ref = ref_cv["is_hit_all_members"].astype(int).to_numpy()
    g_ref = ref_cv["burst_group_id"].to_numpy()
    p_ref = ref_cv["cv_prob"].to_numpy()
    m_iso = (ref_cv["is_hit_strict_single"] == 1) & ref_cv["transit_hours_arrival"].notna()
    m_prim = (ref_cv["is_hit_primary_any"] == 1) & ref_cv["transit_hours_arrival"].notna()
    ae_ref_iso = (ref_cv.loc[m_iso, "cv_transit_hours"] - ref_cv.loc[m_iso, "transit_hours_arrival"]).abs().to_numpy()
    ae_ref_prim = (ref_cv.loc[m_prim, "cv_transit_hours"] - ref_cv.loc[m_prim, "transit_hours_arrival"]).abs().to_numpy()

    for ctrl_lbl in ("C2-Only", "AIA-Only", "Time-Averaged"):
        c_cv = cv_preds[ctrl_lbl].sort_values("cdaw_id").reset_index(drop=True)
        d_pr, p_pr = _cluster_bootstrap_prauc_onesided(y_ref, g_ref, p_ref, c_cv["cv_prob"].to_numpy(), n_boot=n_boot)
        ae_c_iso = (c_cv.loc[m_iso, "cv_transit_hours"] - c_cv.loc[m_iso, "transit_hours_arrival"]).abs().to_numpy()
        ae_c_prim = (c_cv.loc[m_prim, "cv_transit_hours"] - c_cv.loc[m_prim, "transit_hours_arrival"]).abs().to_numpy()
        p_w_iso = float(wilcoxon(ae_c_iso - ae_ref_iso, alternative="greater").pvalue)
        p_w_prim = float(wilcoxon(ae_c_prim - ae_ref_prim, alternative="greater").pvalue)
        print(
            f"  vs {ctrl_lbl:14s} | ΔPR-AUC={d_pr:+.4f} (p={p_pr:.4f}) | "
            f"Iso-115 Wilcoxon p={p_w_iso:.4f} | Prim-115/151 Wilcoxon p={p_w_prim:.4f}"
        )

    return {"cv": df_cv_sum, "sc25": df_sc25_sum}


def build_fig2(cat: pd.DataFrame, pred_dir: Path, out_dir: Path) -> None:
    """Reproduce ApJ-styled Fig2_main_performance (.png 450 DPI + .pdf)."""
    apply_apj_rcparams()
    cat_idx = cat.set_index("cdaw_id")
    df_sc25 = pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")
    df_cv = pd.read_csv(pred_dir / "joint_aia_c2_5fold_cv.csv")
    for df in (df_sc25, df_cv):
        for col in ("transit_hours_arrival", "cdaw_linear_speed_kms", "is_hit_strict_single", "is_hit_primary_any"):
            if col not in df.columns and col in cat_idx.columns:
                df[col] = df["cdaw_id"].map(cat_idx[col])

    fig = plt.figure(figsize=(12.4, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.10, wspace=0.09)
    ax_pr, ax_cal = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_tt, ax_ecdf = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    style_apj_ax(ax_pr)
    rec_grid = np.linspace(0.01, 1.0, 300)
    iso_lbl_pos = {0.2: (0.45, 0.125), 0.3: (0.58, 0.205), 0.4: (0.86, 0.270), 0.5: (0.86, 0.365)}
    for f1_iso in (0.2, 0.3, 0.4, 0.5):
        denom = 2.0 * rec_grid - f1_iso
        valid = denom > 1e-4
        prec_iso = np.where(valid, (f1_iso * rec_grid) / np.maximum(denom, 1e-4), np.nan)
        prec_iso[(prec_iso < 0) | (prec_iso > 1.02)] = np.nan
        ax_pr.plot(rec_grid, prec_iso, color="#CBD5E1", lw=0.75, ls="-", zorder=1)
        xl, yl = iso_lbl_pos[f1_iso]
        ax_pr.text(xl, yl, f"$F_1={f1_iso:.1f}$", fontsize=7.2, color="#94A3B8", ha="center", va="bottom",
                   bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.82})

    base_prior = float(df_sc25["is_hit_all_members"].mean())
    ax_pr.axhline(base_prior, color=PAL["clim"], linestyle=":", linewidth=1.1, label=f"Base Rate ({base_prior:.3f})", zorder=2)
    for lbl, exp_n, col, ls, lw, zd in [
        ("Joint AIA+C2", "joint_aia_c2", PAL["joint"], "-", 2.35, 7),
        ("AIA-Only", "aia_only", PAL["aia"], "--", 1.75, 5),
        ("Time-Averaged", "time_averaged", PAL["abl"], "-.", 1.65, 4),
        ("C2-Only", "c2_only", PAL["c2"], ":", 1.85, 3),
    ]:
        d_i = pd.read_csv(pred_dir / f"{exp_n}_sc25_independent.csv")
        yi, pi = d_i["is_hit_all_members"].to_numpy(), d_i["ens_prob"].to_numpy()
        prec, rec, _ = precision_recall_curve(yi, pi)
        ap = float(average_precision_score(yi, pi))
        ax_pr.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, zorder=zd, label=f"{lbl} (AP = {ap:.3f})")

    thr_m = float(df_sc25["val_threshold"].iloc[0])
    y_a = df_sc25["is_hit_all_members"].to_numpy().astype(int)
    p_a = df_sc25["ens_prob"].to_numpy()
    pred_a = (p_a >= thr_m).astype(int)
    tp = int(((pred_a == 1) & (y_a == 1)).sum())
    fp = int(((pred_a == 1) & (y_a == 0)).sum())
    fn = int(((pred_a == 0) & (y_a == 1)).sum())
    rec_op, prec_op = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    f1_op = 2 * prec_op * rec_op / max(prec_op + rec_op, 1e-12)
    ax_pr.scatter([rec_op], [prec_op], s=74, color=PAL["joint"], edgecolors=PAL["ink"], linewidth=1.0, zorder=9,
                  label=f"Threshold $\\theta^*={thr_m:.3f}$ ($F_1={f1_op:.3f}$)")
    ax_pr.annotate(
        f"POD = {rec_op*100:.1f}%\nPrec = {prec_op*100:.1f}%",
        xy=(rec_op, prec_op), xytext=(0.45, 0.56),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 0.95},
        fontsize=7.5, color=PAL["joint_dark"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.94}, zorder=9,
    )
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall (Probability of Detection, POD)")
    ax_pr.set_ylabel("Precision ($1 - \\mathrm{FAR}$)")
    panel_title(ax_pr, "(a)", "Stage-1 Precision–Recall Curves (SC25, $N=1{,}103$)")
    ax_pr.legend(loc="upper right", fontsize=7.9)

    style_apj_ax(ax_cal)
    p_raw = 1.0 / (1.0 + np.exp(-np.clip(df_sc25["ens_logit"].to_numpy(), -30, 30)))
    lim_cal = 0.70
    ax_cal.plot([0, lim_cal], [0, lim_cal], color=PAL["ink"], linestyle="--", linewidth=1.05, label="Ideal 1:1 Calibration", zorder=2)
    ax_cal.fill_between([0, lim_cal], [-0.04, lim_cal - 0.04], [0.04, lim_cal + 0.04], color="#E2E8F0", alpha=0.45, zorder=1)
    bs_clim = base_prior * (1.0 - base_prior)
    for p_arr, nm, col, mk, ls in [
        (p_raw, "Uncalibrated", PAL["amber"], "s", "--"),
        (p_a, "Joint AIA+C2 (Calibrated)", PAL["joint"], "o", "-"),
    ]:
        qs = np.quantile(p_arr, np.linspace(0, 1, 8))
        qs[0], qs[-1] = -1e-6, 1.0 + 1e-6
        pp_l, pt_l, se_l = [], [], []
        for b_i in range(len(qs) - 1):
            m_b = (p_arr > qs[b_i]) & (p_arr <= qs[b_i + 1])
            if m_b.sum() > 0:
                p_mean, y_mean = float(p_arr[m_b].mean()), float(y_a[m_b].mean())
                pp_l.append(p_mean)
                pt_l.append(y_mean)
                se_l.append(float(np.sqrt(max(y_mean * (1.0 - y_mean), 1e-4) / m_b.sum())))
        bs = float(np.mean((p_arr - y_a) ** 2))
        bss = 1.0 - bs / bs_clim
        if mk == "o":
            ax_cal.errorbar(pp_l, pt_l, yerr=se_l, fmt=mk, markersize=5.8, color=col, linestyle=ls,
                            linewidth=2.15, elinewidth=0.95, capsize=2.6, zorder=6,
                            label=f"{nm} ($\\mathrm{{BS}}={bs:.4f}$, $\\mathrm{{BSS}}={bss:.3f}$)")
        else:
            ax_cal.plot(pp_l, pt_l, marker=mk, markersize=5.2, color=col, linestyle=ls,
                        linewidth=1.75, zorder=4, label=f"{nm} ($\\mathrm{{BS}}={bs:.4f}$)")
    ax_cal.set_xlim(0.0, lim_cal)
    ax_cal.set_ylim(0.0, lim_cal)
    ax_cal.set_xlabel("Predicted Arrival Probability $\\hat{P}(\\mathrm{Hit})$")
    ax_cal.set_ylabel("Observed Arrival Frequency")
    panel_title(ax_cal, "(b)", "Stage-1 Probability Calibration Reliability (SC25)")
    ax_cal.legend(loc="upper left", fontsize=7.85)

    ins = ax_cal.inset_axes([0.50, 0.09, 0.46, 0.27])
    style_apj_ax(ins, grid_axis="none", minor_x=False, minor_y=False)
    xg_i = np.linspace(0.0, 0.58, 200)
    kde_neg = gaussian_kde(p_a[y_a == 0], bw_method=0.22)(xg_i)
    kde_pos = gaussian_kde(p_a[y_a == 1], bw_method=0.25)(xg_i)
    kde_neg /= max(kde_neg.max(), 1e-6)
    kde_pos /= max(kde_pos.max(), 1e-6)
    ins.fill_between(xg_i, 0, kde_neg, color="#64748B", alpha=0.32, label="Non-Hit")
    ins.plot(xg_i, kde_neg, color="#475569", lw=1.2)
    ins.fill_between(xg_i, 0, kde_pos, color=PAL["joint"], alpha=0.34, label="Hit")
    ins.plot(xg_i, kde_pos, color=PAL["joint"], lw=1.4)
    ins.axvline(thr_m, color=PAL["joint_dark"], linestyle="--", linewidth=1.1)
    ins.text(thr_m + 0.015, 0.86, f"$\\theta^*={thr_m:.3f}$", fontsize=7.0, color=PAL["joint_dark"])
    ins.set_xlim(0.0, 0.58)
    ins.set_ylim(0.0, 1.12)
    ins.set_yticks([0.0, 0.5, 1.0])
    ins.set_xlabel("$\\hat{P}(\\mathrm{Hit})$", fontsize=7.6, labelpad=1.5)
    ins.set_ylabel("Norm. Density", fontsize=7.3, labelpad=2.0)
    ins.tick_params(labelsize=6.8)
    ins.legend(fontsize=6.8, frameon=False, loc="upper right")

    style_apj_ax(ax_tt)
    grid_t = np.linspace(18, 124, 100)
    ax_tt.plot(grid_t, grid_t, color=PAL["ink"], linestyle="--", linewidth=1.05, label="Ideal 1:1", zorder=2)
    ax_tt.fill_between(grid_t, grid_t - 10.0, grid_t + 10.0, color="#E2E8F0", alpha=0.55, label="$\\pm 10\\,\\mathrm{h}$ Band", zorder=1)
    cv_prim = df_cv[(df_cv["is_hit_primary_any"] == 1) & df_cv["transit_hours_arrival"].notna()].copy()
    sc24_ids = set(cat.loc[cat["sc_split"] == "trainval_sc24", "cdaw_id"])
    cv_24 = cv_prim[cv_prim["cdaw_id"].isin(sc24_ids)]
    ax_tt.scatter(cv_24["transit_hours_arrival"], cv_24["cv_transit_hours"],
                  c=PAL["c2"], s=30, alpha=0.62, edgecolors="white", linewidth=0.35, zorder=3, label=f"SC24 5-Fold CV ($n={len(cv_24)}$)")
    sc25_prim = df_sc25[(df_sc25["is_hit_primary_any"] == 1) & df_sc25["transit_hours_arrival"].notna()].copy()
    yt, yp = sc25_prim["transit_hours_arrival"].to_numpy(), sc25_prim["ens_transit_hours"].to_numpy()
    st = sc25_prim["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    ax_tt.scatter(yt[st], yp[st], c=PAL["joint"], s=46, alpha=0.92, edgecolors=PAL["ink"], linewidth=0.55, zorder=6, label=f"SC25 Isolated ($n={int(st.sum())}$)")
    ax_tt.scatter(yt[~st], yp[~st], c=PAL["amber"], marker="^", s=48, alpha=0.90, edgecolors=PAL["ink"], linewidth=0.55, zorder=5, label=f"SC25 Multi-CME ($n={int((~st).sum())}$)")

    mae_sc25_iso, r_sc25_iso = float(np.mean(np.abs(yp[st] - yt[st]))), float(np.corrcoef(yp[st], yt[st])[0, 1])
    mae_sc25_all = float(np.mean(np.abs(yp - yt)))
    bias_sc25_all = float(np.mean(yp - yt))
    st_cv = cv_prim["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    yt_cv_iso, yp_cv_iso = cv_prim.loc[st_cv, "transit_hours_arrival"].to_numpy(), cv_prim.loc[st_cv, "cv_transit_hours"].to_numpy()
    mae_cv_iso, r_cv_iso = float(np.mean(np.abs(yp_cv_iso - yt_cv_iso))), float(np.corrcoef(yp_cv_iso, yt_cv_iso)[0, 1])
    mae_cv_all = float(np.mean(np.abs(cv_prim["cv_transit_hours"] - cv_prim["transit_hours_arrival"])))
    ax_tt.text(
        0.035, 0.96,
        f"5-Fold CV Isolated ($n=115$): $\\mathrm{{MAE}} = {mae_cv_iso:.2f}\\,\\mathrm{{h}}$ ($r = {r_cv_iso:.3f}$)\n"
        f"5-Fold CV All Primary ($n=151$): $\\mathrm{{MAE}} = {mae_cv_all:.2f}\\,\\mathrm{{h}}$\n"
        f"SC25 Isolated ($n=36$): $\\mathrm{{MAE}} = {mae_sc25_iso:.2f}\\,\\mathrm{{h}}$ ($r = {r_sc25_iso:.3f}$)\n"
        f"SC25 All Primary ($n=65$): $\\mathrm{{MAE}} = {mae_sc25_all:.2f}\\,\\mathrm{{h}}$ (bias $+{bias_sc25_all:.2f}\\,\\mathrm{{h}}$)",
        transform=ax_tt.transAxes, va="top", ha="left", fontsize=7.85,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "white", "alpha": 0.94, "edgecolor": "#CBD5E1"},
    )
    ax_tt.annotate(
        "Earlier-than-SC24 arrivals\n(SC25 preconditioning)",
        xy=(46.0, 68.5), xytext=(24.0, 88.5),
        arrowprops={"arrowstyle": "->", "color": "#9A3412", "lw": 0.90, "alpha": 0.85},
        fontsize=7.3, style="italic", color="#9A3412", ha="left", va="top",
    )
    ax_tt.set_xlim(18, 124)
    ax_tt.set_ylim(18, 124)
    ax_tt.set_xlabel("Observed Transit Time $T$ (h)")
    ax_tt.set_ylabel("Predicted Transit Time $\\hat{T}$ (h)")
    panel_title(ax_tt, "(c)", "Stage-2 Observed vs. Predicted Transit Time")
    ax_tt.legend(loc="lower right", fontsize=7.9)

    style_apj_ax(ax_ecdf)
    iso_sub = cv_prim[cv_prim["is_hit_strict_single"].fillna(0).astype(int) == 1].copy()
    ae_iso = (iso_sub["cv_transit_hours"] - iso_sub["transit_hours_arrival"]).abs().to_numpy()
    ae_all = (cv_prim["cv_transit_hours"] - cv_prim["transit_hours_arrival"]).abs().to_numpy()
    det_iso = iso_sub[iso_sub["cv_prob"] >= iso_sub["val_threshold"]]
    ae_det = (det_iso["cv_transit_hours"] - det_iso["transit_hours_arrival"]).abs().to_numpy()
    t_dbm = np.array([solve_1d_dbm_hours(v) for v in iso_sub["cdaw_linear_speed_kms"].to_numpy()])
    ae_dbm = np.abs(t_dbm - iso_sub["transit_hours_arrival"].to_numpy())

    grid_x = np.linspace(0.0, 42.0, 420)
    ecdf_iso_g = np.array([np.mean(ae_iso <= gx) * 100.0 for gx in grid_x])
    ecdf_dbm_g = np.array([np.mean(ae_dbm <= gx) * 100.0 for gx in grid_x])
    ax_ecdf.fill_between(grid_x, ecdf_dbm_g, ecdf_iso_g, where=(ecdf_iso_g >= ecdf_dbm_g), color=PAL["joint"], alpha=0.09, zorder=1)
    for arr, col, ls, lw, lbl, zd in [
        (ae_det, PAL["teal"], "-", 2.2, f"Two-Stage Hits ($n={len(ae_det)}$, $\\mathrm{{MAE}}={ae_det.mean():.2f}\\,\\mathrm{{h}}$)", 7),
        (ae_iso, PAL["joint"], "-", 2.25, f"All Isolated CMEs ($n={len(ae_iso)}$, $\\mathrm{{MAE}}={ae_iso.mean():.2f}\\,\\mathrm{{h}}$)", 6),
        (ae_all, PAL["aia"], "--", 1.65, f"All Primary CMEs ($n={len(ae_all)}$, $\\mathrm{{MAE}}={ae_all.mean():.2f}\\,\\mathrm{{h}}$)", 5),
        (ae_dbm, PAL["clim"], ":", 1.85, f"Single-View 1D DBM ($n={len(ae_dbm)}$, $\\mathrm{{MAE}}={ae_dbm.mean():.2f}\\,\\mathrm{{h}}$)", 3),
    ]:
        xs = np.concatenate([[0.0], np.sort(arr), [46.0]])
        ys = np.concatenate([[0.0], np.arange(1, len(arr) + 1) / len(arr) * 100.0, [100.0]])
        ax_ecdf.step(xs, ys, where="post", color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=zd)

    lbl_offsets = {6.0: (1.0, -5.8), 12.0: (1.0, -6.5), 24.0: (1.0, -5.8)}
    for thr_h, col_m in [(6.0, "#475569"), (12.0, PAL["joint_dark"]), (24.0, "#475569")]:
        pct_iso = float(np.mean(ae_iso <= thr_h) * 100.0)
        ax_ecdf.axvline(thr_h, color=col_m, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)
        ax_ecdf.scatter([thr_h], [pct_iso], color=PAL["joint"], edgecolors=PAL["ink"], s=34, zorder=8)
        off_x, off_y = lbl_offsets[thr_h]
        extra = f" (Hits: {np.mean(ae_det <= 12.0)*100:.1f}%)" if thr_h == 12.0 else ""
        ax_ecdf.text(
            thr_h + off_x, pct_iso + off_y,
            f"$\\leq {int(thr_h)}\\,\\mathrm{{h}}$: {pct_iso:.1f}%{extra}",
            fontsize=7.7, color=PAL["ink"], fontweight="bold" if thr_h == 12.0 else "normal",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}, zorder=9,
        )
    ax_ecdf.text(18.2, 50.5, f"$-{ae_dbm.mean() - ae_iso.mean():.2f}\\,\\mathrm{{h}}$ MAE\nvs. 1D DBM",
                 fontsize=7.5, style="italic", color=PAL["joint_dark"], ha="center", va="center")
    ax_ecdf.plot(ae_iso, np.full_like(ae_iso, 1.8), "|", color=PAL["joint"], alpha=0.55, markersize=5.0, zorder=4)
    ax_ecdf.set_xlim(0.0, 42.0)
    ax_ecdf.set_ylim(0.0, 104.0)
    ax_ecdf.set_xlabel("Absolute Transit-Time Error $|\\hat{T} - T|$ (h)")
    ax_ecdf.set_ylabel("Cumulative Events Within Error (%)")
    panel_title(ax_ecdf, "(d)", "Stage-2 Cumulative Error Curves (5-Fold CV)")
    ax_ecdf.legend(loc="lower right", fontsize=7.75)

    save_apj_pair(fig, "Fig2_main_performance", out_dir)


def build_fig3(cat: pd.DataFrame, pred_dir: Path, tab_dir: Path, out_dir: Path) -> None:
    """Reproduce ApJ-styled Fig3_ablations (.png 450 DPI + .pdf)."""
    apply_apj_rcparams()
    cat_idx = cat.set_index("cdaw_id")
    df_abl = pd.read_csv(tab_dir / "Table2_controlled_ablations.csv").set_index("Model")
    ordered = [
        ("C2-Only", "c2_only", PAL["c2"]),
        ("Time-Averaged", "time_averaged", PAL["abl"]),
        ("AIA-Only", "aia_only", PAL["aia"]),
        ("Joint AIA+C2", "joint_aia_c2", PAL["joint"]),
    ]

    cv_map, sc25_map = {}, {}
    for lbl, exp_n, _ in ordered:
        db = pd.read_csv(pred_dir / f"{exp_n}_5fold_cv.csv")
        da = pd.read_csv(pred_dir / f"{exp_n}_sc25_independent.csv")
        for dx in (db, da):
            for c_need in ("is_hit_all_members", "is_hit_strict_single", "is_hit_primary_any", "transit_hours_arrival", "burst_group_id", "cv5_fold"):
                if c_need not in dx.columns and c_need in cat_idx.columns:
                    dx[c_need] = dx["cdaw_id"].map(cat_idx[c_need])
        cv_map[lbl], sc25_map[lbl] = db, da

    fig = plt.figure(figsize=(12.6, 9.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.11, wspace=0.10)
    ax_a, ax_b, ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    style_apj_ax(ax_a, grid_axis="x", minor_y=False)
    for idx, (lbl, _, col) in enumerate(ordered):
        db, da = cv_map[lbl], sc25_map[lbl]
        yv, pv, gv = db["is_hit_all_members"].astype(int).to_numpy(), db["cv_prob"].to_numpy(), db["burst_group_id"].to_numpy()
        pr_cv = float(average_precision_score(yv, pv))
        pr_se = float(df_abl.loc[lbl, "CV5_PR_SE"])
        ci_lo, ci_hi = _cluster_bootstrap_ci(yv, gv, pv, n_boot=3000, seed=42)
        pr_sc25 = float(average_precision_score(da["is_hit_all_members"], da["ens_prob"]))
        pr_sc25_sd = float(df_abl.loc[lbl, "SC25_PR_Std"])
        f_col = "fold" if "fold" in db.columns else "cv5_fold"
        fold_prs = [float(average_precision_score(db.loc[db[f_col] == fk, "is_hit_all_members"], db.loc[db[f_col] == fk, "cv_prob"]))
                    for fk in sorted(db[f_col].dropna().unique())]
        y_cv, y_sc = idx + 0.14, idx - 0.15
        ax_a.scatter(fold_prs, np.full(len(fold_prs), y_cv), color=col, alpha=0.26, s=18, edgecolors="none", zorder=2)
        ax_a.plot([ci_lo, ci_hi], [y_cv, y_cv], color=col, lw=1.1, alpha=0.85, zorder=3)
        ax_a.plot([pr_cv - pr_se, pr_cv + pr_se], [y_cv, y_cv], color=col, lw=2.8, zorder=4)
        ax_a.scatter([pr_cv], [y_cv], color=col, edgecolors=PAL["ink"], s=62 if lbl != "Joint AIA+C2" else 82, lw=0.85, zorder=6)
        ax_a.text(ci_hi + 0.010, y_cv, f"{pr_cv:.3f}" + ("*" if lbl == "Joint AIA+C2" else ""), va="center", ha="left", fontsize=8.3,
                  fontweight="bold" if lbl == "Joint AIA+C2" else "normal", color=PAL["joint_dark"] if lbl == "Joint AIA+C2" else PAL["ink"])
        ax_a.plot([pr_sc25 - pr_sc25_sd, pr_sc25 + pr_sc25_sd], [y_sc, y_sc], color=col, lw=1.35, ls="--", zorder=3)
        ax_a.scatter([pr_sc25], [y_sc], color="white", edgecolors=col, marker="D", s=46 if lbl != "Joint AIA+C2" else 60, lw=1.6, zorder=6)
        ax_a.text(pr_sc25 + pr_sc25_sd + 0.010, y_sc, f"{pr_sc25:.3f}" + ("*" if lbl == "Joint AIA+C2" else ""), va="center", ha="left", fontsize=8.1,
                  fontweight="bold" if lbl == "Joint AIA+C2" else "normal", color=PAL["joint_dark"] if lbl == "Joint AIA+C2" else PAL["muted"])
    ax_a.axvline(0.0732, color=PAL["clim"], ls=":", lw=1.05, zorder=1)
    ax_a.text(0.082, 3.45, "5-Fold Base Rate\n(0.073)", fontsize=7.2, color=PAL["muted"], va="top", ha="left")
    ax_a.text(
        0.598, 2.52,
        "$\\Delta = +0.072$ vs. AIA ($p=0.003$)\n$\\Delta = +0.245$ vs. C2 ($p<0.001$)",
        fontsize=7.3, color=PAL["joint_dark"], ha="right", va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74", "alpha": 0.94},
    )
    ax_a.set_yticks(np.arange(len(ordered)))
    ax_a.set_yticklabels([o[0] for o in ordered], fontsize=9.2)
    for tl in ax_a.get_yticklabels():
        if tl.get_text() == "Joint AIA+C2":
            tl.set_fontweight("bold")
            tl.set_color(PAL["joint_dark"])
    ax_a.set_xlim(0.04, 0.615)
    ax_a.set_ylim(-0.55, 3.60)
    ax_a.set_xlabel("Stage-1 Earth-Arrival PR-AUC")
    panel_title(ax_a, "(a)", "Stage-1 Ablations: Forest & CI Comparison")
    ax_a.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["ink"], markerfacecolor=PAL["ink"], lw=2.2, markersize=6, label="5-Fold CV ($\\pm$SE & 95% CI)"),
        Line2D([0], [0], marker="D", color=PAL["ink"], markerfacecolor="white", markeredgewidth=1.5, lw=1.2, ls="--", markersize=5.5, label="SC25 Independent ($\\pm$Seed SD)"),
    ], loc="lower right", fontsize=7.7)

    style_apj_ax(ax_b, grid_axis="x", minor_y=False)
    rng_j = np.random.default_rng(2026)
    rain_order = [("Time-Averaged", PAL["abl"]), ("C2-Only", PAL["c2"]), ("AIA-Only", PAL["aia"]), ("Joint AIA+C2", PAL["joint"])]
    xg_err = np.linspace(0.0, 44.0, 220)
    for idx, (lbl, col) in enumerate(rain_order):
        db = cv_map[lbl]
        iso_m = (db["is_hit_strict_single"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()
        prim_m = (db["is_hit_primary_any"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()
        ae_iso = (db.loc[iso_m, "cv_transit_hours"] - db.loc[iso_m, "transit_hours_arrival"]).abs().to_numpy()
        ae_prim = (db.loc[prim_m, "cv_transit_hours"] - db.loc[prim_m, "transit_hours_arrival"]).abs().to_numpy()
        dens = gaussian_kde(ae_iso, bw_method=0.28)(xg_err)
        dens = dens / max(dens.max(), 1e-6) * 0.34
        ax_b.fill_between(xg_err, idx + 0.04, idx + 0.04 + dens, color=col, alpha=0.30, zorder=2)
        ax_b.plot(xg_err, idx + 0.04 + dens, color=col, lw=1.2, zorder=3)
        q25, q50, q75 = np.percentile(ae_iso, [25, 50, 75])
        q10, q90 = np.percentile(ae_iso, [10, 90])
        ax_b.plot([q10, q25], [idx - 0.05, idx - 0.05], color=PAL["ink"], lw=0.9, zorder=4)
        ax_b.plot([q75, q90], [idx - 0.05, idx - 0.05], color=PAL["ink"], lw=0.9, zorder=4)
        ax_b.add_patch(plt.Rectangle((q25, idx - 0.12), q75 - q25, 0.14, facecolor="white", edgecolor=col, lw=1.25, zorder=4))
        ax_b.plot([q50, q50], [idx - 0.12, idx + 0.02], color=PAL["ink"], lw=1.6, zorder=5)
        ax_b.scatter(np.clip(ae_iso, 0, 43.5), idx + rng_j.uniform(-0.27, -0.15, size=len(ae_iso)), color=col, alpha=0.38, s=11, edgecolors="none", zorder=2)
        m_iso, m_prim = float(ae_iso.mean()), float(ae_prim.mean())
        ax_b.scatter([m_iso], [idx - 0.05], marker="D", s=44, color=col, edgecolors=PAL["ink"], lw=0.85, zorder=7)
        ax_b.scatter([m_prim], [idx - 0.05], marker="s", s=34, color="white", edgecolors=col, lw=1.35, zorder=6)
        ax_b.text(43.8, idx + 0.13, f"Iso: {m_iso:.2f} h" + ("*" if lbl == "Joint AIA+C2" else "") + f"  (All: {m_prim:.2f} h)",
                  va="center", ha="right", fontsize=7.8, fontweight="bold" if lbl == "Joint AIA+C2" else "normal",
                  color=PAL["joint_dark"] if lbl == "Joint AIA+C2" else PAL["ink"],
                  bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}, zorder=8)
    ax_b.set_yticks(np.arange(len(rain_order)))
    ax_b.set_yticklabels([r[0] for r in rain_order], fontsize=9.2)
    for tl in ax_b.get_yticklabels():
        if tl.get_text() == "Joint AIA+C2":
            tl.set_fontweight("bold")
            tl.set_color(PAL["joint_dark"])
    ax_b.set_xlim(0.0, 44.8)
    ax_b.set_ylim(-0.42, 3.92)
    ax_b.set_xlabel("Stage-2 Absolute Transit-Time Error $|\\hat{T} - T|$ (h)")
    panel_title(ax_b, "(b)", "Stage-2 Error Distributions (5-Fold CV, $n=115 / 151$)")
    ax_b.legend(handles=[
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PAL["joint"], markeredgecolor=PAL["ink"], markersize=5.4, label="Isolated Mean ($n=115$)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["joint"], markeredgewidth=1.3, markersize=5.0, label="All Primary ($n=151$)"),
        Line2D([0], [0], color=PAL["ink"], lw=1.6, label="Median & IQR"),
    ], loc="upper center", ncol=3, fontsize=7.15, columnspacing=0.9, handletextpad=0.4)

    style_apj_ax(ax_c, grid_axis="x", minor_y=False)
    for idx, (lbl, col) in enumerate(rain_order):
        db, da = cv_map[lbl], sc25_map[lbl]
        sb = db[(db["is_hit_strict_single"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()]
        sa = da[(da["is_hit_strict_single"].fillna(0).astype(int) == 1) & da["transit_hours_arrival"].notna()]
        r_cv = float(np.corrcoef(sb["transit_hours_arrival"], sb["cv_transit_hours"])[0, 1])
        r_sc = float(np.corrcoef(sa["transit_hours_arrival"], sa["ens_transit_hours"])[0, 1])
        bias_sc = float((sa["ens_transit_hours"] - sa["transit_hours_arrival"]).mean())
        deb_mae = float(((sa["ens_transit_hours"] - bias_sc) - sa["transit_hours_arrival"]).abs().mean())
        ax_c.plot([r_cv, r_sc], [idx, idx], color=col, lw=2.2, alpha=0.75, zorder=3)
        ax_c.scatter([r_cv], [idx], color=col, edgecolors=PAL["ink"], s=66 if lbl != "Joint AIA+C2" else 84, lw=0.85, zorder=5)
        ax_c.scatter([r_sc], [idx], color="white", edgecolors=col, marker="D", s=54 if lbl != "Joint AIA+C2" else 68, lw=1.65, zorder=6)
        lo_r, hi_r = min(r_cv, r_sc), max(r_cv, r_sc)
        if abs(r_sc - r_cv) > 0.045:
            ax_c.text(lo_r - 0.012, idx, f"{lo_r:.3f}", va="center", ha="right", fontsize=8.0, color=PAL["ink"])
            ax_c.text(hi_r + 0.012, idx, f"{hi_r:.3f}", va="center", ha="left", fontsize=8.0, color=PAL["ink"])
        else:
            ax_c.text(lo_r - 0.012, idx, f"{r_cv:.3f}", va="center", ha="right", fontsize=8.0, fontweight="bold" if lbl == "Joint AIA+C2" else "normal", color=PAL["ink"])
            ax_c.text(hi_r + 0.012, idx, f"{r_sc:.3f}", va="center", ha="left", fontsize=8.0, fontweight="bold" if lbl == "Joint AIA+C2" else "normal",
                      color=PAL["joint_dark"] if lbl == "Joint AIA+C2" else PAL["ink"])
        ax_c.text(0.858, idx, f"SC25 Debiased: {deb_mae:.2f} h", va="center", ha="right", fontsize=7.65,
                  fontweight="bold" if lbl == "Joint AIA+C2" else "normal",
                  color=PAL["joint_dark"] if lbl == "Joint AIA+C2" else PAL["muted"],
                  bbox={"boxstyle": "round,pad=0.15", "facecolor": "#F8FAFC", "edgecolor": "#E2E8F0"})
    ax_c.annotate(
        "Removing frame order collapses\ncross-cycle correlation ($0.476 \\rightarrow 0.305$)",
        xy=(0.38, 0.06), xytext=(0.245, 0.62),
        arrowprops={"arrowstyle": "->", "color": PAL["abl"], "lw": 0.95},
        fontsize=7.3, style="italic", color=PAL["abl"],
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94},
    )
    ax_c.set_yticks(np.arange(len(rain_order)))
    ax_c.set_yticklabels([r[0] for r in rain_order], fontsize=9.2)
    for tl in ax_c.get_yticklabels():
        if tl.get_text() == "Joint AIA+C2":
            tl.set_fontweight("bold")
            tl.set_color(PAL["joint_dark"])
    ax_c.set_xlim(0.22, 0.885)
    ax_c.set_ylim(-0.55, 3.55)
    ax_c.set_xlabel("Isolated Transit-Time Pearson Correlation $r$")
    panel_title(ax_c, "(c)", "Stage-2 Correlation & Cross-Cycle Stability")
    ax_c.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["ink"], markeredgecolor=PAL["ink"], markersize=6.0, label="5-Fold CV ($n=115$)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markeredgewidth=1.5, markersize=5.5, label="SC25 Independent ($n=36$)"),
    ], loc="upper left", fontsize=7.65)

    style_apj_ax(ax_d)
    pts = {}
    for lbl, _, col in ordered:
        db = cv_map[lbl]
        pr_v = float(average_precision_score(db["is_hit_all_members"], db["cv_prob"]))
        pr_se = float(df_abl.loc[lbl, "CV5_PR_SE"])
        iso_m = (db["is_hit_strict_single"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()
        mae_v = float((db.loc[iso_m, "cv_transit_hours"] - db.loc[iso_m, "transit_hours_arrival"]).abs().mean())
        mae_se = float(df_abl.loc[lbl, "CV5_TT_Strict_SE"])
        pts[lbl] = (mae_v, pr_v, mae_se, pr_se, col)
    xj, yj = pts["Joint AIA+C2"][0], pts["Joint AIA+C2"][1]
    for lbl in ("C2-Only", "AIA-Only", "Time-Averaged"):
        xi, yi, _, _, _ = pts[lbl]
        ax_d.annotate("", xy=(xj, yj), xytext=(xi, yi),
                      arrowprops={"arrowstyle": "-|>", "color": "#94A3B8", "lw": 1.15, "ls": "--", "alpha": 0.78, "shrinkA": 9, "shrinkB": 13}, zorder=2)
    off_map = {"Joint AIA+C2": ("right", (-24, 15)), "AIA-Only": ("left", (12, -16)), "C2-Only": ("left", (12, 5)), "Time-Averaged": ("left", (12, -14))}
    for lbl, (xm, ym, xse, yse, col) in pts.items():
        is_j = lbl == "Joint AIA+C2"
        ax_d.errorbar([xm], [ym], xerr=[xse], yerr=[yse], fmt="none", ecolor=col, elinewidth=1.25, capsize=3.0, alpha=0.88, zorder=4)
        ax_d.scatter([xm], [ym], s=210 if is_j else 86, c=col, marker="*" if is_j else "o", edgecolors=PAL["ink"], linewidth=0.95, zorder=7 if is_j else 5)
        ha_t, oxy = off_map[lbl]
        ax_d.annotate(f"{lbl}\n($\\mathrm{{PR\\text{{-}}AUC}}={ym:.3f}$, ${xm:.2f}\\,\\mathrm{{h}}$)", (xm, ym), xytext=oxy, textcoords="offset points",
                      ha=ha_t, fontsize=8.0, fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"],
                      bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#FDBA74" if is_j else "none", "alpha": 0.92}, zorder=8)
    ax_d.text(9.84, 0.478, "Optimal Two-Stage Corner $\\nearrow$", fontsize=7.6, style="italic", color=PAL["joint_dark"], ha="right", va="top")
    ax_d.invert_xaxis()
    ax_d.set_xlim(13.25, 9.75)
    ax_d.set_ylim(0.13, 0.495)
    ax_d.set_xlabel("5-Fold CV Isolated Transit MAE (h)  [$\\rightarrow$ Lower Error]")
    ax_d.set_ylabel("5-Fold CV Arrival PR-AUC  [$\\uparrow$ Higher Skill]")
    panel_title(ax_d, "(d)", "Two-Stage Complementarity Plane ($\\pm 1$ Fold SE)")

    save_apj_pair(fig, "Fig3_ablations", out_dir)


def build_fig4(cat: pd.DataFrame, pred_dir: Path, tab_dir: Path, out_dir: Path) -> None:
    """Reproduce ApJ-styled Fig4_physical_complementarity (.png 450 DPI + .pdf)."""
    apply_apj_rcparams()
    cat_idx = cat.set_index("cdaw_id")
    df_abl = pd.read_csv(tab_dir / "Table2_controlled_ablations.csv").set_index("Model")
    df_sub = pd.read_csv(tab_dir / "Table3_subgroups_and_windows.csv")
    sub_cv = df_sub[(df_sub["Section"] == "Subgroup_Speed_Regimes") & (df_sub["Split"] == "Full_5Fold_CV")].set_index("Model")
    ordered = [("C2-Only", "c2_only", PAL["c2"]), ("Time-Averaged", "time_averaged", PAL["abl"]), ("AIA-Only", "aia_only", PAL["aia"]), ("Joint AIA+C2", "joint_aia_c2", PAL["joint"])]

    fig = plt.figure(figsize=(12.6, 9.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.11, wspace=0.10)
    ax_a, ax_b, ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    style_apj_ax(ax_a, grid_axis="x", minor_y=False)
    base_fh, base_ph = 108.0 / 610.0, 78.0 / 1932.0
    ax_a.axvline(base_ph, color=PAL["teal"], ls=":", lw=1.05, zorder=1)
    ax_a.axvline(base_fh, color=PAL["aia"], ls="--", lw=1.05, zorder=1)
    ax_a.text(base_ph + 0.006, -0.45, "Partial\nBase (0.040)", fontsize=6.9, color=PAL["teal"], va="bottom")
    ax_a.text(base_fh + 0.008, -0.45, "Full-Halo\nBase (0.177)", fontsize=6.9, color=PAL["aia"], va="bottom")
    for idx, (lbl, exp_n, col) in enumerate(ordered):
        db = pd.read_csv(pred_dir / f"{exp_n}_5fold_cv.csv")
        if "is_full_halo" not in db.columns:
            db["is_full_halo"] = db["cdaw_id"].map(cat_idx["is_full_halo"])
        fh_m = db["is_full_halo"].fillna(0).astype(int) == 1
        pr_fh = float(average_precision_score(db.loc[fh_m, "is_hit_all_members"], db.loc[fh_m, "cv_prob"]))
        pr_ph = float(average_precision_score(db.loc[~fh_m, "is_hit_all_members"], db.loc[~fh_m, "cv_prob"]))
        ax_a.plot([pr_ph, pr_fh], [idx, idx], color=col, lw=2.1, alpha=0.72, zorder=3)
        ax_a.scatter([pr_ph], [idx], marker="s", s=54 if lbl != "Joint AIA+C2" else 68, color="white", edgecolors=col, lw=1.65, zorder=5)
        ax_a.scatter([pr_fh], [idx], marker="o", s=64 if lbl != "Joint AIA+C2" else 82, color=col, edgecolors=PAL["ink"], lw=0.85, zorder=6)
        is_j = lbl == "Joint AIA+C2"
        x_ph_lbl = pr_ph - 0.025 if is_j else pr_ph
        ax_a.text(x_ph_lbl, idx + 0.19, f"{pr_ph:.3f}" + (f" ({pr_ph/base_ph:.1f}$\\times$)" if is_j else ""),
                  va="bottom", ha="center", fontsize=7.7, fontweight="bold" if is_j else "normal",
                  color=PAL["joint_dark"] if is_j else PAL["muted"],
                  bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.94}, zorder=7)
        ax_a.text(pr_fh + 0.012, idx, f"{pr_fh:.3f}" + (f" ({pr_fh/base_fh:.1f}$\\times$)" if is_j else ""),
                  va="center", ha="left", fontsize=8.1, fontweight="bold" if is_j else "normal",
                  color=PAL["joint_dark"] if is_j else PAL["ink"])
    ax_a.set_yticks(np.arange(len(ordered)))
    ax_a.set_yticklabels([o[0] for o in ordered], fontsize=9.2)
    for tl in ax_a.get_yticklabels():
        if tl.get_text() == "Joint AIA+C2":
            tl.set_fontweight("bold")
            tl.set_color(PAL["joint_dark"])
    ax_a.set_xlim(0.0, 0.78)
    ax_a.set_ylim(-0.55, 3.55)
    ax_a.set_xlabel("5-Fold CV Stage-1 Arrival PR-AUC")
    panel_title(ax_a, "(a)", "Full-Halo ($n=610$) vs. Partial-Halo ($n=1{,}932$) Skill")
    ax_a.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["ink"], markeredgecolor=PAL["ink"], markersize=6.0, label="Full-Halo ($360^\\circ$, $n=610$)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markeredgewidth=1.5, markersize=5.5, label="Partial-Halo ($120^\\circ$–$359^\\circ$, $n=1{,}932$)"),
    ], loc="lower right", fontsize=7.6)

    style_apj_ax(ax_b, grid_axis="x", minor_y=False)
    bk_items = [("C2-Only\n(Outer Corona)", "C2-Only", PAL["c2"], 56, 23), ("AIA-Only\n(Low Corona)", "AIA-Only", PAL["aia"], 0, 4), ("Joint AIA+C2\n(Dual-Source)", "Joint AIA+C2", PAL["joint"], 1, 3)]
    y_bk = np.array([2, 1, 0])
    for yi, (_, m_key, col, cnt_cv, cnt_sc) in zip(y_bk, bk_items):
        p_cv = float(df_abl.loc[m_key, "CV5_Backside_Halo_POFD"]) * 100.0
        p_sc = float(df_abl.loc[m_key, "SC25_Backside_Halo_POFD"]) * 100.0
        is_j = m_key == "Joint AIA+C2"
        ax_b.plot([0, p_cv], [yi + 0.14, yi + 0.14], color=col, lw=2.4, zorder=3)
        ax_b.scatter([p_cv], [yi + 0.14], color=col, edgecolors=PAL["ink"], s=74 if not is_j else 88, lw=0.85, zorder=5)
        ax_b.text(p_cv + 1.45, yi + 0.14, f"{p_cv:.2f}% ({cnt_cv}/226)", va="center", ha="left", fontsize=8.1,
                  fontweight="bold" if (is_j or m_key == "C2-Only") else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])
        ax_b.plot([0, p_sc], [yi - 0.15, yi - 0.15], color=col, lw=1.6, ls="--", zorder=3)
        ax_b.scatter([p_sc], [yi - 0.15], color="white", edgecolors=col, marker="D", s=54 if not is_j else 66, lw=1.65, zorder=5)
        ax_b.text(p_sc + 1.35, yi - 0.15, f"{p_sc:.2f}% ({cnt_sc}/86)", va="center", ha="left", fontsize=7.95,
                  fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["muted"])
    ax_b.annotate("EUV disk gating suppresses\nbackside halo false alarms:\n$\\mathbf{-98.2\\%}$ (5-Fold: $56 \\rightarrow 1$)\n$\\mathbf{-87.0\\%}$ (SC25: $23 \\rightarrow 3$)",
                  xy=(0.44, 0.25), xytext=(14.8, 0.42), arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.15, "connectionstyle": "arc3,rad=0.10"},
                  fontsize=7.95, color=PAL["joint_dark"], bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF7ED", "edgecolor": PAL["joint"], "alpha": 0.95})
    ax_b.set_yticks(y_bk)
    ax_b.set_yticklabels([b[0] for b in bk_items], fontsize=9.0)
    ax_b.set_xlim(-0.8, 35.5)
    ax_b.set_ylim(-0.55, 2.55)
    ax_b.set_xlabel("Backside Full-Halo False-Alarm Rate, POFD (%)")
    panel_title(ax_b, "(b)", "Backside Full-Halo False-Alarm Suppression")
    ax_b.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["ink"], markerfacecolor=PAL["ink"], lw=2.0, markersize=6, label="5-Fold CV ($n=226$)"),
        Line2D([0], [0], marker="D", color=PAL["ink"], markerfacecolor="white", markeredgewidth=1.5, lw=1.4, ls="--", markersize=5.5, label="SC25 Independent ($n=86$)"),
    ], loc="lower right", fontsize=7.6)

    style_apj_ax(ax_c, minor_x=False)
    xc = np.array([0, 1, 2])
    n_f, n_m, n_s = int(sub_cv.loc["Joint AIA+C2", "Fast_lt50h_N"]), int(sub_cv.loc["Joint AIA+C2", "Mid_50_80h_N"]), int(sub_cv.loc["Joint AIA+C2", "Slow_gt80h_N"])
    vals_dict = {}
    for disp_l, k_m, col, ls, mk, lw, zd in [
        ("Climatology Mean", "Climatology", PAL["clim"], ":", "v", 1.5, 2),
        ("Time-Averaged", "Time-Averaged", PAL["abl"], "-.", "s", 1.7, 3),
        ("C2-Only", "C2-Only", PAL["c2"], "--", "^", 1.8, 4),
        ("AIA-Only", "AIA-Only", PAL["aia"], "-", "D", 2.0, 5),
        ("Joint AIA+C2", "Joint AIA+C2", PAL["joint"], "-", "o", 2.5, 7),
    ]:
        v_arr = np.array([float(sub_cv.loc[k_m, "Fast_lt50h_MAE"]), float(sub_cv.loc[k_m, "Mid_50_80h_MAE"]), float(sub_cv.loc[k_m, "Slow_gt80h_MAE"])])
        vals_dict[k_m] = v_arr
        ax_c.plot(xc, v_arr, color=col, linestyle=ls, marker=mk, markersize=6.8 if k_m == "Joint AIA+C2" else 5.4,
                  markeredgecolor=PAL["ink"] if k_m == "Joint AIA+C2" else col, linewidth=lw, zorder=zd, label=disp_l)
    v_aia, v_jnt = vals_dict["AIA-Only"], vals_dict["Joint AIA+C2"]
    ax_c.fill_between(xc, v_jnt, v_aia, where=(v_aia >= v_jnt), interpolate=True, color=PAL["joint"], alpha=0.14, zorder=2)
    ax_c.annotate(f"$\\mathbf{{-1.89\\,h}}$ vs. AIA\n($12.35 \\rightarrow 10.46\\,\\mathrm{{h}}$)", xy=(0.0, v_jnt[0]), xytext=(0.14, 5.2),
                  arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.05}, fontsize=7.75, color=PAL["joint_dark"],
                  bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.94})
    ax_c.annotate(f"$\\mathbf{{-2.96\\,h}}$ vs. AIA\n($21.12 \\rightarrow 18.16\\,\\mathrm{{h}}$)", xy=(2.0, v_jnt[2] - 0.35), xytext=(1.28, 9.6),
                  arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.05}, fontsize=7.75, color=PAL["joint_dark"],
                  bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.94})
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"Fast ($<50\\,\\mathrm{{h}}$)\n($n={n_f}$)", f"Moderate ($50$–$80\\,\\mathrm{{h}}$)\n($n={n_m}$)", f"Slow ($>80\\,\\mathrm{{h}}$)\n($n={n_s}$)"])
    ax_c.set_xlim(-0.22, 2.22)
    ax_c.set_ylim(4.0, 30.2)
    ax_c.set_ylabel("5-Fold CV Primary Transit MAE (h)")
    panel_title(ax_c, "(c)", "Stage-2 Speed-Regime Error Profile ($n=151$)")
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.55)

    style_apj_ax(ax_d, minor_x=False)
    seg_defs = [(0, 40, "<40"), (40, 50, "40–50"), (50, 60, "50–60"), (60, 70, "60–70"), (70, 80, "70–80"), (80, 90, "80–90"), (90, 200, ">90")]
    xb = np.arange(len(seg_defs))
    seg_curves, seg_ns = {}, []
    for m_lbl, exp_n in [("C2-Only", "c2_only"), ("AIA-Only", "aia_only"), ("Joint AIA+C2", "joint_aia_c2")]:
        db = pd.read_csv(pred_dir / f"{exp_n}_5fold_cv.csv")
        if "transit_hours_arrival" not in db.columns:
            db["transit_hours_arrival"] = db["cdaw_id"].map(cat_idx["transit_hours_arrival"])
        iso_s = db[(db["is_hit_strict_single"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()]
        yt_s, yp_s = iso_s["transit_hours_arrival"].to_numpy(), iso_s["cv_transit_hours"].to_numpy()
        maes_s = []
        for lo, hi, _ in seg_defs:
            msk = (yt_s >= lo) & (yt_s < hi)
            if m_lbl == "Joint AIA+C2":
                seg_ns.append(int(msk.sum()))
            maes_s.append(float(np.mean(np.abs(yp_s[msk] - yt_s[msk]))))
        seg_curves[m_lbl] = np.array(maes_s)

    ax_cnt = ax_d.twinx()
    ax_cnt.spines["top"].set_visible(False)
    ax_cnt.fill_between(xb, 0, seg_ns, step="mid", color="#CBD5E1", alpha=0.32, zorder=0)
    ax_cnt.step(xb, seg_ns, where="mid", color="#94A3B8", lw=0.9, alpha=0.75, zorder=1)
    for xi, nv in zip(xb, seg_ns):
        ax_cnt.text(xi, 0.9, f"$n={nv}$", ha="center", va="bottom", fontsize=7.2, color="#475569")
    ax_cnt.set_ylim(0, 65)
    ax_cnt.set_yticks([0, 10, 20, 30, 40])
    ax_cnt.set_ylabel("Event Count per 10-h Bin", color="#64748B", fontsize=8.8)
    ax_cnt.tick_params(axis="y", direction="in", colors="#64748B", labelsize=8.2)
    ax_d.set_zorder(ax_cnt.get_zorder() + 1)
    ax_d.patch.set_visible(False)

    ax_d.axhline(10.41, color=PAL["muted"], ls=":", lw=1.0, zorder=2, label="Joint Overall MAE (10.41 h)")
    ax_d.plot(xb, seg_curves["AIA-Only"], color=PAL["aia"], ls="--", marker="D", markersize=4.6, lw=1.55, zorder=4, label="AIA-Only")
    ax_d.plot(xb, seg_curves["C2-Only"], color=PAL["c2"], ls="-.", marker="^", markersize=4.8, lw=1.55, zorder=4, label="C2-Only")
    ax_d.plot(xb, seg_curves["Joint AIA+C2"], color=PAL["joint"], ls="-", marker="o", markersize=6.2, markeredgecolor=PAL["ink"], lw=2.35, zorder=6, label="Joint AIA+C2")
    dy_seg = [-1.75, -1.65, -1.75, 1.65, -2.05, -1.75, -1.85]
    for xi, mv in enumerate(seg_curves["Joint AIA+C2"]):
        dy = dy_seg[xi]
        ax_d.text(xi, mv + dy, f"{mv:.1f}", ha="center", va="bottom" if dy > 0 else "top",
                  fontsize=7.8, fontweight="bold", color=PAL["joint_dark"],
                  bbox={"boxstyle": "round,pad=0.09", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}, zorder=8)
    ax_d.text(5.82, 25.8, f"AIA: {seg_curves['AIA-Only'][-1]:.1f} h", fontsize=7.2, color=PAL["aia"], ha="right")
    ax_d.text(5.82, 23.6, f"C2: {seg_curves['C2-Only'][-1]:.1f} h", fontsize=7.2, color=PAL["c2"], ha="right")
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels([s[2] for s in seg_defs])
    ax_d.set_xlim(-0.42, 6.42)
    ax_d.set_ylim(0.0, 28.5)
    ax_d.set_xlabel("Observed Transit-Time Segment (h)")
    ax_d.set_ylabel("Isolated Segment MAE (h)")
    panel_title(ax_d, "(d)", "10-h Segment Error Comparison (Isolated, $n=115$)")
    ax_d.legend(loc="upper left", fontsize=7.55)

    save_apj_pair(fig, "Fig4_physical_complementarity", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify manuscript metrics and reproduce ApJ Figures 2-4.")
    parser.add_argument("--prefer-output", action="store_true", help="Read predictions from output/predictions/ if present.")
    parser.add_argument("--n-boot", type=int, default=3000, help="Number of burst-cluster bootstrap resamples.")
    parser.add_argument("--skip-plots", action="store_true", help="Only print verification tables without writing figures.")
    args = parser.parse_args()

    ensure_output_dirs()
    cat = _load_catalog_with_active_disk()
    pred_dir = _resolve_pred_dir(args.prefer_output)
    summarize_and_verify(cat, pred_dir, n_boot=args.n_boot)

    if not args.skip_plots:
        print("\n" + "=" * 92)
        print("4. Reproducing Publication Figures (output/figures/)")
        print("=" * 92)
        build_fig2(cat, pred_dir, FIGURES_DIR)
        build_fig3(cat, pred_dir, ARCHIVED_TABLES_DIR, FIGURES_DIR)
        build_fig4(cat, pred_dir, ARCHIVED_TABLES_DIR, FIGURES_DIR)


if __name__ == "__main__":
    main()
