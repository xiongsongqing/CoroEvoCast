# -*- coding: utf-8 -*-
"""
Reproduce manuscript metrics (Tables 1-2), paired statistical tests (p <= 0.036),
and publication Figures 2-4 directly from data/catalog.csv and results/predictions/.

Usage:
    python -m src.evaluate_and_plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.92,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.4,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 8.7,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.93,
    "legend.edgecolor": "#D5D8DC",
})

PAL = {
    "joint": "#D55E00",
    "joint_edge": "#7F2704",
    "aia": "#0072B2",
    "c2": "#56B4E9",
    "abl": "#5D6D7E",
    "amber": "#E69F00",
}

CONTROLLED_MODELS: list[tuple[str, str]] = [
    ("C2-Only", "c2_only"),
    ("AIA-Only", "aia_only"),
    ("Time-Averaged", "time_averaged"),
    ("Joint AIA+C2", "joint_aia_c2"),
]


def _despine(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, alpha=0.55, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def _panel_title(ax: plt.Axes, tag: str, text: str) -> None:
    ax.set_title(f"{tag}  {text}", loc="left", fontsize=10.2, fontweight="bold", pad=7, color="#0F172A")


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
            for col in ("transit_hours_arrival", "is_full_halo", "aia_is_active_disk", "burst_group_id", "is_storm_dst100"):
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
            f"Iso-115 Wilcoxon p={p_w_iso:.4f} | Prim-151 Wilcoxon p={p_w_prim:.4f}"
        )

    return {"cv": df_cv_sum, "sc25": df_sc25_sum}


def build_fig2(cat: pd.DataFrame, pred_dir: Path, out_dir: Path) -> None:
    """Reproduce Fig2_main_performance.png (450 DPI)."""
    df_a = pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")
    df_b = pd.read_csv(pred_dir / "joint_aia_c2_5fold_cv.csv")
    for df in (df_a, df_b):
        if "transit_hours_arrival" not in df.columns:
            df["transit_hours_arrival"] = df["cdaw_id"].map(cat.set_index("cdaw_id")["transit_hours_arrival"])

    fig = plt.figure(figsize=(12.8, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.10, wspace=0.09)
    ax_pr, ax_cal = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_tt, ax_hist = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    _despine(ax_pr)
    base_prior = float(df_a["is_hit_all_members"].mean())
    ax_pr.axhline(base_prior, color="#566573", linestyle=":", linewidth=1.05, label=f"Climatology ({base_prior:.3f})")
    pr_items = [
        ("Joint AIA+C2", "joint_aia_c2", PAL["joint"], "-", 2.5, 8),
        ("AIA-Only", "aia_only", PAL["aia"], "--", 1.8, 5),
        ("Time-Averaged", "time_averaged", PAL["abl"], "-.", 1.7, 4),
        ("C2-Only", "c2_only", PAL["c2"], ":", 1.9, 3),
    ]
    for lbl, exp_n, col, ls, lw, zd in pr_items:
        d_i = pd.read_csv(pred_dir / f"{exp_n}_sc25_independent.csv")
        yi, pi = d_i["is_hit_all_members"].to_numpy(), d_i["ens_prob"].to_numpy()
        prec, rec, _ = precision_recall_curve(yi, pi)
        ap = float(average_precision_score(yi, pi))
        ax_pr.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, zorder=zd, label=f"{lbl} ({ap:.3f})")

    thr_m = float(df_a["val_threshold"].iloc[0])
    y_a = df_a["is_hit_all_members"].to_numpy().astype(int)
    p_a = df_a["ens_prob"].to_numpy()
    pred_a = (p_a >= thr_m).astype(int)
    tp = int(((pred_a == 1) & (y_a == 1)).sum())
    fp = int(((pred_a == 1) & (y_a == 0)).sum())
    fn = int(((pred_a == 0) & (y_a == 1)).sum())
    rec_op, prec_op = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    f1_op = 2 * prec_op * rec_op / max(prec_op + rec_op, 1e-12)
    ax_pr.scatter([rec_op], [prec_op], s=68, color=PAL["joint"], edgecolors="black", linewidth=1.0, zorder=9, label=f"Alert Thr* (F1={f1_op:.3f})")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall (POD)")
    ax_pr.set_ylabel("Precision (1 - FAR)")
    _panel_title(ax_pr, "(a)", "Step-1 Precision-Recall Curves (SC25 Independent Test)")
    ax_pr.legend(loc="upper right", fontsize=8.0)

    _despine(ax_cal)
    p_raw = 1.0 / (1.0 + np.exp(-np.clip(df_a["ens_logit"].to_numpy(), -30, 30)))
    ax_cal.plot([0, 0.85], [0, 0.85], color="#2C3E50", linestyle="--", linewidth=1.15, label="Ideal 1:1")
    ax_cal.fill_between([0, 0.85], [0, 0.80], [0.05, 0.90], color="#D5DBDB", alpha=0.25)
    for p_arr, nm, col, mk in [(p_raw, "Uncalibrated", PAL["amber"], "s"), (p_a, "Joint AIA+C2 (Calibrated)", PAL["joint"], "o")]:
        pt, pp = calibration_curve(y_a, np.clip(p_arr, 0, 1), n_bins=7, strategy="quantile")
        bs = float(np.mean((p_arr - y_a) ** 2))
        ax_cal.plot(pp, pt, marker=mk, markersize=5.6, color=col, linewidth=2.05, label=f"{nm} (Brier={bs:.4f})")
    ax_cal.set_xlim(0.0, 0.86)
    ax_cal.set_ylim(0.0, 0.86)
    ax_cal.set_xlabel("Predicted Arrival Probability")
    ax_cal.set_ylabel("Observed Arrival Frequency")
    _panel_title(ax_cal, "(b)", "Step-1 Probability Calibration Reliability")
    ax_cal.legend(loc="upper left", fontsize=8.0)

    ins = ax_cal.inset_axes([0.57, 0.07, 0.39, 0.20])
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    bins_i = np.linspace(0.0, min(0.65, float(p_a.max()) + 0.03), 18)
    ins.hist(p_a[y_a == 0], bins=bins_i, density=True, alpha=0.55, color="#7F8C8D", label="Non-Hit")
    ins.hist(p_a[y_a == 1], bins=bins_i, density=True, alpha=0.68, color=PAL["joint"], label="Hit")
    ins.axvline(thr_m, color="#922B21", linestyle="--", linewidth=1.1)
    ins.set_title("Density & Thr*", fontsize=7.4, pad=2.5)
    ins.tick_params(labelsize=6.6)
    ins.legend(fontsize=6.5, frameon=False, loc="upper right")

    _despine(ax_tt)
    grid_t = np.linspace(18, 122, 100)
    ax_tt.plot(grid_t, grid_t, color="#2C3E50", linestyle="--", linewidth=1.15, label="Ideal 1:1")
    ax_tt.fill_between(grid_t, grid_t - 10.0, grid_t + 10.0, color="#D5DBDB", alpha=0.45, label="±10 h Band")

    cv_prim = df_b[(df_b["is_hit_primary_any"] == 1) & df_b["transit_hours_arrival"].notna()].copy()
    sc24_ids = set(cat.loc[cat["sc_split"] == "trainval_sc24", "cdaw_id"])
    cv_24 = cv_prim[cv_prim["cdaw_id"].isin(sc24_ids)]
    ax_tt.scatter(cv_24["transit_hours_arrival"], cv_24["cv_transit_hours"],
                  c=PAL["c2"], s=28, alpha=0.55, edgecolors="none", label=f"SC24 5-Fold CV (n={len(cv_24)})")

    sc25_prim = df_a[(df_a["is_hit_primary_any"] == 1) & df_a["transit_hours_arrival"].notna()].copy()
    yt, yp = sc25_prim["transit_hours_arrival"].to_numpy(), sc25_prim["ens_transit_hours"].to_numpy()
    st = sc25_prim["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    ax_tt.scatter(yt[st], yp[st], c=PAL["joint"], s=46, alpha=0.92, edgecolors="white", linewidth=0.5, zorder=5, label=f"SC25 Isolated (n={int(st.sum())})")
    ax_tt.scatter(yt[~st], yp[~st], c=PAL["amber"], marker="^", s=48, alpha=0.90, edgecolors="#5D4037", linewidth=0.5, zorder=5, label=f"SC25 Multi-CME (n={int((~st).sum())})")

    mae_sc25_iso, r_sc25_iso = float(np.mean(np.abs(yp[st] - yt[st]))), float(np.corrcoef(yp[st], yt[st])[0, 1])
    mae_sc25_all = float(np.mean(np.abs(yp - yt)))
    st_cv = cv_prim["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
    yt_cv_iso, yp_cv_iso = cv_prim.loc[st_cv, "transit_hours_arrival"].to_numpy(), cv_prim.loc[st_cv, "cv_transit_hours"].to_numpy()
    mae_cv_iso, r_cv_iso = float(np.mean(np.abs(yp_cv_iso - yt_cv_iso))), float(np.corrcoef(yp_cv_iso, yt_cv_iso)[0, 1])
    mae_cv_all = float(np.mean(np.abs(cv_prim["cv_transit_hours"] - cv_prim["transit_hours_arrival"])))

    ax_tt.text(
        0.03, 0.96,
        f"5-Fold CV Iso: MAE = {mae_cv_iso:.2f} h (r = {r_cv_iso:.3f})\n"
        f"5-Fold CV All: MAE = {mae_cv_all:.2f} h\n"
        f"SC25 Isolated: MAE = {mae_sc25_iso:.2f} h (r = {r_sc25_iso:.3f})\n"
        f"SC25 All Primary: MAE = {mae_sc25_all:.2f} h",
        transform=ax_tt.transAxes, va="top", ha="left", fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "#BDC3C7"},
    )
    ax_tt.set_xlim(18, 122)
    ax_tt.set_ylim(18, 122)
    ax_tt.set_xlabel("Observed Transit Time (h)")
    ax_tt.set_ylabel("Predicted Transit Time (h)")
    _panel_title(ax_tt, "(c)", "Step-2 Observed vs. Predicted Transit Time")
    ax_tt.legend(loc="lower right", fontsize=7.8)

    _despine(ax_hist, grid_axis="y")
    iso_sub = df_b[(df_b["is_hit_strict_single"].fillna(0).astype(int) == 1) & df_b["transit_hours_arrival"].notna()].copy()
    abs_err = (iso_sub["cv_transit_hours"] - iso_sub["transit_hours_arrival"]).abs().to_numpy()
    bins_h = np.arange(0.0, 44.1, 4.0)
    cnts, edges, _ = ax_hist.hist(np.clip(abs_err, 0, 43.9), bins=bins_h, color="#5DADE2", edgecolor="#1B2631", linewidth=0.8, alpha=0.85, label=f"Isolated CMEs (n={len(abs_err)})")
    ax_hist.axvline(6.0, color="#117A65", linestyle="--", linewidth=1.2, label=f"≤ 6 h ({np.mean(abs_err<=6.0)*100:.1f}%)")
    ax_hist.axvline(12.0, color=PAL["joint"], linestyle="-.", linewidth=1.35, label=f"≤ 12 h ({np.mean(abs_err<=12.0)*100:.1f}%)")

    ax_cdf = ax_hist.twinx()
    ax_cdf.spines["top"].set_visible(False)
    cdf_x = edges[1:]
    ax_cdf.plot(cdf_x - 2.0, np.array([np.mean(abs_err <= b_hi) * 100.0 for b_hi in cdf_x]), color=PAL["joint"], marker="o", markersize=4.2, linewidth=2.0)
    ax_cdf.set_ylim(0.0, 108.0)
    ax_cdf.set_ylabel("Cumulative Proportion (%)", color=PAL["joint_edge"], fontsize=9.2)
    ax_cdf.tick_params(axis="y", colors=PAL["joint_edge"], labelsize=8.3)

    e2e_iso = iso_sub[iso_sub["cv_prob"] >= iso_sub["val_threshold"]]
    e2e_mae = float((e2e_iso["cv_transit_hours"] - e2e_iso["transit_hours_arrival"]).abs().mean())
    ax_hist.text(
        0.97, 0.36,
        f"5-Fold CV Isolated (n={len(abs_err)})\n"
        f"MAE = {abs_err.mean():.2f} h | MedAE = {np.median(abs_err):.2f} h\n"
        f"RMSE = {np.sqrt(np.mean(abs_err**2)):.2f} h | ≤24 h: {np.mean(abs_err<=24.0)*100:.1f}%\n"
        f"Two-Stage Detected Hits (n={len(e2e_iso)}): {e2e_mae:.2f} h",
        transform=ax_hist.transAxes, ha="right", va="center", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.94, "edgecolor": "#BDC3C7"},
    )
    ax_hist.set_ylim(0.0, float(cnts.max()) * 1.24)
    ax_hist.set_xlim(0.0, 44.0)
    ax_hist.set_xticks(np.arange(0, 45, 4))
    ax_hist.set_xlabel("Absolute Transit-Time Error |Δt| (h)")
    ax_hist.set_ylabel("Event Count")
    ax_hist.legend(loc="upper right", bbox_to_anchor=(0.98, 0.78), fontsize=7.6)
    _panel_title(ax_hist, "(d)", "Step-2 Error Distribution (4-h Bins, 5-Fold CV)")

    out_png = out_dir / "Fig2_main_performance.png"
    fig.savefig(out_png, dpi=450, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def build_fig3(cat: pd.DataFrame, pred_dir: Path, tab_dir: Path, out_dir: Path) -> None:
    """Reproduce Fig3_ablations.png (450 DPI)."""
    cat_idx = cat.set_index("cdaw_id")
    df_abl = pd.read_csv(tab_dir / "Table2_controlled_ablations.csv").set_index("Model")
    m_lbls = [lbl for lbl, _ in CONTROLLED_MODELS]
    x = np.arange(len(CONTROLLED_MODELS))
    w = 0.34

    pr_cv, pr_sc25, r_cv_iso, r_sc25_iso = [], [], [], []
    for _, exp in CONTROLLED_MODELS:
        db = pd.read_csv(pred_dir / f"{exp}_5fold_cv.csv")
        da = pd.read_csv(pred_dir / f"{exp}_sc25_independent.csv")
        yb = cat_idx.loc[db["cdaw_id"], "is_hit_all_members"].to_numpy()
        ya = cat_idx.loc[da["cdaw_id"], "is_hit_all_members"].to_numpy()
        pr_cv.append(float(average_precision_score(yb, db["cv_prob"])))
        pr_sc25.append(float(average_precision_score(ya, da["ens_prob"])))
        sb = db[(db["is_hit_strict_single"].fillna(0).astype(int) == 1) & db["transit_hours_arrival"].notna()]
        sa = da[(da["is_hit_strict_single"].fillna(0).astype(int) == 1) & da["transit_hours_arrival"].notna()]
        r_cv_iso.append(float(np.corrcoef(sb["transit_hours_arrival"], sb["cv_transit_hours"])[0, 1]))
        r_sc25_iso.append(float(np.corrcoef(sa["transit_hours_arrival"], sa["ens_transit_hours"])[0, 1]))

    fig = plt.figure(figsize=(12.6, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.09)
    ax_a, ax_b, ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    _despine(ax_a, grid_axis="y")
    pr_cv_arr = np.array(pr_cv)
    pr_cv_se = np.array([float(df_abl.loc[m, "CV5_PR_SE"]) for m in m_lbls])
    pr_sc25_arr = np.array(pr_sc25)
    ba1 = ax_a.bar(x - w / 2, pr_cv_arr, width=w, yerr=pr_cv_se, capsize=2.8, color="#2E86C1", edgecolor="#1B2631", linewidth=0.75, label="Full 5-Fold CV (N=2,542)")
    ba2 = ax_a.bar(x + w / 2, pr_sc25_arr, width=w, color="#48C9B0", edgecolor="#1B2631", linewidth=0.75, label="SC25 Independent Test (N=1,103)")
    for i, lbl in enumerate(m_lbls):
        is_j = lbl == "Joint AIA+C2"
        if is_j:
            ba1[i].set_facecolor(PAL["joint"])
            ba2[i].set_facecolor("#F39C12")
        ax_a.text(x[i] - w / 2, pr_cv_arr[i] + pr_cv_se[i] + 0.010, f"{pr_cv_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
        ax_a.text(x[i] + w / 2, pr_sc25_arr[i] + 0.010, f"{pr_sc25_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
    ax_a.set_ylim(0.0, 0.62)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(m_lbls)
    ax_a.set_ylabel("Step-1 Arrival PR-AUC  [Higher is Better]")
    _panel_title(ax_a, "(a)", "Step-1 Ablations: Earth-Arrival PR-AUC")
    ax_a.legend(loc="upper left", fontsize=7.9)

    _despine(ax_b, grid_axis="y")
    ttp = np.array([float(df_abl.loc[m, "CV5_TT_Prim151_MAE"]) for m in m_lbls])
    ttp_se = np.array([float(df_abl.loc[m, "CV5_TT_Prim_SE"]) for m in m_lbls])
    tti = np.array([float(df_abl.loc[m, "CV5_TT_Strict115_MAE"]) for m in m_lbls])
    tti_se = np.array([float(df_abl.loc[m, "CV5_TT_Strict_SE"]) for m in m_lbls])
    bb1 = ax_b.bar(x - w / 2, ttp, width=w, yerr=ttp_se, capsize=2.8, color="#5D6D7E", edgecolor="#1B2631", linewidth=0.75, label="All Primary Hits (n=151)")
    bb2 = ax_b.bar(x + w / 2, tti, width=w, yerr=tti_se, capsize=2.8, color="#85C1E9", edgecolor="#1B2631", linewidth=0.75, label="Isolated Single-Source (n=115)")
    for i, lbl in enumerate(m_lbls):
        is_j = lbl == "Joint AIA+C2"
        if is_j:
            bb1[i].set_facecolor(PAL["joint"])
            bb2[i].set_facecolor("#F5B041")
        ax_b.text(x[i] - w / 2, ttp[i] + ttp_se[i] + 0.25, f"{ttp[i]:.2f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
        ax_b.text(x[i] + w / 2, tti[i] + tti_se[i] + 0.25, f"{tti[i]:.2f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
    ax_b.set_ylim(0.0, float((ttp + ttp_se).max()) * 1.24)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(m_lbls)
    ax_b.set_ylabel("5-Fold CV Transit MAE (h) (±Fold SE)")
    _panel_title(ax_b, "(b)", "Step-2 Ablations: Transit-Time MAE (5-Fold CV)")
    ax_b.legend(loc="upper left", fontsize=7.9)

    _despine(ax_c, grid_axis="y")
    r_cv_arr, r_sc25_arr = np.array(r_cv_iso), np.array(r_sc25_iso)
    bc1 = ax_c.bar(x - w / 2, r_cv_arr, width=w, color="#2E86C1", edgecolor="#1B2631", linewidth=0.75, label="Full 5-Fold CV Isolated (n=115)")
    bc2 = ax_c.bar(x + w / 2, r_sc25_arr, width=w, color="#48C9B0", edgecolor="#1B2631", linewidth=0.75, label="SC25 Independent Isolated (n=36)")
    for i, lbl in enumerate(m_lbls):
        is_j = lbl == "Joint AIA+C2"
        if is_j:
            bc1[i].set_facecolor(PAL["joint"])
            bc2[i].set_facecolor("#F39C12")
        ax_c.text(x[i] - w / 2, r_cv_arr[i] + 0.012, f"{r_cv_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
        ax_c.text(x[i] + w / 2, r_sc25_arr[i] + 0.012, f"{r_sc25_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
    ax_c.set_ylim(0.0, 0.82)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(m_lbls)
    ax_c.set_ylabel("Isolated Transit Pearson r  [Higher is Better]")
    _panel_title(ax_c, "(c)", "Step-2 Ablations: Isolated Transit Correlation (r)")
    ax_c.legend(loc="upper left", fontsize=7.8)

    _despine(ax_d)
    bar_cols = [PAL["c2"], PAL["aia"], PAL["abl"], PAL["joint"]]
    xo_u, yo_u = float(tti[-1]), float(pr_cv_arr[-1])
    for i in range(len(CONTROLLED_MODELS) - 1):
        ax_d.annotate("", xy=(xo_u, yo_u), xytext=(float(tti[i]), float(pr_cv_arr[i])),
                      arrowprops={"arrowstyle": "->", "color": "#94A3B8", "lw": 1.15, "ls": "--", "alpha": 0.75, "shrinkA": 7, "shrinkB": 12}, zorder=2)
    off_map = {"Joint AIA+C2": ("right", (-12, 8)), "AIA-Only": ("left", (10, -4)), "C2-Only": ("left", (10, -4)), "Time-Averaged": ("left", (10, 8))}
    for i, lbl in enumerate(m_lbls):
        is_j = lbl == "Joint AIA+C2"
        ax_d.scatter([tti[i]], [pr_cv_arr[i]], s=240 if is_j else 92, c=bar_cols[i], marker="*" if is_j else "o", edgecolors="black", linewidth=0.95, zorder=6 if is_j else 4)
        ha_t, off_xy = off_map[lbl]
        ax_d.annotate(f"{lbl} ({pr_cv_arr[i]:.3f}, {tti[i]:.2f} h)", (tti[i], pr_cv_arr[i]), xytext=off_xy, textcoords="offset points", ha=ha_t,
                      fontsize=8.2, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833",
                      bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}, zorder=7)
    ax_d.invert_xaxis()
    ax_d.set_xlim(13.20, 9.85)
    ax_d.set_ylim(0.13, 0.48)
    ax_d.set_xlabel("5-Fold CV Isolated Transit MAE (h)  [Rightward = Better]")
    ax_d.set_ylabel("5-Fold CV PR-AUC  [Upward = Better]")
    _panel_title(ax_d, "(d)", "Two-Stage Joint Ablation Gain Plane (5-Fold CV)")

    out_png = out_dir / "Fig3_ablations.png"
    fig.savefig(out_png, dpi=450, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def build_fig4(cat: pd.DataFrame, pred_dir: Path, tab_dir: Path, out_dir: Path) -> None:
    """Reproduce Fig4_physical_complementarity.png (450 DPI)."""
    df_abl = pd.read_csv(tab_dir / "Table2_controlled_ablations.csv").set_index("Model")
    df_sub = pd.read_csv(tab_dir / "Table3_subgroups_and_windows.csv")
    sub_cv = df_sub[(df_sub["Section"] == "Subgroup_Speed_Regimes") & (df_sub["Split"] == "Full_5Fold_CV")].set_index("Model")

    fig = plt.figure(figsize=(12.6, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.09)
    ax_a, ax_b, ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    _despine(ax_a, grid_axis="y")
    m_names = [m for m, _ in CONTROLLED_MODELS]
    x4, w = np.arange(len(m_names)), 0.34
    fh_prs, ph_prs, n_fh, n_ph = [], [], 610, 1932
    for _, exp_n in CONTROLLED_MODELS:
        db = pd.read_csv(pred_dir / f"{exp_n}_5fold_cv.csv")
        if "is_full_halo" not in db.columns:
            db = db.merge(cat[["cdaw_id", "is_full_halo"]], on="cdaw_id", how="left")
        fh_m = db["is_full_halo"].fillna(0).astype(int) == 1
        n_fh, n_ph = int(fh_m.sum()), int((~fh_m).sum())
        fh_prs.append(float(average_precision_score(db.loc[fh_m, "is_hit_all_members"], db.loc[fh_m, "cv_prob"])))
        ph_prs.append(float(average_precision_score(db.loc[~fh_m, "is_hit_all_members"], db.loc[~fh_m, "cv_prob"])))

    fh_arr, ph_arr = np.array(fh_prs), np.array(ph_prs)
    b1 = ax_a.bar(x4 - w / 2, fh_arr, width=w, color="#2E86C1", edgecolor="#1B2631", linewidth=0.75, label=f"Full-Halo CMEs (n={n_fh})")
    b2 = ax_a.bar(x4 + w / 2, ph_arr, width=w, color="#48C9B0", edgecolor="#1B2631", linewidth=0.75, label=f"Partial-Halo CMEs (n={n_ph})")
    for i, mn in enumerate(m_names):
        is_j = mn == "Joint AIA+C2"
        if is_j:
            b1[i].set_facecolor(PAL["joint"])
            b2[i].set_facecolor("#F39C12")
        ax_a.text(x4[i] - w / 2, fh_arr[i] + 0.011, f"{fh_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
        ax_a.text(x4[i] + w / 2, ph_arr[i] + 0.011, f"{ph_arr[i]:.3f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
    ax_a.set_ylim(0.0, 0.78)
    ax_a.set_xticks(x4)
    ax_a.set_xticklabels(m_names)
    ax_a.set_ylabel("5-Fold CV PR-AUC  [Higher is Better]")
    _panel_title(ax_a, "(a)", "Step-1 Synergy Across Full- & Partial-Halo CMEs")
    ax_a.legend(loc="upper left", fontsize=7.9)

    _despine(ax_b, grid_axis="y")
    mod_keys = [("C2-Only", "C2-Only\n(Outer Corona)"), ("AIA-Only", "AIA-Only\n(Low Corona)"), ("Joint AIA+C2", "Joint AIA+C2\n(Dual-Source)")]
    x3, w3 = np.arange(len(mod_keys)), 0.30
    bk_sc25 = np.array([float(df_abl.loc[k, "SC25_Backside_Halo_POFD"]) * 100.0 for k, _ in mod_keys])
    bk_cv = np.array([float(df_abl.loc[k, "CV5_Backside_Halo_POFD"]) * 100.0 for k, _ in mod_keys])
    bb1 = ax_b.bar(x3 - w3 / 2, bk_sc25, width=w3, color="#56B4E9", edgecolor="#1B2631", linewidth=0.8, label="SC25 Independent Test")
    bb2 = ax_b.bar(x3 + w3 / 2, bk_cv, width=w3, color="#5D6D7E", edgecolor="#1B2631", linewidth=0.8, label="Full 5-Fold CV")
    bb1[2].set_facecolor(PAL["joint"])
    bb2[2].set_facecolor("#F5B041")
    for i in range(3):
        is_j = i == 2
        ax_b.text(x3[i] - w3 / 2, bk_sc25[i] + 0.7, f"{bk_sc25[i]:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i in (0, 2) else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
        ax_b.text(x3[i] + w3 / 2, bk_cv[i] + 0.7, f"{bk_cv[i]:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i in (0, 2) else "normal", color=PAL["joint_edge"] if is_j else "#1C2833")
    red_pct = (1.0 - bk_cv[2] / bk_cv[0]) * 100.0
    ax_b.annotate(f"Adding AIA 193 Å suppresses\n5-fold backside halo POFD by {red_pct:.1f}%\n(24.8% → 0.4%)",
                  xy=(x3[2] + w3 / 2, bk_cv[2] + 2.2), xytext=(0.92, 21.5),
                  arrowprops={"arrowstyle": "->", "color": PAL["joint_edge"], "lw": 1.25},
                  fontsize=8.1, fontweight="bold", color=PAL["joint_edge"],
                  bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.94, "edgecolor": "#E59866"})
    ax_b.set_ylim(0.0, 34.0)
    ax_b.set_xticks(x3)
    ax_b.set_xticklabels([l for _, l in mod_keys], fontsize=8.8)
    ax_b.set_ylabel("Backside Full-Halo POFD (%)  [Lower is Better]")
    _panel_title(ax_b, "(b)", "Backside Full-Halo False-Alarm Suppression")
    ax_b.legend(loc="upper right", fontsize=8.0)

    _despine(ax_c, grid_axis="y")
    tier_spec = [("C2-Only", PAL["c2"]), ("AIA-Only", PAL["aia"]), ("Time-Averaged", PAL["abl"]), ("Joint AIA+C2", PAL["joint"])]
    n_f, n_m, n_s = int(sub_cv.loc["Joint AIA+C2", "Fast_lt50h_N"]), int(sub_cv.loc["Joint AIA+C2", "Mid_50_80h_N"]), int(sub_cv.loc["Joint AIA+C2", "Slow_gt80h_N"])
    xc3, wt = np.arange(3), 0.19
    for idx_m, (mk, mc) in enumerate(tier_spec):
        vals = [float(sub_cv.loc[mk, "Fast_lt50h_MAE"]), float(sub_cv.loc[mk, "Mid_50_80h_MAE"]), float(sub_cv.loc[mk, "Slow_gt80h_MAE"])]
        off = (idx_m - 1.5) * wt
        is_j = mk == "Joint AIA+C2"
        bars = ax_c.bar(xc3 + off, vals, width=wt * 0.92, color=mc, edgecolor="#1C2833" if is_j else "#566573", linewidth=1.05 if is_j else 0.65, label=mk, zorder=3)
        for br, vn in zip(bars, vals):
            if is_j or mk == "AIA-Only":
                ax_c.text(br.get_x() + br.get_width() / 2.0, vn + 0.45, f"{vn:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if is_j else "normal", color=PAL["joint_edge"] if is_j else "#0B4F75")
    ax_c.set_ylim(0.0, 29.5)
    ax_c.set_xticks(xc3)
    ax_c.set_xticklabels([f"Fast (<50 h)\n(n={n_f})", f"Mid (50–80 h)\n(n={n_m})", f"Slow (>80 h)\n(n={n_s})"])
    ax_c.set_ylabel("5-Fold CV Primary MAE (h)  [Lower is Better]")
    _panel_title(ax_c, "(c)", "Step-2 Speed-Regime Gain (All Primary, n=151)")
    ax_c.legend(loc="upper left", ncol=2, fontsize=7.8)

    _despine(ax_d, grid_axis="y")
    dfb_o = pd.read_csv(pred_dir / "joint_aia_c2_5fold_cv.csv")
    if "transit_hours_arrival" not in dfb_o.columns:
        dfb_o = dfb_o.merge(cat[["cdaw_id", "transit_hours_arrival"]], on="cdaw_id", how="left")
    iso_sub = dfb_o[(dfb_o["is_hit_strict_single"].fillna(0).astype(int) == 1) & dfb_o["transit_hours_arrival"].notna()].copy()
    yt_iso, yp_iso = iso_sub["transit_hours_arrival"].to_numpy(), iso_sub["cv_transit_hours"].to_numpy()
    overall_iso_mae = float(np.mean(np.abs(yp_iso - yt_iso)))

    seg_defs = [(0, 40, "<40"), (40, 50, "40–50"), (50, 60, "50–60"), (60, 70, "60–70"), (70, 80, "70–80"), (80, 90, "80–90"), (90, 200, ">90")]
    seg_lbls, seg_ns, seg_maes = [], [], []
    for lo, hi, sl in seg_defs:
        msk = (yt_iso >= lo) & (yt_iso < hi)
        seg_lbls.append(sl)
        seg_ns.append(int(msk.sum()))
        seg_maes.append(float(np.mean(np.abs(yp_iso[msk] - yt_iso[msk]))))

    xb = np.arange(len(seg_lbls))
    b_cnt = ax_d.bar(xb, seg_ns, width=0.56, color="#D5DBDB", edgecolor="#7F8C8D", linewidth=0.75, alpha=0.78, zorder=1, label="Isolated Event Count (Left)")
    for br, nv in zip(b_cnt, seg_ns):
        ax_d.text(br.get_x() + br.get_width() / 2.0, 0.9, f"n={nv}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334155", zorder=2)
    ax_d.set_ylim(0.0, max(seg_ns) * 1.40)
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(seg_lbls)
    ax_d.set_xlabel("Observed Transit-Time Segment (h)")
    ax_d.set_ylabel("Isolated Event Count per Segment", color="#475569")

    ax_mae = ax_d.twinx()
    ax_mae.spines["top"].set_visible(False)
    l_ref = ax_mae.axhline(overall_iso_mae, color="#64748B", linestyle="--", linewidth=1.15, zorder=3, label=f"Overall Iso MAE ({overall_iso_mae:.2f} h)")
    l_j, = ax_mae.plot(xb, seg_maes, color=PAL["joint"], linestyle="-", marker="o", markersize=6.4, linewidth=2.4, zorder=6, label="Joint AIA+C2 Segment MAE (Right)")
    for xi, mv in zip(xb, seg_maes):
        ax_mae.text(xi, mv + 1.2, f"{mv:.1f}h", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PAL["joint_edge"],
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.80}, zorder=7)
    ax_mae.set_ylim(0.0, 26.5)
    ax_mae.set_ylabel("Isolated Segment MAE (h)  [Lower is Better]", color=PAL["joint_edge"])
    ax_mae.tick_params(axis="y", colors=PAL["joint_edge"], labelsize=8.4)
    _panel_title(ax_d, "(d)", "10-h Segment Density & MAE (Isolated, n=115)")
    ax_d.legend(handles=[b_cnt, l_j, l_ref], loc="upper left", fontsize=7.7, frameon=True)

    out_png = out_dir / "Fig4_physical_complementarity.png"
    fig.savefig(out_png, dpi=450, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify manuscript metrics and reproduce Figures 2-4.")
    parser.add_argument("--prefer-output", action="store_true", help="Read predictions from output/predictions/ if present.")
    parser.add_argument("--n-boot", type=int, default=3000, help="Number of burst-cluster bootstrap resamples.")
    parser.add_argument("--skip-plots", action="store_true", help="Only print verification tables without writing PNGs.")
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
