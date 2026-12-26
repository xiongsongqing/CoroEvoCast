# -*- coding: utf-8 -*-
"""
纯五折折外物理归因 (Integrated Gradients)、外冕归因时间重心运动学检验、
0.5-4.0 h 爆发后时间窗口评测与论文主表/统计汇总脚本
(scripts/compute_cv5_attribution_and_windows.py)。

两种运行模式：
  1. --mode tables_and_stats (默认，无需 7.5 GB data/events_npz 缓存):
     - 直接从 data/catalog.csv、data/cdaw_halo_external_sources.csv、4 份 *_5fold_cv.csv、
       5 个 Joint 五折权重 (.pt) 与 oof_cv5_186pos_temporal_ig.npz 生成：
       * output/<run_id>/tables/Table1_Dataset_Summary.csv
       * output/<run_id>/tables/Table2_Ablation_Comparison.csv
       * output/<run_id>/tables/Joint_5fold_7coefficients.csv
       * output/<run_id>/attribution/oof_cv5_kinematic_correlations.json
       * (传入 --recompute-bootstrap 时) output/<run_id>/statistics/cv5_paired_bootstrap_summary.json
  2. --mode full (需本地 data/events_npz/ 或环境变量 CORO_EVENTS_NPZ_DIR):
     - 严格使用各外层测试折对应的五折权重 (.pt + _calibration.json)，在全部 186 例到地 CME 上
       执行 m_steps=20 路径积分梯度计算并核验完备性误差；
     - 在 0.5, 1.0, 1.5, 2.0, 3.0, 4.0 h 六档严格曝光截断 (zero_mask) 下逐折评测 Joint、AIA-Only 与 C2-Only；
     - 自动衔接执行 tables_and_stats 输出全部统计表与运动学相关性 JSON。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ALIGNMENT_PATH,
    EVENTS_NPZ_DIR,
    EXT_HALO_PATH,
    GRID_CENTERS_23,
    STRICT_WINDOW_MINUTES,
    RunDirectories,
    get_run_dirs,
)
from src.dataset import CMESequenceDataset, apply_strict_exposure_cutoff_batch  # noqa: E402
from src.evaluate_and_plot import CORE_FOUR_MODELS  # noqa: E402
from src.metrics import compute_regression_subset_metrics, evaluate_comprehensive_forecast  # noqa: E402
from src.trainer import load_merged_catalog, load_saved_checkpoint_and_calibrator  # noqa: E402


RIDGE_FEATURE_NAMES = [
    "C2_DBM_Scale_Proj",
    "AIA_DBM_Scale_Proj",
    "C2_Outer_Arrival",
    "AIA_Early_Disturb",
    "AIA_Mean_Dimming",
    "AIA_RDI_Amp",
    "Source_Cos_Theta",
]


def paired_cluster_bootstrap_cv5(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """按 296 个爆发簇执行配对非参数 Bootstrap 双向显著性检验。"""
    assert (df_a["cdaw_id"].to_numpy() == df_b["cdaw_id"].to_numpy()).all()
    y = df_a["is_hit_all_members"].astype(int).to_numpy()
    pa = df_a["cv_prob"].to_numpy(dtype=np.float64)
    pb = df_b["cv_prob"].to_numpy(dtype=np.float64)
    ta_thr = df_a["val_threshold"].to_numpy(dtype=np.float64)
    tb_thr = df_b["val_threshold"].to_numpy(dtype=np.float64)
    pred_a = (pa >= ta_thr).astype(int)
    pred_b = (pb >= tb_thr).astype(int)

    iso_m = (df_a["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & df_a["transit_hours_arrival"].notna().to_numpy()
    prim_m = (df_a["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & df_a["transit_hours_arrival"].notna().to_numpy()
    t_true = pd.to_numeric(df_a["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    ea_abs = np.abs(df_a["cv_transit_hours"].to_numpy(dtype=np.float64) - t_true)
    eb_abs = np.abs(df_b["cv_transit_hours"].to_numpy(dtype=np.float64) - t_true)

    grps = df_a["burst_group_id"].to_numpy()
    ug = np.unique(grps)
    g_idx = [np.where(grps == g)[0] for g in ug]
    rng = np.random.default_rng(seed)

    ap_a_l, d_ap_l, d_bs_l, d_tss_l, d_iso_l, d_prim_l = [], [], [], [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        ii = np.concatenate([g_idx[q] for q in pick])
        yy = y[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        ap_a = float(average_precision_score(yy, pa[ii]))
        ap_b = float(average_precision_score(yy, pb[ii]))
        ap_a_l.append(ap_a)
        d_ap_l.append(ap_a - ap_b)
        d_bs_l.append(float(brier_score_loss(yy, pb[ii]) - brier_score_loss(yy, pa[ii])))

        pos_m = yy == 1
        neg_m = yy == 0
        tss_a = float(pred_a[ii][pos_m].mean() - pred_a[ii][neg_m].mean())
        tss_b = float(pred_b[ii][pos_m].mean() - pred_b[ii][neg_m].mean())
        d_tss_l.append(tss_a - tss_b)

        ii_iso = ii[iso_m[ii]]
        if len(ii_iso) > 0:
            d_iso_l.append(float(np.mean(eb_abs[ii_iso]) - np.mean(ea_abs[ii_iso])))
        ii_prim = ii[prim_m[ii]]
        if len(ii_prim) > 0:
            d_prim_l.append(float(np.mean(eb_abs[ii_prim]) - np.mean(ea_abs[ii_prim])))

    def _p2(arr_vals: list[float]) -> float:
        a = np.asarray(arr_vals, dtype=np.float64)
        return float(min(1.0, 2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0))))

    ap_a_arr = np.asarray(ap_a_l, dtype=np.float64)
    d_ap_arr = np.asarray(d_ap_l, dtype=np.float64)
    d_bs_arr = np.asarray(d_bs_l, dtype=np.float64)
    d_tss_arr = np.asarray(d_tss_l, dtype=np.float64)
    d_iso_arr = np.asarray(d_iso_l, dtype=np.float64)
    d_prim_arr = np.asarray(d_prim_l, dtype=np.float64)

    w_iso_p = float(wilcoxon(eb_abs[iso_m] - ea_abs[iso_m]).pvalue)
    w_prim_p = float(wilcoxon(eb_abs[prim_m] - ea_abs[prim_m]).pvalue)

    return {
        "a_pr_auc_ci_low": float(np.percentile(ap_a_arr, 2.5)),
        "a_pr_auc_ci_high": float(np.percentile(ap_a_arr, 97.5)),
        "delta_pr_auc_mean": float(d_ap_arr.mean()),
        "delta_pr_auc_ci_low": float(np.percentile(d_ap_arr, 2.5)),
        "delta_pr_auc_ci_high": float(np.percentile(d_ap_arr, 97.5)),
        "p_twosided_cluster_pr_auc": _p2(d_ap_l),
        "brier_gain_mean": float(d_bs_arr.mean()),
        "brier_gain_ci_low": float(np.percentile(d_bs_arr, 2.5)),
        "brier_gain_ci_high": float(np.percentile(d_bs_arr, 97.5)),
        "p_twosided_cluster_brier": _p2(d_bs_l),
        "delta_tss_mean": float(d_tss_arr.mean()),
        "delta_tss_ci_low": float(np.percentile(d_tss_arr, 2.5)),
        "delta_tss_ci_high": float(np.percentile(d_tss_arr, 97.5)),
        "p_twosided_cluster_tss": _p2(d_tss_l),
        "iso_mae_reduction_mean": float(d_iso_arr.mean()),
        "iso_mae_reduction_ci_low": float(np.percentile(d_iso_arr, 2.5)),
        "iso_mae_reduction_ci_high": float(np.percentile(d_iso_arr, 97.5)),
        "p_twosided_cluster_iso_mae": _p2(d_iso_l),
        "p_twosided_wilcoxon_iso_mae": w_iso_p,
        "prim_mae_reduction_mean": float(d_prim_arr.mean()),
        "prim_mae_reduction_ci_low": float(np.percentile(d_prim_arr, 2.5)),
        "prim_mae_reduction_ci_high": float(np.percentile(d_prim_arr, 97.5)),
        "p_twosided_cluster_prim_mae": _p2(d_prim_l),
        "p_twosided_wilcoxon_prim_mae": w_prim_p,
    }


def extract_5fold_ridge_coefficients(rd: RunDirectories) -> pd.DataFrame:
    """从 5 个正式五折 Joint 权重实时提取 7 维标准化传播时间岭回归权重。"""
    rows = []
    for k in range(5):
        cp = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{k}.pt"
        cal_p = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{k}_calibration.json"
        m, _, _, _, _ = load_saved_checkpoint_and_calibrator(cp, cal_p, torch.device("cpu"))
        assert m.transit_head is not None
        w = m.transit_head.reg_linear.weight.detach().cpu().numpy().ravel()
        b = float(m.transit_head.reg_linear.bias.detach().cpu().numpy().ravel()[0])
        row = {"fold": k, "checkpoint": cp.name, "intercept_b": b}
        for name, val in zip(RIDGE_FEATURE_NAMES, w):
            row[name] = float(val)
        rows.append(row)
    df_c = pd.DataFrame(rows)
    df_c.to_csv(rd.tables / "Joint_5fold_7coefficients.csv", index=False, encoding="utf-8")
    return df_c


def build_paper_tables_1_and_2(full_cat: pd.DataFrame, rd: RunDirectories) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成与定稿论文 100% 对应的 Table 1 (数据集统计) 与 Table 2 (四组五折消融对比)。"""
    ext = pd.read_csv(EXT_HALO_PATH)
    align = pd.read_csv(ALIGNMENT_PATH).merge(full_cat[["cdaw_id", "is_full_halo"]], on="cdaw_id", how="left")

    def _subset_stats(sub: pd.DataFrame, al_sub: pd.DataFrame, is_total: bool = False) -> dict:
        pos = sub[sub["is_hit_all_members"] == 1]
        prim = sub[sub["is_hit_primary_any"] == 1]
        iso = sub[sub["is_hit_strict_single"] == 1]
        mul = sub[(sub["is_hit_primary_any"] == 1) & (sub["is_hit_strict_single"] == 0)]
        t_prim = pd.to_numeric(prim["transit_hours_arrival"], errors="coerce").dropna()
        t_iso = pd.to_numeric(iso["transit_hours_arrival"], errors="coerce").dropna()
        v_prim = pd.to_numeric(prim["cdaw_linear_speed_kms"], errors="coerce").dropna()
        st_m = pos[pd.to_numeric(pos["dst_nt"], errors="coerce") <= -100.0]
        rc_u: set[str] = set()
        for s in st_m["rc_event_ids"].dropna().astype(str):
            for p in s.split(";"):
                if p.strip():
                    rc_u.add(p.strip())
        c2_cov = 100.0 * float(al_sub["c2_valid"].mean())
        aia_cov = 100.0 * float(al_sub["aia_valid"].mean())
        return {
            "n_cme": f"{len(sub):,}",
            "pos": f"{len(pos)} ({100.0 * len(pos) / len(sub):.2f}%)" if is_total else f"{len(pos)} ({100.0 * len(pos) / len(sub):.1f}%)",
            "prim": f"{len(prim)} ({len(iso)} / {len(mul)})",
            "t_prim": f"{t_prim.mean():.1f} ± {t_prim.std(ddof=1):.1f} ({t_prim.median():.1f})",
            "t_iso": f"{t_iso.mean():.2f} ± {t_iso.std(ddof=1):.2f}",
            "v_prim": f"{v_prim.mean():.1f} ± {v_prim.std(ddof=1):.1f}",
            "storms": f"{len(st_m)} / {len(rc_u)}",
            "cov": f"{c2_cov:.1f}% / {aia_cov:.1f}%",
        }

    fh = full_cat[full_cat["is_full_halo"] == 1]
    ph = full_cat[full_cat["is_full_halo"] == 0]
    s_fh = _subset_stats(fh, align[align["is_full_halo"] == 1], is_total=False)
    s_ph = _subset_stats(ph, align[align["is_full_halo"] == 0], is_total=False)
    s_tot = _subset_stats(full_cat, align, is_total=True)

    ext_neg = ext[ext["is_hit_all_members"] == 0]
    n_bs_strict = int((ext_neg["external_source_category"] == "strict_backside").sum())
    n_bs_90b = int(ext_neg["is_backside_or_90b_ext"].sum())

    t1_rows = [
        ("Wide-angle CMEs", s_fh["n_cme"], s_ph["n_cme"], s_tot["n_cme"]),
        ("CDAW strict backside halos (incl. 90b)", f"{n_bs_strict} ({n_bs_90b})", "--", f"{n_bs_strict} ({n_bs_90b})"),
        ("Earth-arriving member CMEs (base rate)", s_fh["pos"], s_ph["pos"], s_tot["pos"]),
        ("Primary arriving events (isolated / multi)", s_fh["prim"], s_ph["prim"], s_tot["prim"]),
        ("Primary transit time mean ± SD (median, h)", s_fh["t_prim"], s_ph["t_prim"], s_tot["t_prim"]),
        ("Isolated transit time mean ± SD (h)", s_fh["t_iso"], s_ph["t_iso"], s_tot["t_iso"]),
        ("Primary linear initial speed (km s^-1)", s_fh["v_prim"], s_ph["v_prim"], s_tot["v_prim"]),
        ("Intense storms (Dst <= -100 nT, member / unique)", s_fh["storms"], s_ph["storms"], s_tot["storms"]),
        ("Valid frame coverage (C2 / AIA)", s_fh["cov"], s_ph["cov"], s_tot["cov"]),
    ]
    df_t1 = pd.DataFrame(t1_rows, columns=["Dataset_Statistic", "Full_Halo_360", "Partial_Halo_120_359", "Total_Dataset"])
    df_t1.to_csv(rd.tables / "Table1_Dataset_Summary.csv", index=False, encoding="utf-8")

    # Table 2: Four ablation configurations (5 core metrics)
    cat_idx = full_cat.set_index("cdaw_id")
    bs_ids = set(ext_neg.loc[ext_neg["external_source_category"] == "strict_backside", "cdaw_id"])
    t2_rows = []
    for lbl, exp_n in [
        ("C2-Only", "c2_only"),
        ("AIA-Only", "aia_only"),
        ("Time-Averaged", "time_averaged"),
        ("Joint AIA+C2", "joint_aia_c2"),
    ]:
        dfp = pd.read_csv(rd.predictions / f"{exp_n}_5fold_cv.csv")
        for col in full_cat.columns:
            if col not in dfp.columns and col != "cdaw_id":
                dfp[col] = dfp["cdaw_id"].map(cat_idx[col])
        y = dfp["is_hit_all_members"].astype(int).to_numpy()
        p = dfp["cv_prob"].to_numpy(dtype=np.float64)
        roc = float(roc_auc_score(y, p))
        pr = float(average_precision_score(y, p))
        bs = float(brier_score_loss(y, p))
        bs_clim = float(np.mean((y.mean() - y) ** 2))
        bss = 1.0 - bs / bs_clim

        bs_sub = dfp[dfp["cdaw_id"].isin(bs_ids)]
        bs_fp = int(bs_sub["cv_pred"].sum())
        bs_n = len(bs_sub)

        iso = dfp[(dfp["is_hit_primary_any"] == 1) & (dfp["is_hit_strict_single"] == 1)]
        prim = dfp[dfp["is_hit_primary_any"] == 1]
        mae_iso = float(np.mean(np.abs(iso["cv_transit_hours"] - iso["transit_hours_arrival"])))
        mae_prim = float(np.mean(np.abs(prim["cv_transit_hours"] - prim["transit_hours_arrival"])))

        t2_rows.append({
            "Configuration": lbl,
            "ROC_AUC": round(roc, 3),
            "PR_AUC": round(pr, 3),
            "Brier": round(bs, 4),
            "BSS": round(bss, 3),
            "Backside_Halo_FA_Pct": round(100.0 * bs_fp / bs_n, 1),
            "Backside_Halo_FA_Count": f"{bs_fp}/{bs_n}",
            "Isolated_MAE_h": round(mae_iso, 2),
            "Primary_MAE_h": round(mae_prim, 2),
        })
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(rd.tables / "Table2_Ablation_Comparison.csv", index=False, encoding="utf-8")
    return df_t1, df_t2


def compute_kinematic_attribution_correlations(full_cat: pd.DataFrame, rd: RunDirectories) -> dict:
    """基于 186 例折外时间归因 NPZ 检验外冕归因时间重心 t_C2^IG 与独立 CDAW 物理参数的关系。"""
    npz_path = rd.attribution / "oof_cv5_186pos_temporal_ig.npz"
    with np.load(npz_path, allow_pickle=True) as z:
        cdaw_ids = z["cdaw_ids"]
        s2_c2_full = z["s2_step_abs_c2"].astype(np.float64)
        s2_aia_full = z["s2_step_abs_aia"].astype(np.float64)

    df = pd.DataFrame({"cdaw_id": cdaw_ids}).merge(full_cat, on="cdaw_id", how="left")
    t_arr = np.asarray(GRID_CENTERS_23, dtype=np.float64)
    post_m = t_arr >= 0.0
    s2_c2_post = s2_c2_full[:, post_m]
    t_c2_centroid = (s2_c2_post * t_arr[post_m]).sum(axis=1) / np.maximum(s2_c2_post.sum(axis=1), 1e-12)
    c2_share = s2_c2_full.sum(axis=1) / np.maximum(s2_c2_full.sum(axis=1) + s2_aia_full.sum(axis=1), 1e-12)

    v0 = pd.to_numeric(df["cdaw_linear_speed_kms"], errors="coerce")
    tt = pd.to_numeric(df["transit_hours_arrival"], errors="coerce")
    wd = pd.to_numeric(df["width_deg"], errors="coerce")
    dst = pd.to_numeric(df["dst_nt"], errors="coerce")

    r_v0 = spearmanr(t_c2_centroid[v0.notna()], v0[v0.notna()])
    r_tt = spearmanr(t_c2_centroid[tt.notna()], tt[tt.notna()])
    r_wd = spearmanr(t_c2_centroid[wd.notna()], wd[wd.notna()])
    r_dst = spearmanr(c2_share[dst.notna()], dst[dst.notna()])

    fast_c = t_c2_centroid[tt < 50.0]
    slow_c = t_c2_centroid[tt > 80.0]
    u_fs = mannwhitneyu(fast_c, slow_c, alternative="two-sided")

    fh_c = t_c2_centroid[df["is_full_halo"] == 1]
    ph_c = t_c2_centroid[df["is_full_halo"] == 0]
    u_hp = mannwhitneyu(fh_c, ph_c, alternative="two-sided")

    payload = {
        "n_arriving_events": int(len(df)),
        "centroid_vs_cdaw_V0": {"spearman_rho": round(float(r_v0.statistic), 4), "p_value": float(r_v0.pvalue)},
        "centroid_vs_transit_T": {"spearman_rho": round(float(r_tt.statistic), 4), "p_value": float(r_tt.pvalue)},
        "centroid_vs_angular_width": {"spearman_rho": round(float(r_wd.statistic), 4), "p_value": float(r_wd.pvalue)},
        "fast_lt50h_vs_slow_gt80h": {
            "n_fast": int(len(fast_c)),
            "fast_median_min": round(float(np.median(fast_c)), 2),
            "n_slow": int(len(slow_c)),
            "slow_median_min": round(float(np.median(slow_c)), 2),
            "shift_min": round(float(np.median(slow_c) - np.median(fast_c)), 2),
            "mannwhitneyu_p_twosided": float(u_fs.pvalue),
        },
        "full_halo_vs_partial_halo": {
            "n_full_halo": int(len(fh_c)),
            "full_halo_median_min": round(float(np.median(fh_c)), 2),
            "n_partial_halo": int(len(ph_c)),
            "partial_halo_median_min": round(float(np.median(ph_c)), 2),
            "shift_min": round(float(np.median(ph_c) - np.median(fh_c)), 2),
            "mannwhitneyu_p_twosided": float(u_hp.pvalue),
        },
        "c2_share_vs_min_Dst": {"spearman_rho": round(float(r_dst.statistic), 4), "p_value": float(r_dst.pvalue)},
    }
    (rd.attribution / "oof_cv5_kinematic_correlations.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def run_oof_cv5_temporal_ig(
    full_cat: pd.DataFrame,
    rd: RunDirectories,
    device: torch.device,
    m_steps: int = 20,
    batch_size: int = 16,
) -> tuple[pd.DataFrame, dict]:
    """使用五折各自外层测试折对应的 Joint 权重，在全部 186 例阳性上计算折外 20 步时间 IG 与完备性审计。"""
    pos_df = full_cat[full_cat["is_hit_all_members"].astype(int) == 1].copy().reset_index(drop=True)
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    all_ids, all_folds = [], []
    s1_sig_all, s1_fd_all, s2_sig_all, s2_fd_all = [], [], [], []
    s1_aia_all, s1_c2_all, s2_aia_all, s2_c2_all = [], [], [], []

    fold_s1_aia, fold_s1_c2, fold_s2_c2, fold_s2_aia = [], [], [], []

    for fk in range(5):
        sub_pos = pos_df[pos_df["cv5_fold"] == fk].copy().reset_index(drop=True)
        cp = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{fk}.pt"
        cal_p = rd.checkpoints / "joint_aia_c2" / f"joint_aia_c2_cv5_fold{fk}_calibration.json"
        model, _, _, sp_st, wd_st = load_saved_checkpoint_and_calibrator(cp, cal_p, device)
        model.eval()
        assert model.transit_head is not None

        ds = CMESequenceDataset(df=sub_pos, is_train=False, speed_mean_std=sp_st, width_mean_std=wd_st, preload_in_ram=False)
        n_sub = len(sub_pos)
        s1_c2_num = np.zeros(23, dtype=np.float64)
        s1_aia_num = np.zeros(23, dtype=np.float64)
        s2_c2_num = np.zeros(23, dtype=np.float64)
        s2_aia_num = np.zeros(23, dtype=np.float64)
        c2_cnt = np.zeros(23, dtype=np.float64)
        aia_cnt = np.zeros(23, dtype=np.float64)

        for b0 in range(0, n_sub, batch_size):
            b1 = min(n_sub, b0 + batch_size)
            c2_b = torch.stack([ds[i]["c2_seq"] for i in range(b0, b1)], dim=0).to(device=device, dtype=torch.float32)
            cm_b = torch.stack([ds[i]["c2_mask"] for i in range(b0, b1)], dim=0).to(device=device, dtype=torch.float32)
            aia_b = torch.stack([ds[i]["aia_seq"] for i in range(b0, b1)], dim=0).to(device=device, dtype=torch.float32)
            am_b = torch.stack([ds[i]["aia_mask"] for i in range(b0, b1)], dim=0).to(device=device, dtype=torch.float32)
            has_aia_b = (am_b.sum(dim=1) > 0.5).float()

            with torch.no_grad():
                c2_z, aia_z = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
                zc1, za1 = model.encode_c2(c2_b, cm_b), model.encode_aia(aia_b, am_b)
                zc0, za0 = model.encode_c2(c2_z, cm_b), model.encode_aia(aia_z, am_b)
                fd1 = (model.classify_from_latents(zc1, za1, cm_b, am_b, c2_seq=c2_b)
                       - model.classify_from_latents(zc0, za0, cm_b, am_b, c2_seq=c2_z)).cpu().numpy()
                fd2 = (model.transit_head.predict_log_transit_from_latents_only(zc1, za1, has_aia=has_aia_b)
                       - model.transit_head.predict_log_transit_from_latents_only(zc0, za0, has_aia=has_aia_b)).cpu().numpy()

            gc1_acc, ga1_acc = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
            gc2_acc, ga2_acc = torch.zeros_like(c2_b), torch.zeros_like(aia_b)
            for alpha in alphas:
                c2_in = (c2_b * alpha).detach().requires_grad_(True)
                aia_in = (aia_b * alpha).detach().requires_grad_(True)
                z_c2, z_aia = model.encode_c2(c2_in, cm_b), model.encode_aia(aia_in, am_b)
                l1 = model.classify_from_latents(z_c2, z_aia, cm_b, am_b, c2_seq=c2_in)
                gc1, ga1 = torch.autograd.grad(l1.sum(), (c2_in, aia_in), retain_graph=True)
                gc1_acc += gc1.detach()
                ga1_acc += ga1.detach()
                l2 = model.transit_head.predict_log_transit_from_latents_only(z_c2, z_aia, has_aia=has_aia_b)
                gc2, ga2 = torch.autograd.grad(l2.sum(), (c2_in, aia_in))
                gc2_acc += gc2.detach()
                ga2_acc += ga2.detach()

            ig1_c2, ig1_aia = c2_b * gc1_acc / float(m_steps), aia_b * ga1_acc / float(m_steps)
            ig2_c2, ig2_aia = c2_b * gc2_acc / float(m_steps), aia_b * ga2_acc / float(m_steps)
            cm_v, am_v = (cm_b > 0.5).float(), (am_b > 0.5).float()

            all_ids.extend(sub_pos["cdaw_id"].iloc[b0:b1].astype(str).tolist())
            all_folds.extend([fk] * (b1 - b0))
            s1_sig_all.append((ig1_c2.sum(dim=(1, 2, 3, 4)) + ig1_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy())
            s1_fd_all.append(fd1)
            s2_sig_all.append((ig2_c2.sum(dim=(1, 2, 3, 4)) + ig2_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy())
            s2_fd_all.append(fd2)

            st1c = (ig1_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            st1a = (ig1_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()
            st2c = (ig2_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            st2a = (ig2_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()
            s1_c2_all.append(st1c); s1_aia_all.append(st1a)
            s2_c2_all.append(st2c); s2_aia_all.append(st2a)

            s1_c2_num += st1c.sum(axis=0); s1_aia_num += st1a.sum(axis=0)
            s2_c2_num += st2c.sum(axis=0); s2_aia_num += st2a.sum(axis=0)
            c2_cnt += cm_v.sum(dim=0).cpu().numpy(); aia_cnt += am_v.sum(dim=0).cpu().numpy()

        c2_d, aia_d = np.maximum(c2_cnt, 1.0), np.maximum(aia_cnt, 1.0)
        r1c, r1a = s1_c2_num / c2_d, s1_aia_num / aia_d
        r2c, r2a = s2_c2_num / c2_d, s2_aia_num / aia_d
        t1, t2 = max(float(r1c.sum() + r1a.sum()), 1e-8), max(float(r2c.sum() + r2a.sum()), 1e-8)
        fold_s1_aia.append(r1a / t1 * 100.0); fold_s1_c2.append(r1c / t1 * 100.0)
        fold_s2_c2.append(r2c / t2 * 100.0); fold_s2_aia.append(r2a / t2 * 100.0)

    s1a_m, s1c_m = np.stack(fold_s1_aia, 0), np.stack(fold_s1_c2, 0)
    s2c_m, s2a_m = np.stack(fold_s2_c2, 0), np.stack(fold_s2_aia, 0)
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
    df_ig.to_csv(rd.tables / "oof_cv5_temporal_ig_23steps.csv", index=False, encoding="utf-8")

    s1_sig = np.concatenate(s1_sig_all).astype(np.float32)
    s1_fd = np.concatenate(s1_fd_all).astype(np.float32)
    s2_sig = np.concatenate(s2_sig_all).astype(np.float32)
    s2_fd = np.concatenate(s2_fd_all).astype(np.float32)
    np.savez_compressed(
        rd.attribution / "oof_cv5_186pos_temporal_ig.npz",
        cdaw_ids=np.array(all_ids),
        test_folds=np.array(all_folds, dtype=np.int32),
        s1_signed_sum=s1_sig,
        s1_fdiff=s1_fd,
        s2_signed_sum=s2_sig,
        s2_fdiff=s2_fd,
        s1_step_abs_aia=np.concatenate(s1_aia_all, axis=0).astype(np.float32),
        s1_step_abs_c2=np.concatenate(s1_c2_all, axis=0).astype(np.float32),
        s2_step_abs_aia=np.concatenate(s2_aia_all, axis=0).astype(np.float32),
        s2_step_abs_c2=np.concatenate(s2_c2_all, axis=0).astype(np.float32),
    )

    r1_abs = np.abs(s1_sig - s1_fd)
    r2_abs = np.abs(s2_sig - s2_fd)
    m1_nt = np.abs(s1_fd) >= 0.10
    m2_nt = np.abs(s2_fd) >= 0.05
    pk_i = int(np.argmax(df_ig["Step2_Dual_C2_Pct"].to_numpy()))
    s2_c2_tot = float(df_ig["Step2_Dual_C2_Pct"].sum())
    audit = {
        "protocol": "Out-of-Fold Full-Cycle 5-Fold CV (each positive attributed strictly by its outer test-fold checkpoint)",
        "n_positive_events": int(len(all_ids)),
        "n_folds_verified": 5,
        "m_integration_steps": int(m_steps),
        "baseline": "zero_quiet_corona_tensor (X' = 0)",
        "stage1_aia_share_pct": round(float(df_ig["Step1_Global_AIA_Pct"].sum()), 2),
        "stage1_c2_share_pct": round(float(df_ig["Step1_Global_C2_Pct"].sum()), 2),
        "stage2_c2_share_pct": round(s2_c2_tot, 2),
        "stage2_aia_share_pct": round(float(df_ig["Step2_Dual_AIA_Pct"].sum()), 2),
        "stage2_c2_peak_minutes_from_t0": int(GRID_CENTERS_23[pk_i]),
        "stage2_c2_peak_dual_pct": round(float(df_ig["Step2_Dual_C2_Pct"].iloc[pk_i]), 2),
        "stage2_c2_peak_self_pct": round(100.0 * float(df_ig["Step2_Dual_C2_Pct"].iloc[pk_i]) / max(s2_c2_tot, 1e-8), 2),
        "completeness_stage1_median_abs_residual": round(float(np.median(r1_abs)), 5),
        "completeness_stage1_median_rel_err_pct": round(float(np.median(r1_abs[m1_nt] / np.abs(s1_fd[m1_nt])) * 100.0), 3),
        "completeness_stage2_median_abs_residual": round(float(np.median(r2_abs)), 5),
        "completeness_stage2_median_rel_err_pct": round(float(np.median(r2_abs[m2_nt] / np.abs(s2_fd[m2_nt])) * 100.0), 3),
    }
    (rd.attribution / "oof_cv5_ig_completeness_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df_ig, audit


def run_oof_cv5_strict_windows(
    full_cat: pd.DataFrame,
    rd: RunDirectories,
    device: torch.device,
    pad_mode: str = "zero_mask",
    n_boot: int = 5000,
) -> pd.DataFrame:
    """在 0.5-4.0 h 六档严格曝光截止窗口下，对 Joint、AIA-Only、C2-Only 逐折折外推理并配对检验。"""
    exp_list = ("joint_aia_c2", "aia_only", "c2_only")
    models_by_exp: dict[str, dict[int, tuple]] = {e: {} for e in exp_list}
    for e in exp_list:
        for fk in range(5):
            cp = rd.checkpoints / e / f"{e}_cv5_fold{fk}.pt"
            cal_p = rd.checkpoints / e / f"{e}_cv5_fold{fk}_calibration.json"
            models_by_exp[e][fk] = load_saved_checkpoint_and_calibrator(cp, cal_p, device)

    ds_all = CMESequenceDataset(
        df=full_cat,
        is_train=False,
        speed_mean_std=models_by_exp["joint_aia_c2"][0][3],
        width_mean_std=models_by_exp["joint_aia_c2"][0][4],
        preload_in_ram=False,
    )
    n_tot = len(full_cat)
    folds = full_cat["cv5_fold"].astype(int).to_numpy()
    y_all = full_cat["is_hit_all_members"].astype(int).to_numpy()
    grps = full_cat["burst_group_id"].to_numpy()

    rows = []
    for cutoff in STRICT_WINDOW_MINUTES:
        probs = {e: np.zeros(n_tot, dtype=np.float64) for e in exp_list}
        trans = {e: np.zeros(n_tot, dtype=np.float64) for e in exp_list}
        has_c2 = np.zeros(n_tot, dtype=bool)
        has_aia = np.zeros(n_tot, dtype=bool)

        for fk in range(5):
            idx_f = np.where(folds == fk)[0]
            for b0 in range(0, len(idx_f), 32):
                b_ids = idx_f[b0 : b0 + 32]
                c2_b = torch.stack([ds_all[int(i)]["c2_seq"] for i in b_ids], dim=0).to(device)
                cm_b = torch.stack([ds_all[int(i)]["c2_mask"] for i in b_ids], dim=0).to(device)
                c2_dt = torch.stack([ds_all[int(i)]["c2_dt_min"] for i in b_ids], dim=0).to(device)
                aia_b = torch.stack([ds_all[int(i)]["aia_seq"] for i in b_ids], dim=0).to(device)
                am_b = torch.stack([ds_all[int(i)]["aia_mask"] for i in b_ids], dim=0).to(device)
                aia_dt = torch.stack([ds_all[int(i)]["aia_dt_min"] for i in b_ids], dim=0).to(device)
                hb_b = torch.stack([ds_all[int(i)]["has_base"] for i in b_ids], dim=0).to(device)

                c2_c, cm_c, aia_c, am_c, meta = apply_strict_exposure_cutoff_batch(
                    c2_b, cm_b, c2_dt, aia_b, am_b, aia_dt, hb_b, cutoff_min=cutoff, pad_mode=pad_mode
                )
                has_c2[b_ids] = meta["has_c2_before_cutoff"].cpu().numpy()
                has_aia[b_ids] = meta["has_aia_before_cutoff"].cpu().numpy()

                with torch.no_grad():
                    for e in exp_list:
                        m_e, cal_e, _, _, _ = models_by_exp[e][fk]
                        out = m_e(c2_c, cm_c, aia_c, am_c, compute_transit=True)
                        probs[e][b_ids] = cal_e.predict_proba(out["logits"].cpu().numpy())
                        trans[e][b_ids] = out["transit_hours"].cpu().numpy()

        common = has_c2 & has_aia
        sub = full_cat[common].reset_index(drop=True)
        yc = y_all[common]
        gc = grps[common]
        ug = np.unique(gc)
        g_idx = [np.where(gc == g)[0] for g in ug]
        rng = np.random.default_rng(int(42 + cutoff))

        pj, pa, pc = probs["joint_aia_c2"][common], probs["aia_only"][common], probs["c2_only"][common]
        tj, ta, tc = trans["joint_aia_c2"][common], trans["aia_only"][common], trans["c2_only"][common]
        ap_j, ap_a, ap_c = float(average_precision_score(yc, pj)), float(average_precision_score(yc, pa)), float(average_precision_score(yc, pc))

        # 逐折标准差
        f_ap_j, f_ap_a, f_ap_c = [], [], []
        f_iso_j, f_iso_a, f_iso_c = [], [], []
        for fk in range(5):
            mf = sub["cv5_fold"].to_numpy() == fk
            if yc[mf].sum() > 0:
                f_ap_j.append(float(average_precision_score(yc[mf], pj[mf])))
                f_ap_a.append(float(average_precision_score(yc[mf], pa[mf])))
                f_ap_c.append(float(average_precision_score(yc[mf], pc[mf])))
            mfi = mf & (sub["is_hit_strict_single"].to_numpy() == 1) & sub["transit_hours_arrival"].notna().to_numpy()
            if mfi.sum() > 0:
                tt_f = sub.loc[mfi, "transit_hours_arrival"].to_numpy(dtype=np.float64)
                f_iso_j.append(float(np.mean(np.abs(tj[mfi] - tt_f))))
                f_iso_a.append(float(np.mean(np.abs(ta[mfi] - tt_f))))
                f_iso_c.append(float(np.mean(np.abs(tc[mfi] - tt_f))))

        m_reg_j_full = compute_regression_subset_metrics(full_cat, probs["joint_aia_c2"], trans["joint_aia_c2"])
        m_reg_j = compute_regression_subset_metrics(sub, pj, tj)
        m_reg_a = compute_regression_subset_metrics(sub, pa, ta)
        m_reg_c = compute_regression_subset_metrics(sub, pc, tc)

        iso_m = (sub["is_hit_strict_single"].to_numpy() == 1) & sub["transit_hours_arrival"].notna().to_numpy()
        prim_m = (sub["is_hit_primary_any"].to_numpy() == 1) & sub["transit_hours_arrival"].notna().to_numpy()
        tt_c = pd.to_numeric(sub["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
        ej, ea, ec = np.abs(tj - tt_c), np.abs(ta - tt_c), np.abs(tc - tt_c)

        d_ap_ja, d_ap_jc, d_pi_ja, d_pi_jc, d_is_ja, d_is_jc = [], [], [], [], [], []
        for _ in range(n_boot):
            pick = rng.integers(0, len(ug), size=len(ug))
            ii = np.concatenate([g_idx[q] for q in pick])
            if 0 < yc[ii].sum() < len(ii):
                apj_b = float(average_precision_score(yc[ii], pj[ii]))
                d_ap_ja.append(apj_b - float(average_precision_score(yc[ii], pa[ii])))
                d_ap_jc.append(apj_b - float(average_precision_score(yc[ii], pc[ii])))
            i_p = ii[prim_m[ii]]
            if len(i_p) > 0:
                d_pi_ja.append(float(np.mean(ea[i_p]) - np.mean(ej[i_p])))
                d_pi_jc.append(float(np.mean(ec[i_p]) - np.mean(ej[i_p])))
            i_i = ii[iso_m[ii]]
            if len(i_i) > 0:
                d_is_ja.append(float(np.mean(ea[i_i]) - np.mean(ej[i_i])))
                d_is_jc.append(float(np.mean(ec[i_i]) - np.mean(ej[i_i])))

        def _p2(vals: list[float]) -> float:
            a = np.asarray(vals, dtype=np.float64)
            return round(float(min(1.0, 2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0)))), 4)

        hrs = cutoff / 60.0
        rows.append({
            "Cutoff_Minutes": float(cutoff),
            "Cutoff_Hours": round(hrs, 1),
            "Cutoff_Label": f"+{hrs:.1f} h",
            "Pad_Mode": pad_mode,
            "Total_Events": int(n_tot),
            "Has_C2_Count": int(has_c2.sum()),
            "Has_AIA_Count": int(has_aia.sum()),
            "Missing_AIA_Fallback_Count": int((~has_aia).sum()),
            "Common_Evaluable_Count": int(common.sum()),
            "Common_Coverage_Pct": round(100.0 * float(common.mean()), 2),
            "Common_Pos_N": int(yc.sum()),
            "Common_Prim_N": int(prim_m.sum()),
            "Common_Iso_N": int(iso_m.sum()),
            "Joint_Full_AP": round(float(average_precision_score(y_all, probs["joint_aia_c2"])), 4),
            "Joint_Full_Brier": round(float(brier_score_loss(y_all, probs["joint_aia_c2"])), 4),
            "Joint_Full_Prim_MAE": round(float(m_reg_j_full["oracle_primary_mae"]), 3),
            "Joint_Full_Iso_MAE": round(float(m_reg_j_full["oracle_strict_mae"]), 3),
            "Joint_AP": round(ap_j, 4),
            "Joint_AP_SeedStd": round(float(np.std(f_ap_j, ddof=0)), 4),
            "AIA_AP": round(ap_a, 4),
            "AIA_AP_SeedStd": round(float(np.std(f_ap_a, ddof=0)), 4),
            "C2_AP": round(ap_c, 4),
            "C2_AP_SeedStd": round(float(np.std(f_ap_c, ddof=0)), 4),
            "Delta_AP_add_C2": round(ap_j - ap_a, 4),
            "p_AP_Joint_vs_AIA": _p2(d_ap_ja),
            "Delta_AP_add_AIA": round(ap_j - ap_c, 4),
            "p_AP_Joint_vs_C2": _p2(d_ap_jc),
            "Joint_Prim_MAE": round(float(m_reg_j["oracle_primary_mae"]), 3),
            "AIA_Prim_MAE": round(float(m_reg_a["oracle_primary_mae"]), 3),
            "C2_Prim_MAE": round(float(m_reg_c["oracle_primary_mae"]), 3),
            "Delta_Prim_MAE_add_C2": round(float(m_reg_a["oracle_primary_mae"] - m_reg_j["oracle_primary_mae"]), 3),
            "p_Prim_MAE_Joint_vs_AIA": _p2(d_pi_ja),
            "Delta_Prim_MAE_add_AIA": round(float(m_reg_c["oracle_primary_mae"] - m_reg_j["oracle_primary_mae"]), 3),
            "p_Prim_MAE_Joint_vs_C2": _p2(d_pi_jc),
            "Joint_Iso_MAE": round(float(m_reg_j["oracle_strict_mae"]), 3),
            "Joint_Iso_MAE_SeedStd": round(float(np.std(f_iso_j, ddof=0)), 3),
            "AIA_Iso_MAE": round(float(m_reg_a["oracle_strict_mae"]), 3),
            "AIA_Iso_MAE_SeedStd": round(float(np.std(f_iso_a, ddof=0)), 3),
            "C2_Iso_MAE": round(float(m_reg_c["oracle_strict_mae"]), 3),
            "C2_Iso_MAE_SeedStd": round(float(np.std(f_iso_c, ddof=0)), 3),
            "Delta_Iso_MAE_add_C2": round(float(m_reg_a["oracle_strict_mae"] - m_reg_j["oracle_strict_mae"]), 3),
            "p_Iso_MAE_Joint_vs_AIA": _p2(d_is_ja),
            "Delta_Iso_MAE_add_AIA": round(float(m_reg_c["oracle_strict_mae"] - m_reg_j["oracle_strict_mae"]), 3),
            "p_Iso_MAE_Joint_vs_C2": _p2(d_is_jc),
        })

    df_win = pd.DataFrame(rows)
    df_win.to_csv(rd.tables / "oof_cv5_three_model_strict_windows.csv", index=False, encoding="utf-8")
    return df_win


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pure 5-fold CV attribution, kinematic checks, time windows, and paper tables.")
    parser.add_argument("--run-id", type=str, default="formal_final")
    parser.add_argument("--mode", type=str, default="tables_and_stats", choices=["tables_and_stats", "full"])
    parser.add_argument("--m-steps-ig", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--recompute-bootstrap", action="store_true", help="Re-run 10,000-iteration paired cluster bootstrap.")
    args = parser.parse_args()

    t0 = time.time()
    rd = get_run_dirs(args.run_id, create=True)
    full_cat = load_merged_catalog(historical_only=False)

    if args.mode == "full":
        if not (EVENTS_NPZ_DIR.exists() and any(EVENTS_NPZ_DIR.glob("*.npz"))):
            raise FileNotFoundError(
                f"Full mode requires preprocessed 23-step tensors in {EVENTS_NPZ_DIR}. "
                "Build them with `python -m src.build_dataset` or run `--mode tables_and_stats` offline."
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[1/4] Computing 5-fold OOF 186-positive Temporal IG (m_steps={args.m_steps_ig}, device={device})...", flush=True)
        _, audit = run_oof_cv5_temporal_ig(full_cat, rd, device, m_steps=args.m_steps_ig)
        print("  -> IG completeness:", json.dumps(audit, ensure_ascii=False), flush=True)

        print("[2/4] Evaluating 0.5-4.0 h post-eruption time windows (zero_mask) across 3 models...", flush=True)
        df_win = run_oof_cv5_strict_windows(full_cat, rd, device, pad_mode="zero_mask")
        print(df_win[["Cutoff_Label", "Joint_AP", "AIA_AP", "C2_AP", "Joint_Iso_MAE", "AIA_Iso_MAE", "C2_Iso_MAE"]].to_string(index=False), flush=True)

    print("[Tables & Weights] Building Table 1, Table 2, and 5-fold standardized ridge weights...", flush=True)
    df_t1, df_t2 = build_paper_tables_1_and_2(full_cat, rd)
    df_coef = extract_5fold_ridge_coefficients(rd)
    print(df_t2.to_string(index=False), flush=True)
    print(f"  -> 5-fold ridge medians: C2_DBM={df_coef['C2_DBM_Scale_Proj'].median():.4f}, AIA_DBM={df_coef['AIA_DBM_Scale_Proj'].median():.4f}", flush=True)

    if args.recompute_bootstrap or args.mode == "full" or not (rd.statistics / "cv5_paired_bootstrap_summary.json").exists():
        print(f"[Bootstrap] Running {args.n_boot:,}-iteration paired eruption-cluster bootstrap...", flush=True)
        cat_idx = full_cat.set_index("cdaw_id")
        cv_map = {}
        for lbl, exp_n, _ in CORE_FOUR_MODELS:
            d = pd.read_csv(rd.predictions / f"{exp_n}_5fold_cv.csv")
            for col in full_cat.columns:
                if col not in d.columns and col != "cdaw_id":
                    d[col] = d["cdaw_id"].map(cat_idx[col])
            cv_map[lbl] = d
        bs_summary = {}
        for ctrl in ("AIA-Only", "C2-Only", "Time-Averaged"):
            bs_summary[f"Joint_vs_{ctrl}"] = paired_cluster_bootstrap_cv5(cv_map["Joint AIA+C2"], cv_map[ctrl], n_boot=args.n_boot)
        (rd.statistics / "cv5_paired_bootstrap_summary.json").write_text(
            json.dumps(bs_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("[Kinematic Attribution] Computing t_C2^IG correlations against independent CDAW parameters...", flush=True)
    kin = compute_kinematic_attribution_correlations(full_cat, rd)
    print(json.dumps(kin, indent=2, ensure_ascii=False), flush=True)
    print(f"[DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
