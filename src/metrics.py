# -*- coding: utf-8 -*-
"""
空间天气 CME 两步预报全套评价指标、外部 NASA CDAW 背面核验、分母隔离分段分解与爆发簇 Bootstrap 统计模块 (src/metrics.py)。

严格遵守统计与科学口径：
  1. 分类指标：无插值 Average Precision (PR-AUC)、ROC-AUC、Brier、BSS、10 箱 ECE、TSS、HSS、F1、Precision、Recall、FAR；
     全周期 5 折严格支持逐事件使用其所属外层测试折对应的本折验证集独立阈值 (pred_binary_override / per_event_thresholds)；
  2. 背面全晕误报压制双口径：
     - 主口径：外部官方 NASA CDAW Halo CME 目录明确背面 (strict_backside) 与含 90b 敏感性组 (backside_or_90b)；
     - 补充口径：AIA 193 Å 弱活动全晕负样本 (weak_aia_full_halo_neg，不再统称背面)；
  3. 强地磁暴 (Dst <= -100 nT) 双口径：
     - 太阳端阳性 CME 成员检出率；
     - 按独立 RC 近地扰动编号去重检出率（任一关联阳性 CME 报警即计该 RC 强暴被成功预警）；
  4. 传播时间与两步连贯预警：
     - 严格区分全部代表源 (SC25 n=65 / CV5 n=151) 与严格孤立单源 (SC25 n=36 / CV5 n=115) 分母；
     - 报告原始 MAE、Pearson r、平均有符号偏差、预测标准差、|误差| <= 6 / 12 / 24 h 比例，以及事后诊断去偏置 MAE；
     - 报告快 (<50 h)、中 (50-80 h)、慢 (>80 h) 事后分层误差与分段误差贡献分解；
     - 报告端到端两步连贯预警命中率、命中子集 MAE、中位理论提前量，以及“第一阶段检出且 |误差| <= 12 h”占全部真值代表/孤立事件的联合成功率；
  5. 统计检验：爆发簇 (burst_group_id) 整群配对重采样 Bootstrap (>= 10,000 次) 双侧 95% 置信区间与双侧 p 值 + 双侧 Wilcoxon。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """计算固定 10 等宽概率分箱的期望校准误差 (ECE)。"""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(labels), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (m.sum() / float(n)) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return float(ece)


def compute_binary_confusion_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """根据真实二值标签与二值预警决策计算混淆矩阵及衍生技能指标。"""
    yi = np.asarray(y, dtype=np.int32).reshape(-1)
    pi = np.asarray(pred, dtype=np.int32).reshape(-1)
    n_pos = int((yi == 1).sum())
    n_neg = int((yi == 0).sum())
    tp = int(((pi == 1) & (yi == 1)).sum())
    fp = int(((pi == 1) & (yi == 0)).sum())
    fn = int(((pi == 0) & (yi == 1)).sum())
    tn = int(((pi == 0) & (yi == 0)).sum())

    recall = tp / float(max(n_pos, 1))
    pofd = fp / float(max(n_neg, 1))
    precision = tp / float(max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    far = fp / float(max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    tss = recall - pofd
    f1 = (2.0 * tp) / float(max(2 * tp + fp + fn, 1))

    denom_hss = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fp * fn)) / float(denom_hss) if denom_hss > 0 else 0.0

    return {
        "n_total": float(len(yi)),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "tss": float(tss),
        "hss": float(hss),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "far": float(far),
        "pofd": float(pofd),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def compute_core_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    alert_threshold: float | np.ndarray,
) -> dict[str, float]:
    """支持标量阈值或逐事件所属折独立验证阈值数组的核心分类评价。"""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    thr_arr = np.asarray(alert_threshold, dtype=np.float64)
    if thr_arr.ndim == 0:
        pred = (p >= float(thr_arr)).astype(np.int32)
        thr_scalar = float(thr_arr)
    else:
        pred = (p >= thr_arr.reshape(-1)).astype(np.int32)
        thr_scalar = float(np.median(thr_arr))

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    pr_auc = float(average_precision_score(y, p)) if (n_pos > 0 and n_neg > 0) else 0.0
    roc_auc = float(roc_auc_score(y, p)) if (n_pos > 0 and n_neg > 0) else 0.5
    brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
    p_base = float(y.mean()) if len(y) > 0 else 0.0
    bs_clim = max(p_base * (1.0 - p_base), 1e-8)
    bss = 1.0 - brier / bs_clim
    ece = compute_ece(p, y, n_bins=10)

    out = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "bss": float(bss),
        "ece": ece,
        "threshold": thr_scalar,
    }
    out.update(compute_binary_confusion_metrics(y, pred))
    return out


def compute_equal_recall_false_alarms(
    labels: np.ndarray,
    probs_model: np.ndarray,
    target_tp_count: int,
) -> dict[str, float]:
    """事后诊断：在检出相同真阳性数 (target_tp_count) 的阈值下对应的负样本误报数 FP。"""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    p = np.asarray(probs_model, dtype=np.float64).reshape(-1)
    pos_scores = np.sort(p[y == 1])[::-1]
    if len(pos_scores) == 0 or target_tp_count <= 0:
        return {"eq_recall_thr": 1.0, "eq_recall_tp": 0.0, "eq_recall_fp": 0.0}
    k = min(int(target_tp_count), len(pos_scores))
    thr = float(pos_scores[k - 1])
    pred = (p >= thr).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {"eq_recall_thr": thr, "eq_recall_tp": float(tp), "eq_recall_fp": float(fp)}


def evaluate_comprehensive_forecast(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    alert_threshold: float | np.ndarray,
) -> dict[str, float]:
    """综合评估分类表现、外部官方 NASA 背面全晕误报、AIA 弱活动全晕负样本与双口径强磁暴检出率。"""
    y_all = eval_df["is_hit_all_members"].astype(int).to_numpy()
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    thr_arr = np.asarray(alert_threshold, dtype=np.float64)
    pred = (p >= (float(thr_arr) if thr_arr.ndim == 0 else thr_arr.reshape(-1))).astype(np.int32)

    out = compute_core_metrics(p, y_all, alert_threshold)

    # 1. 剔除模糊负样本后的干净负样本子集
    if "ambiguous_neg" in eval_df.columns:
        clean_mask = (y_all == 1) | (eval_df["ambiguous_neg"].fillna(0).astype(int).to_numpy() == 0)
        if clean_mask.sum() > 0 and (y_all[clean_mask] == 0).sum() > 0:
            thr_clean = float(thr_arr) if thr_arr.ndim == 0 else thr_arr.reshape(-1)[clean_mask]
            clean_m = compute_core_metrics(p[clean_mask], y_all[clean_mask], thr_clean)
            out["clean_pr_auc"] = clean_m["pr_auc"]
            out["clean_tss"] = clean_m["tss"]
            out["clean_far"] = clean_m["far"]

    # 2. 强地磁暴 Dst <= -100 nT 双口径检出率（太阳端成员口径 + 独立 RC 近地事件去重口径）
    if "is_storm_dst100" in eval_df.columns:
        m100 = (y_all == 1) & (eval_df["is_storm_dst100"].fillna(0).astype(int).to_numpy() == 1)
        out["n_storm_dst100_cme"] = float(m100.sum())
        out["recall_dst100_cme"] = float((pred[m100] == 1).mean()) if m100.sum() > 0 else np.nan

        if "rc_event_ids" in eval_df.columns and m100.sum() > 0:
            rc_hit_map: dict[str, bool] = {}
            for idx_row in np.where(m100)[0]:
                rc_str = str(eval_df["rc_event_ids"].iloc[idx_row] or "")
                alerted = bool(pred[idx_row] == 1)
                for rc_id in [x.strip() for x in rc_str.split(";") if x.strip()]:
                    rc_hit_map[rc_id] = rc_hit_map.get(rc_id, False) or alerted
            if rc_hit_map:
                out["n_storm_dst100_unique_rc"] = float(len(rc_hit_map))
                out["recall_dst100_unique_rc"] = float(sum(1 for v in rc_hit_map.values() if v) / len(rc_hit_map))

    # 3. 外部官方 NASA CDAW 全晕背面误报率（主证据：strict_backside；敏感性：backside_or_90b）
    if "is_strict_backside_ext" in eval_df.columns:
        ext_bs_neg = (y_all == 0) & (eval_df["is_strict_backside_ext"].fillna(0).astype(int).to_numpy() == 1)
        out["ext_nasa_backside_halo_n"] = float(ext_bs_neg.sum())
        if ext_bs_neg.sum() > 0:
            out["ext_nasa_backside_halo_fp"] = float((pred[ext_bs_neg] == 1).sum())
            out["ext_nasa_backside_halo_pofd"] = float((pred[ext_bs_neg] == 1).mean())

    if "is_backside_or_90b_ext" in eval_df.columns:
        ext_90b_neg = (y_all == 0) & (eval_df["is_backside_or_90b_ext"].fillna(0).astype(int).to_numpy() == 1)
        out["ext_nasa_backside_or_90b_n"] = float(ext_90b_neg.sum())
        if ext_90b_neg.sum() > 0:
            out["ext_nasa_backside_or_90b_fp"] = float((pred[ext_90b_neg] == 1).sum())
            out["ext_nasa_backside_or_90b_pofd"] = float((pred[ext_90b_neg] == 1).mean())

    # 4. 补充口径：AIA 193 Å 弱活动全晕负样本（原 quiet-disk full-halo negative）
    if "aia_is_active_disk" in eval_df.columns and "is_full_halo" in eval_df.columns:
        weak_aia = eval_df["aia_is_active_disk"].fillna(0).astype(int).to_numpy() == 0
        full_halo = eval_df["is_full_halo"].fillna(0).astype(int).to_numpy() == 1
        weak_fh_neg = (y_all == 0) & weak_aia & full_halo
        out["weak_aia_full_halo_neg_n"] = float(weak_fh_neg.sum())
        if weak_fh_neg.sum() > 0:
            out["weak_aia_full_halo_neg_fp"] = float((pred[weak_fh_neg] == 1).sum())
            out["weak_aia_full_halo_neg_pofd"] = float((pred[weak_fh_neg] == 1).mean())

    # 5. <= 30 min 严格目录匹配事后排除敏感性复核（保留全部原负例，仅排除 >30 min 匹配偏差的阳性）
    if "rc_match_diff_min" in eval_df.columns:
        diff_m = pd.to_numeric(eval_df["rc_match_diff_min"], errors="coerce").to_numpy()
        keep_le30 = (y_all == 0) | ((y_all == 1) & np.isfinite(diff_m) & (diff_m <= 30.0))
        if keep_le30.sum() > 0 and (y_all[keep_le30] == 1).sum() > 0 and (y_all[keep_le30] == 0).sum() > 0:
            out["sens_le30m_pos_n"] = float((y_all[keep_le30] == 1).sum())
            out["sens_le30m_pr_auc"] = float(average_precision_score(y_all[keep_le30], p[keep_le30]))

    return out


def compute_regression_subset_metrics(
    t_true: np.ndarray,
    t_pred: np.ndarray,
    climatology_hours: float = 67.76,
    prefix: str = "",
) -> dict[str, float]:
    """计算指定真实到地事件子集的完整传播时间指标（含快/中/慢事后分层与事后去偏置诊断）。"""
    yt = np.asarray(t_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(t_pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    n_s = len(yt)
    p = f"{prefix}_" if prefix else ""

    if n_s == 0:
        keys = (
            "n", "mae", "rmse", "medae", "signed_bias", "pred_std", "true_std",
            "pearson_r", "within_6h", "within_12h", "within_24h", "posthoc_debiased_mae", "skill_vs_clim",
            "fast_n", "fast_mae", "mid_n", "mid_mae", "slow_n", "slow_mae",
        )
        return {f"{p}{k}": (0.0 if k.endswith("n") else np.nan) for k in keys}

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))
    medae = float(np.median(abs_err))
    bias = float(np.mean(err))
    debiased_mae = float(np.mean(np.abs((yp - bias) - yt)))
    clim_mae = float(np.mean(np.abs(yt - float(climatology_hours))))
    skill = 1.0 - mae / max(clim_mae, 1e-6)
    if n_s >= 3 and np.std(yp) > 1e-6 and np.std(yt) > 1e-6:
        r_val = float(np.corrcoef(yp, yt)[0, 1])
    else:
        r_val = 0.0

    out = {
        f"{p}n": float(n_s),
        f"{p}mae": mae,
        f"{p}rmse": rmse,
        f"{p}medae": medae,
        f"{p}signed_bias": bias,
        f"{p}pred_std": float(np.std(yp)),
        f"{p}true_std": float(np.std(yt)),
        f"{p}pearson_r": r_val,
        f"{p}within_6h": float(np.mean(abs_err <= 6.0)),
        f"{p}within_12h": float(np.mean(abs_err <= 12.0)),
        f"{p}within_24h": float(np.mean(abs_err <= 24.0)),
        f"{p}posthoc_debiased_mae": debiased_mae,
        f"{p}skill_vs_clim": float(skill),
    }

    for tag, m_reg in (
        ("fast", yt < 50.0),
        ("mid", (yt >= 50.0) & (yt <= 80.0)),
        ("slow", yt > 80.0),
    ):
        out[f"{p}{tag}_n"] = float(m_reg.sum())
        out[f"{p}{tag}_mae"] = float(np.mean(abs_err[m_reg])) if m_reg.sum() > 0 else np.nan
        out[f"{p}{tag}_bias"] = float(np.mean(err[m_reg])) if m_reg.sum() > 0 else np.nan

    return out


def decompose_regime_mae_gap(
    t_true: np.ndarray,
    t_pred_a: np.ndarray,
    t_pred_b: np.ndarray,
) -> dict[str, float]:
    """
    在同一分母样本集上分解两个模型总体 MAE 差值 (MAE_b - MAE_a) 的快/中/慢三段贡献：
      总体改善 = sum_{g in {fast, mid, slow}} (N_g / N_total) * (MAE_{b,g} - MAE_{a,g})。
    正值表示模型 A 在该段使总体误差优于模型 B。
    """
    yt = np.asarray(t_true, dtype=np.float64).reshape(-1)
    ya = np.asarray(t_pred_a, dtype=np.float64).reshape(-1)
    yb = np.asarray(t_pred_b, dtype=np.float64).reshape(-1)
    v = np.isfinite(yt) & np.isfinite(ya) & np.isfinite(yb)
    yt, ya, yb = yt[v], ya[v], yb[v]
    n_tot = max(len(yt), 1)
    ea, eb = np.abs(ya - yt), np.abs(yb - yt)

    res: dict[str, float] = {"n_total": float(len(yt)), "total_mae_gain_a_over_b": float(np.mean(eb - ea))}
    for tag, m in (("fast", yt < 50.0), ("mid", (yt >= 50.0) & (yt <= 80.0)), ("slow", yt > 80.0)):
        if np.any(m):
            w = float(m.sum()) / float(n_tot)
            diff_g = float(np.mean(eb[m] - ea[m]))
            res[f"{tag}_weight"] = w
            res[f"{tag}_mae_diff"] = diff_g
            res[f"{tag}_weighted_contrib"] = w * diff_g
        else:
            res[f"{tag}_weight"] = 0.0
            res[f"{tag}_mae_diff"] = 0.0
            res[f"{tag}_weighted_contrib"] = 0.0
    return res


def evaluate_transit_and_two_stage_forecast(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    alert_threshold: float | np.ndarray,
    pred_transit_hours: np.ndarray,
    climatology_hours: float = 67.76,
    window_deduct_hours: float = 4.0,
) -> dict[str, float]:
    """同时评估同集条件测时（严格区分代表源与孤立源分母）与开放目录端到端两步连贯预警表现。"""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    thr_arr = np.asarray(alert_threshold, dtype=np.float64)
    pred_bin = (p >= (float(thr_arr) if thr_arr.ndim == 0 else thr_arr.reshape(-1))).astype(np.int32)
    t_pred = np.asarray(pred_transit_hours, dtype=np.float64).reshape(-1)
    t_true = (
        pd.to_numeric(eval_df["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
        if "transit_hours_arrival" in eval_df.columns
        else np.full(len(eval_df), np.nan)
    )

    y_all = eval_df["is_hit_all_members"].fillna(0).astype(int).to_numpy()
    m_prim = (eval_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
    m_iso = (eval_df["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)

    res: dict[str, float] = {}
    res.update(compute_regression_subset_metrics(t_true[m_prim], t_pred[m_prim], climatology_hours, prefix="oracle_primary"))
    res.update(compute_regression_subset_metrics(t_true[m_iso], t_pred[m_iso], climatology_hours, prefix="oracle_strict"))

    # 两步连贯预警评估（代表源口径 + 严格孤立单源口径）
    res["twostage_all_fp"] = float(((y_all == 0) & (pred_bin == 1)).sum())
    for tag, m_sub in (("prim", m_prim), ("iso", m_iso)):
        n_tot_sub = int(m_sub.sum())
        tp_m = m_sub & (pred_bin == 1)
        fn_m = m_sub & (pred_bin == 0)
        res[f"twostage_{tag}_n"] = float(n_tot_sub)
        res[f"twostage_{tag}_tp"] = float(tp_m.sum())
        res[f"twostage_{tag}_fn"] = float(fn_m.sum())
        res[f"twostage_{tag}_recall"] = float(tp_m.sum() / max(n_tot_sub, 1))
        if tp_m.sum() > 0:
            abs_e_tp = np.abs(t_pred[tp_m] - t_true[tp_m])
            res[f"twostage_{tag}_tp_mae"] = float(np.mean(abs_e_tp))
            res[f"twostage_{tag}_tp_within_12h"] = float(np.mean(abs_e_tp <= 12.0))
            res[f"twostage_{tag}_joint_hit_and_12h_rate"] = float(np.sum(abs_e_tp <= 12.0) / max(n_tot_sub, 1))
            res[f"twostage_{tag}_median_lead_hours"] = float(np.median(t_true[tp_m] - float(window_deduct_hours)))
        else:
            res[f"twostage_{tag}_tp_mae"] = np.nan
            res[f"twostage_{tag}_tp_within_12h"] = 0.0
            res[f"twostage_{tag}_joint_hit_and_12h_rate"] = 0.0
            res[f"twostage_{tag}_median_lead_hours"] = np.nan

    return res


def cluster_bootstrap_paired_test(
    eval_df: pd.DataFrame,
    probs_a: np.ndarray,
    thr_a: float | np.ndarray,
    tt_a: np.ndarray,
    probs_b: np.ndarray,
    thr_b: float | np.ndarray,
    tt_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """
    按独立爆发簇 (burst_group_id) 整群有放回配对 Bootstrap (默认 B=10,000)：
    输出双侧 95% 置信区间与双侧显著性 p 值（严禁只挑单侧检验），辅以事件级双侧 Wilcoxon。
    """
    rng = np.random.default_rng(seed)
    y = eval_df["is_hit_all_members"].astype(int).to_numpy()
    groups = eval_df["burst_group_id"].to_numpy()
    t_true = pd.to_numeric(eval_df["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    m_prim = (eval_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
    m_iso = (eval_df["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)

    pa = np.asarray(probs_a, dtype=np.float64).reshape(-1)
    pb = np.asarray(probs_b, dtype=np.float64).reshape(-1)
    ta_arr = np.broadcast_to(np.asarray(thr_a, dtype=np.float64), pa.shape)
    tb_arr = np.broadcast_to(np.asarray(thr_b, dtype=np.float64), pb.shape)
    tta = np.asarray(tt_a, dtype=np.float64).reshape(-1)
    ttb = np.asarray(tt_b, dtype=np.float64).reshape(-1)

    uniq_g = np.unique(groups)
    g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)

    a_ap_l, diff_ap_l, diff_brier_l, diff_tss_l = [], [], [], []
    gain_iso_l, gain_prim_l = [], []

    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[i] for i in picked])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            ap_a = float(average_precision_score(yb, pa[idx]))
            ap_b = float(average_precision_score(yb, pb[idx]))
            br_a = float(np.mean((pa[idx] - yb) ** 2))
            br_b = float(np.mean((pb[idx] - yb) ** 2))
            cm_a = compute_binary_confusion_metrics(yb, (pa[idx] >= ta_arr[idx]).astype(np.int32))
            cm_b = compute_binary_confusion_metrics(yb, (pb[idx] >= tb_arr[idx]).astype(np.int32))
            a_ap_l.append(ap_a)
            diff_ap_l.append(ap_a - ap_b)
            diff_brier_l.append(br_b - br_a)  # 正值表示 A 的 Brier 更低
            diff_tss_l.append(cm_a["tss"] - cm_b["tss"])

        iso_b = m_iso[idx]
        if iso_b.sum() >= 3:
            ea_i = np.abs(tta[idx][iso_b] - t_true[idx][iso_b])
            eb_i = np.abs(ttb[idx][iso_b] - t_true[idx][iso_b])
            gain_iso_l.append(float(np.mean(eb_i - ea_i)))  # 正值表示 A 降低 MAE

        prim_b = m_prim[idx]
        if prim_b.sum() >= 3:
            ea_p = np.abs(tta[idx][prim_b] - t_true[idx][prim_b])
            eb_p = np.abs(ttb[idx][prim_b] - t_true[idx][prim_b])
            gain_prim_l.append(float(np.mean(eb_p - ea_p)))

    def _ci_and_twosided_p(samples: list[float]) -> tuple[float, float, float, float]:
        if not samples:
            return np.nan, np.nan, np.nan, np.nan
        arr = np.asarray(samples, dtype=np.float64)
        p2 = float(min(1.0, 2.0 * min((arr <= 0.0).mean(), (arr >= 0.0).mean())))
        return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), p2

    ap_m, ap_lo, ap_hi, ap_p2 = _ci_and_twosided_p(diff_ap_l)
    br_m, br_lo, br_hi, br_p2 = _ci_and_twosided_p(diff_brier_l)
    ts_m, ts_lo, ts_hi, ts_p2 = _ci_and_twosided_p(diff_tss_l)
    gi_m, gi_lo, gi_hi, gi_p2 = _ci_and_twosided_p(gain_iso_l)
    gp_m, gp_lo, gp_hi, gp_p2 = _ci_and_twosided_p(gain_prim_l)

    a_ap_arr = np.asarray(a_ap_l, dtype=np.float64) if a_ap_l else np.array([np.nan])

    # 事件级双侧 Wilcoxon 补充检验
    def _safe_wilcoxon_2s(d: np.ndarray) -> float:
        d_nz = d[np.abs(d) > 1e-12]
        if len(d_nz) < 5:
            return np.nan
        return float(wilcoxon(d_nz, alternative="two-sided").pvalue)

    w_iso_p2 = _safe_wilcoxon_2s(np.abs(ttb[m_iso] - t_true[m_iso]) - np.abs(tta[m_iso] - t_true[m_iso])) if m_iso.sum() >= 5 else np.nan
    w_prim_p2 = _safe_wilcoxon_2s(np.abs(ttb[m_prim] - t_true[m_prim]) - np.abs(tta[m_prim] - t_true[m_prim])) if m_prim.sum() >= 5 else np.nan

    return {
        "a_pr_auc_ci_low": float(np.nanpercentile(a_ap_arr, 2.5)),
        "a_pr_auc_ci_high": float(np.nanpercentile(a_ap_arr, 97.5)),
        "delta_pr_auc_mean": ap_m,
        "delta_pr_auc_ci_low": ap_lo,
        "delta_pr_auc_ci_high": ap_hi,
        "p_twosided_cluster_pr_auc": ap_p2,
        "brier_gain_mean": br_m,
        "brier_gain_ci_low": br_lo,
        "brier_gain_ci_high": br_hi,
        "p_twosided_cluster_brier": br_p2,
        "delta_tss_mean": ts_m,
        "delta_tss_ci_low": ts_lo,
        "delta_tss_ci_high": ts_hi,
        "p_twosided_cluster_tss": ts_p2,
        "iso_mae_reduction_mean": gi_m,
        "iso_mae_reduction_ci_low": gi_lo,
        "iso_mae_reduction_ci_high": gi_hi,
        "p_twosided_cluster_iso_mae": gi_p2,
        "p_twosided_wilcoxon_iso_mae": w_iso_p2,
        "prim_mae_reduction_mean": gp_m,
        "prim_mae_reduction_ci_low": gp_lo,
        "prim_mae_reduction_ci_high": gp_hi,
        "p_twosided_cluster_prim_mae": gp_p2,
        "p_twosided_wilcoxon_prim_mae": w_prim_p2,
    }
