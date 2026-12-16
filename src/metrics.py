# -*- coding: utf-8 -*-
"""
空间天气 CME 到地预报全套评价指标与统计显著性检验 (metrics.py)
严格避开高不平衡场景下的准确率 (Accuracy) 误导，统一计算：
  - 排序与概率校准指标：PR-AUC (Average Precision), ROC-AUC, Brier Score, ECE
  - 固定验证集锁定阈值下的业务决策指标：TSS, HSS, F1, Precision, Recall (POD), FAR (虚警率 FP/(TP+FP)), POFD (假阳性率 FP/N_neg)
  - 多维物理亚组剖析：
      1) 干净负样本子集（剔除 264 例未归因 ICME 窗口内的 ambiguous_neg）
      2) 主源正例口径 (151 例) 与严格单源正例口径 (115 例) 召回率
      3) 背面/宁静日面晕状负样本虚警率 (Backside Halo POFD)
      4) 强地磁暴灾害性 CME 到地检出率 (Dst <= -50 nT, Dst <= -100 nT)
  - 爆发簇级 (burst_group_id) 1,000 次 Bootstrap 95% 置信区间与成对显著性 p 值检验。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """计算期望校准误差 (Expected Calibration Error)。"""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(labels), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (m.sum() / float(n)) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return float(ece)


def compute_core_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    alert_threshold: float,
) -> dict[str, float]:
    """在固定锁定阈值下计算核心空间天气预报指标。"""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred = (p >= float(alert_threshold)).astype(np.int32)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    pr_auc = float(average_precision_score(y, p)) if (n_pos > 0 and n_neg > 0) else 0.0
    roc_auc = float(roc_auc_score(y, p)) if (n_pos > 0 and n_neg > 0) else 0.5
    brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
    ece = compute_ece(p, y)

    recall = tp / float(max(n_pos, 1))
    pofd = fp / float(max(n_neg, 1))               # Probability of False Detection (False Positive Rate)
    precision = tp / float(max(tp + fp, 1))
    far = fp / float(max(tp + fp, 1)) if (tp + fp) > 0 else 0.0  # False Alarm Ratio
    tss = recall - pofd                            # True Skill Statistic (Hanssen-Kuiper)
    f1 = (2.0 * tp) / float(max(2 * tp + fp + fn, 1))

    denom_hss = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fp * fn)) / float(denom_hss) if denom_hss > 0 else 0.0

    return {
        "n_total": float(len(y)),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "ece": ece,
        "threshold": float(alert_threshold),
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


def evaluate_comprehensive_forecast(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    alert_threshold: float,
) -> dict[str, float]:
    """
    结合事件元数据表评估完整测试集、干净负例子集、多正例口径、背面晕状虚警及强地磁暴亚组表现。
    """
    y_all = eval_df["is_hit_all_members"].astype(int).to_numpy()
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred = (p >= float(alert_threshold)).astype(np.int32)

    out = compute_core_metrics(p, y_all, alert_threshold)

    # 1. 剔除模糊负样本 (ambiguous_neg == 1) 后的干净负样本子集表现
    clean_mask = (y_all == 1) | (eval_df["ambiguous_neg"].fillna(0).astype(int).to_numpy() == 0)
    if clean_mask.sum() > 0 and (y_all[clean_mask] == 0).sum() > 0:
        clean_m = compute_core_metrics(p[clean_mask], y_all[clean_mask], alert_threshold)
        out["clean_pr_auc"] = clean_m["pr_auc"]
        out["clean_tss"] = clean_m["tss"]
        out["clean_f1"] = clean_m["f1"]
        out["clean_far"] = clean_m["far"]
        out["clean_pofd"] = clean_m["pofd"]

    # 2. 不同正样本定义口径下的补充指标（主源 151 例 / 严格单源 115 例）
    if "is_hit_primary_any" in eval_df.columns:
        m_prim = eval_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1
        if m_prim.sum() > 0:
            out["recall_primary_151"] = float((pred[m_prim] == 1).mean())
            keep_p = m_prim | (y_all == 0)
            out["pr_auc_primary_151"] = float(average_precision_score(y_all[keep_p], p[keep_p]))

    if "is_hit_strict_single" in eval_df.columns:
        m_strict = eval_df["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1
        if m_strict.sum() > 0:
            out["recall_strict_115"] = float((pred[m_strict] == 1).mean())
            keep_s = m_strict | (y_all == 0)
            out["pr_auc_strict_115"] = float(average_precision_score(y_all[keep_s], p[keep_s]))

    # 3. 强地磁暴灾害源 CME 召回率 (Dst <= -50 nT / Dst <= -100 nT)
    if "is_storm_dst50" in eval_df.columns:
        m50 = (y_all == 1) & (eval_df["is_storm_dst50"].fillna(0).astype(int).to_numpy() == 1)
        out["n_storm_dst50"] = float(m50.sum())
        out["recall_dst50"] = float((pred[m50] == 1).mean()) if m50.sum() > 0 else np.nan
    if "is_storm_dst100" in eval_df.columns:
        m100 = (y_all == 1) & (eval_df["is_storm_dst100"].fillna(0).astype(int).to_numpy() == 1)
        out["n_storm_dst100"] = float(m100.sum())
        out["recall_dst100"] = float((pred[m100] == 1).mean()) if m100.sum() > 0 else np.nan

    # 4. 物理互补关键亚组剖析（回答科学问题 1：压低背面晕状误报 & 保住弱日面/隐身正例）
    if "aia_is_active_disk" in eval_df.columns:
        quiet_disk = eval_df["aia_is_active_disk"].fillna(0).astype(int).to_numpy() == 0
        full_halo = eval_df["is_full_halo"].fillna(0).astype(int).to_numpy() == 1

        # 宁静日面（背面主导）负样本虚警率 POFD
        backside_neg = (y_all == 0) & quiet_disk
        backside_full_halo_neg = (y_all == 0) & quiet_disk & full_halo
        if backside_neg.sum() > 0:
            out["backside_neg_pofd"] = float((pred[backside_neg] == 1).mean())
            out["backside_neg_mean_prob"] = float(p[backside_neg].mean())
        if backside_full_halo_neg.sum() > 0:
            out["backside_full_halo_pofd"] = float((pred[backside_full_halo_neg] == 1).mean())

        # 弱日面/隐身型到地正样本检出率
        stealth_like_pos = (y_all == 1) & quiet_disk
        if stealth_like_pos.sum() > 0:
            out["stealth_pos_n"] = float(stealth_like_pos.sum())
            out["stealth_pos_recall"] = float((pred[stealth_like_pos] == 1).mean())

    return out


def cluster_bootstrap_comparison(
    eval_df: pd.DataFrame,
    probs_a: np.ndarray,
    thr_a: float,
    probs_b: np.ndarray,
    thr_b: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """
    按爆发事件簇 (burst_group_id) 进行整群有放回重采样 Bootstrap，
    输出模型 A 相对模型 B 在 PR-AUC 与 TSS 上的增量 95% 置信区间及双侧/单侧显著性 p 值。
    """
    rng = np.random.default_rng(seed)
    y = eval_df["is_hit_all_members"].astype(int).to_numpy()
    groups = eval_df["burst_group_id"].to_numpy()
    uniq_g = np.unique(groups)
    g_to_idx = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)

    diff_prauc, diff_tss = [], []
    vals_a_prauc, vals_a_tss = [], []

    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[i] for i in picked])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        ma = compute_core_metrics(probs_a[idx], yb, thr_a)
        mb = compute_core_metrics(probs_b[idx], yb, thr_b)
        vals_a_prauc.append(ma["pr_auc"])
        vals_a_tss.append(ma["tss"])
        diff_prauc.append(ma["pr_auc"] - mb["pr_auc"])
        diff_tss.append(ma["tss"] - mb["tss"])

    da = np.asarray(diff_prauc)
    dt = np.asarray(diff_tss)
    va_p = np.asarray(vals_a_prauc)
    va_t = np.asarray(vals_a_tss)

    return {
        "a_pr_auc_ci_low": float(np.percentile(va_p, 2.5)),
        "a_pr_auc_ci_high": float(np.percentile(va_p, 97.5)),
        "a_tss_ci_low": float(np.percentile(va_t, 2.5)),
        "a_tss_ci_high": float(np.percentile(va_t, 97.5)),
        "delta_pr_auc_mean": float(da.mean()),
        "delta_pr_auc_ci_low": float(np.percentile(da, 2.5)),
        "delta_pr_auc_ci_high": float(np.percentile(da, 97.5)),
        "p_value_pr_auc": float(2.0 * min((da <= 0).mean(), (da >= 0).mean())),
        "delta_tss_mean": float(dt.mean()),
        "delta_tss_ci_low": float(np.percentile(dt, 2.5)),
        "delta_tss_ci_high": float(np.percentile(dt, 97.5)),
        "p_value_tss": float(2.0 * min((dt <= 0).mean(), (dt >= 0).mean())),
    }


def evaluate_transit_and_two_stage_forecast(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    alert_threshold: float,
    pred_transit_hours: np.ndarray,
    climatology_hours: float = 67.76,
) -> dict[str, float]:
    """
    评估“先判是否到地 + 再估到达时间”两步连贯预报：
      1. 已知到地条件评估（Oracle Evaluation，直接同口径已知到地事件条件评估）：
         - Primary-151（独立近地 ICME 主源 CME）上的 MAE / RMSE / MedianAE / Pearson r / ±10h 命中率
         - Strict-115（严格孤立单源 CME）上的 MAE / RMSE / Pearson r
         - 相对训练集均值气候态 (Climatology) 的技能提升率 Skill_Score = 1 - MAE / MAE_clim
      2. 开放目录两步连贯业务评估（Operational Two-Stage Evaluation，全量开放晕状目录）：
         - 第一步按锁定阈值筛选出预警正例 pred_hit == 1
         - 汇报主源真实命中数 TP_prim、漏报数 FN_prim、全目录虚警数 FP_all
         - 汇报已成功预警命中事件上的实际业务到达时间误差 Triggered_TP_MAE / RMSE
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pred_bin = (p >= float(alert_threshold)).astype(np.int32)
    t_pred = np.asarray(pred_transit_hours, dtype=np.float64).reshape(-1)
    t_true = eval_df["transit_hours_arrival"].to_numpy(dtype=np.float64) if "transit_hours_arrival" in eval_df.columns else np.full(len(eval_df), np.nan)

    y_all = eval_df["is_hit_all_members"].fillna(0).astype(int).to_numpy()
    m_prim = (eval_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
    m_strict = (eval_df["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)

    res: dict[str, float] = {}

    def _reg_stats(mask_sub: np.ndarray, prefix: str) -> None:
        n_s = int(mask_sub.sum())
        res[f"{prefix}_n"] = float(n_s)
        if n_s == 0:
            for k in ("mae", "rmse", "medae", "pearson_r", "within_10h", "clim_mae", "skill"):
                res[f"{prefix}_{k}"] = np.nan
            return
        err = t_pred[mask_sub] - t_true[mask_sub]
        abs_err = np.abs(err)
        mae = float(np.mean(abs_err))
        rmse = float(np.sqrt(np.mean(err * err)))
        medae = float(np.median(abs_err))
        clim_mae = float(np.mean(np.abs(t_true[mask_sub] - float(climatology_hours))))
        skill = 1.0 - mae / max(clim_mae, 1e-6)
        if n_s >= 3 and np.std(t_pred[mask_sub]) > 1e-6 and np.std(t_true[mask_sub]) > 1e-6:
            r_val = float(np.corrcoef(t_pred[mask_sub], t_true[mask_sub])[0, 1])
        else:
            r_val = 0.0
        res[f"{prefix}_mae"] = mae
        res[f"{prefix}_rmse"] = rmse
        res[f"{prefix}_medae"] = medae
        res[f"{prefix}_pearson_r"] = r_val
        res[f"{prefix}_within_10h"] = float(np.mean(abs_err <= 10.0))
        res[f"{prefix}_clim_mae"] = clim_mae
        res[f"{prefix}_skill"] = skill

    # 1. Oracle 已知到地样本误差（主源 151 口径 & 严格单源 115 口径）
    _reg_stats(m_prim, "oracle_primary")
    _reg_stats(m_strict, "oracle_strict")

    # 2. 两步连贯业务预报评估（Step 1 判到地 -> Step 2 报到达时间）
    tp_prim_mask = m_prim & (pred_bin == 1)
    fn_prim_mask = m_prim & (pred_bin == 0)
    fp_all_cnt = int(((y_all == 0) & (pred_bin == 1)).sum())

    res["twostage_prim_tp"] = float(tp_prim_mask.sum())
    res["twostage_prim_fn"] = float(fn_prim_mask.sum())
    res["twostage_prim_recall"] = float(tp_prim_mask.sum() / max(int(m_prim.sum()), 1))
    res["twostage_all_fp"] = float(fp_all_cnt)

    if tp_prim_mask.sum() > 0:
        err_tp = t_pred[tp_prim_mask] - t_true[tp_prim_mask]
        res["twostage_tp_mae"] = float(np.mean(np.abs(err_tp)))
        res["twostage_tp_rmse"] = float(np.sqrt(np.mean(err_tp * err_tp)))
        res["twostage_tp_within_12h"] = float(np.mean(np.abs(err_tp) <= 12.0))
    else:
        res["twostage_tp_mae"] = np.nan
        res["twostage_tp_rmse"] = np.nan
        res["twostage_tp_within_12h"] = np.nan

    return res
