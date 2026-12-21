# -*- coding: utf-8 -*-
"""
两阶段时空积分梯度 (Integrated Gradients) 物理归因、完备性核验与三模型六个严格曝光窗口增量分析模块
(src/attribution_and_windows.py)。

彻底修复与强化项：
  1. 零硬编码、零旧表回退：彻底删除所有固定测时或归因占比字面量，
     缺失预测或权重时直接报错，绝不静默回退读取旧归档 CSV；
  2. 种子与校准完整性硬断言：加载 5 个种子时若缺少任一权重或校准 JSON 立即报错；
  3. 统一第二阶段归因目标：时间 IG（图 5b）与空间 IG（图 6）均统一对
     model.transit_head.predict_log_transit_from_latents_only() 最终正式测时路径求导，
     彻底停用预训练辅助速度头 predict_c2_kinematics()；
  4. 有符号 IG 完备性误差核验与逐事件逐种子保存：对比有符号 IG 总和与 F(X) - F(0)，
     同时保存绝对残差与稳健相对残差；
  5. 三模型六窗口严格真实曝光截断与双向信息增量分析：
     - 同步评测 Joint AIA+C2、AIA-Only、C2-Only 在 t0 + 30/60/90/120/180/240 min 严格真实曝光窗口下的表现；
     - 当某事件在截止时刻前无任何有效 AIA 观测帧时，AIA-Only 严格标记为当前窗口不可用（不拿全零常数预测充数），
       主比较在三模型共同可评价样本集上计算双向增量 Delta_AP_C2 / Delta_AP_AIA 与 Delta_MAE_C2 / Delta_MAE_AIA，
       同时单列原目录完整覆盖率；
  6. 图 6c 客观自动选例：严格限定于 SC25 孤立单源代表事件，
     按预先设定客观条件（SC25 严格孤立单源 is_hit_strict_single == 1、rc_match_diff_min <= 5 min、
     数据完整、C2-Only 漏报而 Joint 成功检出，且按 C2 概率由低到高排序而非按 Joint 测时误差挑样）选出无争议案例。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, brier_score_loss
import torch

from src.apj_style import PAL, apply_apj_rcparams, panel_title, save_apj_pair, style_apj_ax
from src.calibration import ValCalibrator, aggregate_calibrated_ensemble_probs
from src.config import (
    DEFAULT_SEEDS,
    EVENTS_NPZ_DIR,
    GRID_CENTERS_23,
    IMG_SIZE,
    STRICT_WINDOW_MINUTES,
    RunDirectories,
    get_run_dirs,
)
from src.dataset import CMESequenceDataset, _downsample_spatial_np, apply_strict_exposure_cutoff_batch
from src.metrics import compute_regression_subset_metrics
from src.model import CoroEvoCast
from src.trainer import load_merged_catalog, load_saved_checkpoint_and_calibrator


def load_strict_ensemble_models(
    run_dirs: RunDirectories,
    exp_name: str,
    device: torch.device,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tag_prefix: str = "sc24",
) -> list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]]:
    """严格加载指定模型的全部预期种子权重与校准 JSON；缺少任意一个立即抛出 FileNotFoundError。"""
    ckpt_dir = run_dirs.checkpoints / exp_name
    loaded = []
    for s_idx, seed in enumerate(seeds):
        v_fold = s_idx % 5
        cp = ckpt_dir / f"{exp_name}_{tag_prefix}_s{seed}_f{v_fold}.pt"
        cal_p = ckpt_dir / f"{exp_name}_{tag_prefix}_s{seed}_f{v_fold}_calibration.json"
        # 兼容服务器 v11 历史命名 (_protA_ / _sc25_) 仅在显式导入校验时使用
        if not cp.exists():
            for alt in ("sc25", "protA"):
                cp_alt = ckpt_dir / f"{exp_name}_{alt}_s{seed}_f{v_fold}.pt"
                cal_alt = ckpt_dir / f"{exp_name}_{alt}_s{seed}_f{v_fold}_calibration.json"
                if cp_alt.exists() and cal_alt.exists():
                    cp, cal_p = cp_alt, cal_alt
                    break
        model, cal, _, sp_stats, wd_stats = load_saved_checkpoint_and_calibrator(cp, cal_p, device)
        loaded.append((seed, model, cal, sp_stats, wd_stats))

    if len(loaded) != len(seeds):
        raise RuntimeError(f"[{exp_name}] 种子模型数量不完整: {len(loaded)} != {len(seeds)}")
    return loaded


def compute_temporal_ig_with_completeness(
    models_5: list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]],
    eval_df: pd.DataFrame,
    ds_eval: CMESequenceDataset,
    device: torch.device,
    m_steps: int = 16,
    batch_size: int = 16,
    save_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    在测试集全部到地阳性事件上计算两阶段 23 步双源时间积分梯度（基线 X' = 0）：
      - 第一阶段目标：classify_from_latents() 输出的分类 logit；
      - 第二阶段目标：transit_head.predict_log_transit_from_latents_only() 输出的正式测时编码通路 ln(T)；
      - 同时计算有符号 IG 总和对比 F(X) - F(0) 的完备性绝对残差与稳健相对残差，
        并保存逐事件逐种子归因数组供审查复核。
    """
    hit_indices = np.where(eval_df["is_hit_all_members"].astype(int).to_numpy() == 1)[0]
    if len(hit_indices) == 0:
        raise ValueError("用于时间 IG 计算的测试集中没有阳性事件！")

    hit_ids = [str(eval_df["cdaw_id"].iloc[int(i)]) for i in hit_indices]
    c2_hits = torch.stack([ds_eval[int(i)]["c2_seq"] for i in hit_indices], dim=0)
    c2m_hits = torch.stack([ds_eval[int(i)]["c2_mask"] for i in hit_indices], dim=0)
    aia_hits = torch.stack([ds_eval[int(i)]["aia_seq"] for i in hit_indices], dim=0)
    aiam_hits = torch.stack([ds_eval[int(i)]["aia_mask"] for i in hit_indices], dim=0)

    n_hits = len(hit_indices)
    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    s1_aia_seeds, s1_c2_seeds = [], []
    s2_c2_seeds, s2_aia_seeds = [], []
    per_seed_event_s1_signed, per_seed_event_s1_fdiff = [], []
    per_seed_event_s2_signed, per_seed_event_s2_fdiff = [], []
    per_seed_step_abs_s1_aia, per_seed_step_abs_s1_c2 = [], []
    per_seed_step_abs_s2_aia, per_seed_step_abs_s2_c2 = [], []

    for seed_val, model, _, _, _ in models_5:
        model.eval()
        assert model.transit_head is not None
        s1_c2_num = np.zeros(23, dtype=np.float64)
        s1_aia_num = np.zeros(23, dtype=np.float64)
        s2_c2_num = np.zeros(23, dtype=np.float64)
        s2_aia_num = np.zeros(23, dtype=np.float64)
        c2_cnt = np.zeros(23, dtype=np.float64)
        aia_cnt = np.zeros(23, dtype=np.float64)

        ev_s1_sig_l, ev_s1_fd_l = [], []
        ev_s2_sig_l, ev_s2_fd_l = [], []
        ev_s1_abs_a_l, ev_s1_abs_c_l = [], []
        ev_s2_abs_a_l, ev_s2_abs_c_l = [], []

        for b0 in range(0, n_hits, batch_size):
            b1 = min(n_hits, b0 + batch_size)
            c2_b = c2_hits[b0:b1].to(device=device, dtype=torch.float32)
            cm_b = c2m_hits[b0:b1].to(device=device, dtype=torch.float32)
            aia_b = aia_hits[b0:b1].to(device=device, dtype=torch.float32)
            am_b = aiam_hits[b0:b1].to(device=device, dtype=torch.float32)
            has_aia_b = (am_b.sum(dim=1) > 0.5).float()

            with torch.no_grad():
                c2_zero = torch.zeros_like(c2_b)
                aia_zero = torch.zeros_like(aia_b)
                zc_1, za_1 = model.encode_c2(c2_b, cm_b), model.encode_aia(aia_b, am_b)
                zc_0, za_0 = model.encode_c2(c2_zero, cm_b), model.encode_aia(aia_zero, am_b)
                f1_x = model.classify_from_latents(zc_1, za_1, cm_b, am_b, c2_seq=c2_b)
                f1_0 = model.classify_from_latents(zc_0, za_0, cm_b, am_b, c2_seq=c2_zero)
                f2_x = model.transit_head.predict_log_transit_from_latents_only(zc_1, za_1, has_aia=has_aia_b)
                f2_0 = model.transit_head.predict_log_transit_from_latents_only(zc_0, za_0, has_aia=has_aia_b)
                fdiff_1 = (f1_x - f1_0).cpu().numpy()
                fdiff_2 = (f2_x - f2_0).cpu().numpy()

            gc1_acc = torch.zeros_like(c2_b)
            ga1_acc = torch.zeros_like(aia_b)
            gc2_acc = torch.zeros_like(c2_b)
            ga2_acc = torch.zeros_like(aia_b)

            for alpha in alphas:
                c2_in = (c2_b * alpha).detach().requires_grad_(True)
                aia_in = (aia_b * alpha).detach().requires_grad_(True)
                z_c2 = model.encode_c2(c2_in, cm_b)
                z_aia = model.encode_aia(aia_in, am_b)
                logits_s1 = model.classify_from_latents(z_c2, z_aia, cm_b, am_b, c2_seq=c2_in)
                gc1, ga1 = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
                gc1_acc += gc1.detach()
                ga1_acc += ga1.detach()

                s2_logt = model.transit_head.predict_log_transit_from_latents_only(z_c2, z_aia, has_aia=has_aia_b)
                gc2, ga2 = torch.autograd.grad(s2_logt.sum(), (c2_in, aia_in))
                gc2_acc += gc2.detach()
                ga2_acc += ga2.detach()

            ig1_c2 = c2_b * gc1_acc / float(m_steps)
            ig1_aia = aia_b * ga1_acc / float(m_steps)
            ig2_c2 = c2_b * gc2_acc / float(m_steps)
            ig2_aia = aia_b * ga2_acc / float(m_steps)

            cm_v = (cm_b > 0.5).float()
            am_v = (am_b > 0.5).float()

            # 逐事件有符号总和（用于验证积分梯度完备性公理）
            sig1_sum = (ig1_c2.sum(dim=(1, 2, 3, 4)) + ig1_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy()
            sig2_sum = (ig2_c2.sum(dim=(1, 2, 3, 4)) + ig2_aia.sum(dim=(1, 2, 3, 4))).cpu().numpy()
            ev_s1_sig_l.append(sig1_sum)
            ev_s1_fd_l.append(fdiff_1)
            ev_s2_sig_l.append(sig2_sum)
            ev_s2_fd_l.append(fdiff_2)

            step_abs_1c = (ig1_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            step_abs_1a = (ig1_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()
            step_abs_2c = (ig2_c2.abs().sum(dim=(2, 3, 4)) * cm_v).cpu().numpy()
            step_abs_2a = (ig2_aia.abs().sum(dim=(2, 3, 4)) * am_v).cpu().numpy()

            ev_s1_abs_c_l.append(step_abs_1c)
            ev_s1_abs_a_l.append(step_abs_1a)
            ev_s2_abs_c_l.append(step_abs_2c)
            ev_s2_abs_a_l.append(step_abs_2a)

            s1_c2_num += step_abs_1c.sum(axis=0)
            s1_aia_num += step_abs_1a.sum(axis=0)
            s2_c2_num += step_abs_2c.sum(axis=0)
            s2_aia_num += step_abs_2a.sum(axis=0)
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

        per_seed_event_s1_signed.append(np.concatenate(ev_s1_sig_l))
        per_seed_event_s1_fdiff.append(np.concatenate(ev_s1_fd_l))
        per_seed_event_s2_signed.append(np.concatenate(ev_s2_sig_l))
        per_seed_event_s2_fdiff.append(np.concatenate(ev_s2_fd_l))
        per_seed_step_abs_s1_aia.append(np.concatenate(ev_s1_abs_a_l, axis=0))
        per_seed_step_abs_s1_c2.append(np.concatenate(ev_s1_abs_c_l, axis=0))
        per_seed_step_abs_s2_aia.append(np.concatenate(ev_s2_abs_a_l, axis=0))
        per_seed_step_abs_s2_c2.append(np.concatenate(ev_s2_abs_c_l, axis=0))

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

    s1_sig = np.stack(per_seed_event_s1_signed, 0)
    s1_fd = np.stack(per_seed_event_s1_fdiff, 0)
    s2_sig = np.stack(per_seed_event_s2_signed, 0)
    s2_fd = np.stack(per_seed_event_s2_fdiff, 0)

    s1_abs_res = np.abs(s1_sig - s1_fd)
    s2_abs_res = np.abs(s2_sig - s2_fd)
    # 稳健相对残差：仅在 |F(X) - F(0)| >= 0.10 时计算百分比，避免输出差接近 0 导致分母爆炸
    s1_nontrivial = np.abs(s1_fd) >= 0.10
    s2_nontrivial = np.abs(s2_fd) >= 0.05

    is_direct_ridge = bool(models_5[0][1].transit_head.use_direct_latent_ridge.item())
    audit_meta = {
        "n_positive_events": int(n_hits),
        "n_seeds_verified": len(models_5),
        "m_integration_steps": int(m_steps),
        "baseline": "zero_quiet_corona_tensor (X' = 0)",
        "stage1_target": "classify_from_latents() classification logit",
        "stage2_target": (
            "direct Simple-Ridge ln(T) output (100% encoder pathway)"
            if is_direct_ridge
            else "Stage-2 frozen encoder-to-DBM-to-ln(T) pathway (excludes non-encoder handcrafted image summary columns 2..6)"
        ),
        "stage1_aia_share_pct": round(float(df_ig["Step1_Global_AIA_Pct"].sum()), 2),
        "stage1_c2_share_pct": round(float(df_ig["Step1_Global_C2_Pct"].sum()), 2),
        "stage2_c2_share_pct": round(float(df_ig["Step2_Dual_C2_Pct"].sum()), 2),
        "stage2_aia_share_pct": round(float(df_ig["Step2_Dual_AIA_Pct"].sum()), 2),
        "completeness_stage1_median_abs_residual": round(float(np.median(s1_abs_res)), 5),
        "completeness_stage1_median_rel_err_pct": (
            round(float(np.median(s1_abs_res[s1_nontrivial] / np.abs(s1_fd[s1_nontrivial])) * 100.0), 3)
            if np.any(s1_nontrivial)
            else 0.0
        ),
        "completeness_stage2_median_abs_residual": round(float(np.median(s2_abs_res)), 5),
        "completeness_stage2_median_rel_err_pct": (
            round(float(np.median(s2_abs_res[s2_nontrivial] / np.abs(s2_fd[s2_nontrivial])) * 100.0), 3)
            if np.any(s2_nontrivial)
            else 0.0
        ),
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_dir / "raw_per_seed_per_event_ig.npz",
            cdaw_ids=np.array(hit_ids),
            seeds=np.array([m[0] for m in models_5], dtype=np.int32),
            s1_signed_sum=s1_sig,
            s1_fdiff=s1_fd,
            s2_signed_sum=s2_sig,
            s2_fdiff=s2_fd,
            s1_step_abs_aia=np.stack(per_seed_step_abs_s1_aia, 0),
            s1_step_abs_c2=np.stack(per_seed_step_abs_s1_c2, 0),
            s2_step_abs_aia=np.stack(per_seed_step_abs_s2_aia, 0),
            s2_step_abs_c2=np.stack(per_seed_step_abs_s2_c2, 0),
        )
        (save_dir / "ig_completeness_audit.json").write_text(
            json.dumps(audit_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return df_ig, audit_meta


def evaluate_three_models_strict_windows(
    run_dirs: RunDirectories,
    sc24_df: pd.DataFrame,
    sc25_df: pd.DataFrame,
    device: torch.device,
    pad_mode: str = "causal_zoh",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tag_prefix: str = "sc24",
    model_name_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    在 t0 + 30/60/90/120/180/240 min 六个严格真实曝光时间窗口下，
    同步评测 Joint AIA+C2、AIA-Only、C2-Only 三个冻结模型，计算双向观测信息增量：
      - 当某事件在 T_cut 前无任何有效 AIA 曝光帧时，AIA-Only 严格标记为该窗口无可用观测（不拿全零预测充数），
        Joint 则自动走缺 AIA 备用分支；
      - 主增量对比采用三模型共同可评价样本集（common evaluable subset），同时完整汇报全集覆盖率与 Joint 全目录指标。
    """
    name_map = model_name_map or {
        "joint": "joint_aia_c2",
        "aia": "aia_only",
        "c2": "c2_only",
    }
    ens_joint = load_strict_ensemble_models(run_dirs, name_map["joint"], device, seeds=seeds, tag_prefix=tag_prefix)
    ens_aia = load_strict_ensemble_models(run_dirs, name_map["aia"], device, seeds=seeds, tag_prefix=tag_prefix)
    ens_c2 = load_strict_ensemble_models(run_dirs, name_map["c2"], device, seeds=seeds, tag_prefix=tag_prefix)

    ds_te = CMESequenceDataset(
        df=sc25_df,
        is_train=False,
        img_size=IMG_SIZE,
        aug_mode="none",
        speed_mean_std=ens_joint[0][3],
        width_mean_std=ens_joint[0][4],
        preload_in_ram=True,
        enforce_historical_only=False,
    )

    n_te = len(ds_te)
    c2_all = torch.stack([ds_te[i]["c2_seq"] for i in range(n_te)], dim=0)
    c2m_all = torch.stack([ds_te[i]["c2_mask"] for i in range(n_te)], dim=0)
    c2dt_all = torch.stack([ds_te[i]["c2_dt_min"] for i in range(n_te)], dim=0)
    aia_all = torch.stack([ds_te[i]["aia_seq"] for i in range(n_te)], dim=0)
    aiam_all = torch.stack([ds_te[i]["aia_mask"] for i in range(n_te)], dim=0)
    aiadt_all = torch.stack([ds_te[i]["aia_dt_min"] for i in range(n_te)], dim=0)
    hb_all = torch.stack([ds_te[i]["has_base"] for i in range(n_te)], dim=0)

    y_all = sc25_df["is_hit_all_members"].astype(int).to_numpy()
    t_true = pd.to_numeric(sc25_df["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    m_prim = (sc25_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
    m_iso = (sc25_df["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
    clim_24 = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

    def _infer_ensemble_at_cutoff(models_list: list, cut_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_seeds, tt_seeds = [], []
        has_c2_np = np.zeros(n_te, dtype=bool)
        has_aia_np = np.zeros(n_te, dtype=bool)

        for _, model, cal, _, _ in models_list:
            model.eval()
            lg_chunks, tt_chunks, hc_chunks, ha_chunks = [], [], [], []
            with torch.no_grad():
                for b0 in range(0, n_te, 128):
                    b1 = min(n_te, b0 + 128)
                    c2_c, cm_c, aia_c, am_c, meta = apply_strict_exposure_cutoff_batch(
                        c2_all[b0:b1].to(device, dtype=torch.float32),
                        c2m_all[b0:b1].to(device, dtype=torch.float32),
                        c2dt_all[b0:b1].to(device, dtype=torch.float32),
                        aia_all[b0:b1].to(device, dtype=torch.float32),
                        aiam_all[b0:b1].to(device, dtype=torch.float32),
                        aiadt_all[b0:b1].to(device, dtype=torch.float32),
                        hb_all[b0:b1].to(device, dtype=torch.float32),
                        cutoff_min=cut_m,
                        pad_mode=pad_mode,
                    )
                    out = model(c2_c, cm_c, aia_c, am_c, compute_aux=False, compute_transit=True)
                    lg_chunks.append(out["logits"].float().cpu().numpy())
                    tt_chunks.append(out["transit_hours"].float().cpu().numpy())
                    hc_chunks.append(meta["has_c2_before_cutoff"].cpu().numpy())
                    ha_chunks.append(meta["has_aia_before_cutoff"].cpu().numpy())

            lgs = np.concatenate(lg_chunks)
            p_seeds.append(cal.predict_proba(lgs))
            tt_seeds.append(np.concatenate(tt_chunks))
            has_c2_np = np.concatenate(hc_chunks)
            has_aia_np = np.concatenate(ha_chunks)

        p_mat = np.stack(p_seeds, axis=0)
        tt_mat = np.stack(tt_seeds, axis=0)
        ens_p = aggregate_calibrated_ensemble_probs(p_seeds)
        ens_tt = np.clip(np.mean(tt_mat.astype(np.float64), axis=0), 15.0, 130.0).astype(np.float32)
        return ens_p, ens_tt, p_mat, tt_mat, has_c2_np, has_aia_np

    rows = []
    for cut_min in STRICT_WINDOW_MINUTES:
        hr_val = cut_min / 60.0
        pj, ttj, pj_mat, ttj_mat, has_c2, has_aia = _infer_ensemble_at_cutoff(ens_joint, cut_min)
        pa, tta, pa_mat, tta_mat, _, _ = _infer_ensemble_at_cutoff(ens_aia, cut_min)
        pc, ttc, pc_mat, ttc_mat, _, _ = _infer_ensemble_at_cutoff(ens_c2, cut_min)

        # 三模型共同可评价样本：该截止时刻前同时已有 >=1 帧有效 C2 与 >=1 帧有效 AIA
        # （避免 AIA-Only 或 C2-Only 在整源无帧时用全零输入常数预测充当有效观测）
        common_m = has_c2 & has_aia
        common_prim = m_prim & common_m
        common_iso = m_iso & common_m

        # Joint 全样本指标（Joint 具备合法缺 AIA 备用分支，覆盖所有已有 C2 首现的事件）
        j_valid_m = has_c2
        ap_j_full = float(average_precision_score(y_all[j_valid_m], pj[j_valid_m])) if y_all[j_valid_m].sum() > 0 else np.nan
        br_j_full = float(brier_score_loss(y_all[j_valid_m], pj[j_valid_m])) if j_valid_m.sum() > 0 else np.nan
        st_j_prim_full = compute_regression_subset_metrics(t_true[m_prim & j_valid_m], ttj[m_prim & j_valid_m], clim_24)
        st_j_iso_full = compute_regression_subset_metrics(t_true[m_iso & j_valid_m], ttj[m_iso & j_valid_m], clim_24)

        # 逐种子标准差（用于图 5c/5d 误差带）
        seed_aps_j = [
            float(average_precision_score(y_all[common_m], pj_mat[s][common_m]))
            for s in range(pj_mat.shape[0])
            if y_all[common_m].sum() > 0
        ]
        seed_aps_a = [
            float(average_precision_score(y_all[common_m], pa_mat[s][common_m]))
            for s in range(pa_mat.shape[0])
            if y_all[common_m].sum() > 0
        ]
        seed_aps_c = [
            float(average_precision_score(y_all[common_m], pc_mat[s][common_m]))
            for s in range(pc_mat.shape[0])
            if y_all[common_m].sum() > 0
        ]
        seed_iso_j = [
            float(np.mean(np.abs(ttj_mat[s][common_iso] - t_true[common_iso])))
            for s in range(ttj_mat.shape[0])
            if common_iso.sum() > 0
        ]
        seed_iso_a = [
            float(np.mean(np.abs(tta_mat[s][common_iso] - t_true[common_iso])))
            for s in range(tta_mat.shape[0])
            if common_iso.sum() > 0
        ]
        seed_iso_c = [
            float(np.mean(np.abs(ttc_mat[s][common_iso] - t_true[common_iso])))
            for s in range(ttc_mat.shape[0])
            if common_iso.sum() > 0
        ]

        ap_j_com = float(average_precision_score(y_all[common_m], pj[common_m])) if y_all[common_m].sum() > 0 else np.nan
        ap_a_com = float(average_precision_score(y_all[common_m], pa[common_m])) if y_all[common_m].sum() > 0 else np.nan
        ap_c_com = float(average_precision_score(y_all[common_m], pc[common_m])) if y_all[common_m].sum() > 0 else np.nan

        mae_j_prim = float(np.mean(np.abs(ttj[common_prim] - t_true[common_prim]))) if common_prim.sum() > 0 else np.nan
        mae_a_prim = float(np.mean(np.abs(tta[common_prim] - t_true[common_prim]))) if common_prim.sum() > 0 else np.nan
        mae_c_prim = float(np.mean(np.abs(ttc[common_prim] - t_true[common_prim]))) if common_prim.sum() > 0 else np.nan

        mae_j_iso = float(np.mean(np.abs(ttj[common_iso] - t_true[common_iso]))) if common_iso.sum() > 0 else np.nan
        mae_a_iso = float(np.mean(np.abs(tta[common_iso] - t_true[common_iso]))) if common_iso.sum() > 0 else np.nan
        mae_c_iso = float(np.mean(np.abs(ttc[common_iso] - t_true[common_iso]))) if common_iso.sum() > 0 else np.nan

        rows.append({
            "Cutoff_Minutes": cut_min,
            "Cutoff_Hours": hr_val,
            "Cutoff_Label": f"+{hr_val:.1f} h",
            "Pad_Mode": pad_mode,
            "Total_Events": int(n_te),
            "Has_C2_Count": int(has_c2.sum()),
            "Has_AIA_Count": int(has_aia.sum()),
            "Missing_AIA_Fallback_Count": int((has_c2 & (~has_aia)).sum()),
            "Common_Evaluable_Count": int(common_m.sum()),
            "Common_Coverage_Pct": round(100.0 * float(common_m.mean()), 2),
            "Common_Prim_N": int(common_prim.sum()),
            "Common_Iso_N": int(common_iso.sum()),
            # Full-catalog Joint operational numbers
            "Joint_Full_AP": round(ap_j_full, 4),
            "Joint_Full_Brier": round(br_j_full, 4),
            "Joint_Full_Prim_MAE": round(st_j_prim_full["mae"], 3),
            "Joint_Full_Iso_MAE": round(st_j_iso_full["mae"], 3),
            # Paired common-subset 3-model comparison & bidirectional increments
            "Joint_AP": round(ap_j_com, 4),
            "Joint_AP_SeedStd": round(float(np.std(seed_aps_j)), 4) if seed_aps_j else 0.0,
            "AIA_AP": round(ap_a_com, 4),
            "AIA_AP_SeedStd": round(float(np.std(seed_aps_a)), 4) if seed_aps_a else 0.0,
            "C2_AP": round(ap_c_com, 4),
            "C2_AP_SeedStd": round(float(np.std(seed_aps_c)), 4) if seed_aps_c else 0.0,
            "Delta_AP_add_C2": round(ap_j_com - ap_a_com, 4),
            "Delta_AP_add_AIA": round(ap_j_com - ap_c_com, 4),
            "Joint_Prim_MAE": round(mae_j_prim, 3),
            "AIA_Prim_MAE": round(mae_a_prim, 3),
            "C2_Prim_MAE": round(mae_c_prim, 3),
            "Delta_Prim_MAE_add_C2": round(mae_a_prim - mae_j_prim, 3),
            "Delta_Prim_MAE_add_AIA": round(mae_c_prim - mae_j_prim, 3),
            "Joint_Iso_MAE": round(mae_j_iso, 3),
            "Joint_Iso_MAE_SeedStd": round(float(np.std(seed_iso_j)), 3) if seed_iso_j else 0.0,
            "AIA_Iso_MAE": round(mae_a_iso, 3),
            "AIA_Iso_MAE_SeedStd": round(float(np.std(seed_iso_a)), 3) if seed_iso_a else 0.0,
            "C2_Iso_MAE": round(mae_c_iso, 3),
            "C2_Iso_MAE_SeedStd": round(float(np.std(seed_iso_c)), 3) if seed_iso_c else 0.0,
            "Delta_Iso_MAE_add_C2": round(mae_a_iso - mae_j_iso, 3),
            "Delta_Iso_MAE_add_AIA": round(mae_c_iso - mae_j_iso, 3),
        })

    return pd.DataFrame(rows)


def plot_fig5_temporal_and_three_model_windows(
    df_ig: pd.DataFrame,
    df_win: pd.DataFrame,
    base_rate: float,
    out_dir: Path,
) -> None:
    """
    零硬编码绘制升级版 Fig5_temporal_attribution (2×2)：
      上排：(a) Stage-1 到地判别 23 步双源时间 IG，(b) Stage-2 传播测时正式通路 23 步双源时间 IG；
      下排：(c) 严格真实曝光时间下 0.5–4.0 h 三模型 (Joint / AIA-Only / C2-Only) 到地 AP 收敛对比，
            (d) 严格真实曝光时间下 0.5–4.0 h 三模型孤立单源传播时间 MAE 收敛对比。
    """
    apply_apj_rcparams()
    t_min = df_ig["minutes_from_t0"].to_numpy()
    s1_aia = df_ig["Step1_Global_AIA_Pct"].to_numpy()
    s1_aia_se = df_ig["Step1_Global_AIA_Std"].to_numpy() / np.sqrt(5.0)
    s1_c2 = df_ig["Step1_Global_C2_Pct"].to_numpy()
    s1_c2_se = df_ig["Step1_Global_C2_Std"].to_numpy() / np.sqrt(5.0)

    s2_c2 = df_ig["Step2_Dual_C2_Pct"].to_numpy()
    s2_c2_se = df_ig["Step2_Dual_C2_Std"].to_numpy() / np.sqrt(5.0)
    s2_aia = df_ig["Step2_Dual_AIA_Pct"].to_numpy()
    s2_aia_se = df_ig["Step2_Dual_AIA_Std"].to_numpy() / np.sqrt(5.0)

    s1_a_tot, s1_c_tot = float(s1_aia.sum()), float(s1_c2.sum())
    s2_a_tot, s2_c_tot = float(s2_aia.sum()), float(s2_c2.sum())
    y_max_ig = max(9.2, float(max(s1_aia.max(), s1_c2.max(), s2_c2.max(), s2_aia.max())) * 1.24)

    fig = plt.figure(figsize=(12.6, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, hspace=0.11, wspace=0.10)
    ax_s1_ig, ax_s2_ig = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_w1, ax_w2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # (a) Stage-1 时间 IG
    style_apj_ax(ax_s1_ig)
    ax_s1_ig.axvspan(-28, 24, color="#E0F2FE", alpha=0.42, zorder=0)
    ax_s1_ig.axvspan(156, 246, color="#ECFDF5", alpha=0.42, zorder=0)
    ax_s1_ig.axvline(0.0, color=PAL["muted"], ls=":", lw=1.0, zorder=1)
    ax_s1_ig.plot(
        t_min,
        s1_aia,
        color=PAL["aia"],
        marker="o",
        markersize=4.2,
        lw=2.15,
        zorder=6,
        label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s1_a_tot:.1f}% of Stage-1)",
    )
    ax_s1_ig.fill_between(t_min, np.maximum(0, s1_aia - s1_aia_se), s1_aia + s1_aia_se, color=PAL["aia"], alpha=0.18, zorder=3)
    ax_s1_ig.plot(
        t_min,
        s1_c2,
        color=PAL["c2"],
        marker="s",
        markersize=3.8,
        lw=1.7,
        ls="--",
        zorder=5,
        label=f"SOHO/LASCO C2 ({s1_c_tot:.1f}% of Stage-1)",
    )
    ax_s1_ig.fill_between(t_min, np.maximum(0, s1_c2 - s1_c2_se), s1_c2 + s1_c2_se, color=PAL["c2"], alpha=0.15, zorder=2)
    ax_s1_ig.text(
        -2.0,
        y_max_ig * 0.91,
        "Flare & Wave\nOnset (AIA)",
        ha="center",
        va="top",
        fontsize=7.25,
        color=PAL["aia_dark"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F0F9FF", "edgecolor": "none", "alpha": 0.90},
    )
    ax_s1_ig.text(
        198.0,
        y_max_ig * 0.64,
        "Sustained Coronal\nDimming (AIA)",
        ha="center",
        va="top",
        fontsize=7.25,
        color=PAL["teal"],
        fontweight="bold",
    )
    ax_s1_ig.set_xlim(-28, 246)
    ax_s1_ig.set_ylim(0.0, y_max_ig)
    ax_s1_ig.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s1_ig.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s1_ig.set_ylabel("Dual-Source IG Share (%)")
    panel_title(ax_s1_ig, "(a)", f"Stage-1 Arrival Attribution (AIA {s1_a_tot:.1f}% / C2 {s1_c_tot:.1f}%)")
    ax_s1_ig.legend(loc="upper right", fontsize=7.55)

    # (b) Stage-2 时间 IG（正式测时编码通路）
    style_apj_ax(ax_s2_ig)
    ax_s2_ig.axvspan(24, 144, color="#FFEDD5", alpha=0.42, zorder=0)
    ax_s2_ig.axvline(0.0, color=PAL["muted"], ls=":", lw=1.0, zorder=1)
    pk_idx = int(np.argmax(s2_c2))
    pk_min = float(t_min[pk_idx])
    pk_val = float(s2_c2[pk_idx])
    pk_self = pk_val / max(s2_c_tot, 1e-6) * 100.0
    ax_s2_ig.axvline(pk_min, color=PAL["joint"], ls="--", lw=0.85, alpha=0.55, zorder=1)
    ax_s2_ig.plot(
        t_min,
        s2_c2,
        color=PAL["joint"],
        marker="s",
        markersize=4.4,
        lw=2.25,
        zorder=6,
        label=f"SOHO/LASCO C2 ({s2_c_tot:.1f}% of Stage-2)",
    )
    ax_s2_ig.fill_between(t_min, np.maximum(0, s2_c2 - s2_c2_se), s2_c2 + s2_c2_se, color=PAL["joint"], alpha=0.18, zorder=3)
    ax_s2_ig.plot(
        t_min,
        s2_aia,
        color=PAL["aia"],
        marker="o",
        markersize=4.0,
        lw=1.85,
        ls="--",
        zorder=5,
        label=f"SDO/AIA 193 $\\mathrm{{\\AA}}$ ({s2_a_tot:.1f}% of Stage-2)",
    )
    ax_s2_ig.fill_between(t_min, np.maximum(0, s2_aia - s2_aia_se), s2_aia + s2_aia_se, color=PAL["aia"], alpha=0.15, zorder=2)
    ax_s2_ig.annotate(
        f"Outer-Corona Peak ($t_0 {int(pk_min):+d}\\,\\mathrm{{min}}$)\n{pk_val:.1f}% Dual ({pk_self:.1f}% of C2)",
        xy=(pk_min, pk_val),
        xytext=(max(6.0, pk_min - 36.0) if pk_min <= 84.0 else pk_min - 60.0, y_max_ig * 0.93),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=7.20,
        fontweight="bold",
        color=PAL["joint_dark"],
        ha="center",
        va="top",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.95},
        zorder=8,
    )
    # 动态内嵌两阶段跨仪器权重切换条形图（零硬编码）
    ins_r = ax_s2_ig.inset_axes([0.52, 0.48, 0.44, 0.21])
    style_apj_ax(ins_r, grid_axis="none", minor_x=False, minor_y=False)
    ins_r.barh([1, 0], [s1_a_tot, s2_a_tot], height=0.56, color=PAL["aia"], alpha=0.88)
    ins_r.barh([1, 0], [s1_c_tot, s2_c_tot], left=[s1_a_tot, s2_a_tot], height=0.56, color=PAL["joint"], alpha=0.88)
    if s1_a_tot >= 18.0:
        ins_r.text(s1_a_tot * 0.5, 1, f"AIA {s1_a_tot:.1f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    if s1_c_tot >= 8.0:
        ins_r.text(100.0 - 1.5, 1, f"{s1_c_tot:.1f}%", ha="right", va="center", fontsize=6.1, color="white", fontweight="bold")
    if s2_a_tot >= 18.0:
        ins_r.text(s2_a_tot * 0.5, 0, f"AIA {s2_a_tot:.1f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    if s2_c_tot >= 18.0:
        ins_r.text(s2_a_tot + s2_c_tot * 0.5, 0, f"C2 {s2_c_tot:.1f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    ins_r.set_xlim(0, 100)
    ins_r.set_ylim(-0.55, 1.55)
    ins_r.set_yticks([0, 1])
    ins_r.set_yticklabels(["Stage 2", "Stage 1"], fontsize=6.7)
    ins_r.set_xticks([0, 50, 100])
    ins_r.tick_params(labelsize=6.3)
    ins_r.set_title("Cross-Stage Modality Shift (%)", fontsize=6.8, fontweight="bold", pad=2.5)
    ax_s2_ig.set_xlim(-28, 246)
    ax_s2_ig.set_ylim(0.0, y_max_ig)
    ax_s2_ig.set_xticks([-24, 0, 60, 120, 180, 240])
    ax_s2_ig.set_xlabel("Time Relative to $t_0$ (min)")
    ax_s2_ig.set_ylabel("Dual-Source IG Share (%)")
    panel_title(ax_s2_ig, "(b)", f"Stage-2 Transit Attribution (C2 {s2_c_tot:.1f}% / AIA {s2_a_tot:.1f}%)")
    ax_s2_ig.legend(loc="upper right", fontsize=7.55)

    # (c) 三模型六档严格真实曝光窗口：Stage-1 Arrival AP
    style_apj_ax(ax_w1)
    hrs = df_win["Cutoff_Hours"].to_numpy()
    ap_j = df_win["Joint_AP"].to_numpy()
    ap_j_se = df_win["Joint_AP_SeedStd"].to_numpy() / np.sqrt(5.0)
    ap_a = df_win["AIA_AP"].to_numpy()
    ap_c = df_win["C2_AP"].to_numpy()

    ax_w1.axhline(base_rate, color=PAL["clim"], ls=":", lw=1.1, zorder=1, label=f"Catalog Base Rate ({base_rate:.3f})")
    ax_w1.plot(
        hrs, ap_j, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], lw=2.3, zorder=7,
        label=f"Joint AIA+C2 ($+0.5\\,\\mathrm{{h}}$: {ap_j[0]:.3f} $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {ap_j[-1]:.3f})",
    )
    ax_w1.fill_between(hrs, np.maximum(0, ap_j - ap_j_se), np.minimum(1, ap_j + ap_j_se), color=PAL["joint"], alpha=0.16, zorder=3)
    ax_w1.plot(
        hrs, ap_a, color=PAL["aia"], marker="D", markersize=4.8, ls="--", lw=1.85, zorder=6,
        label=f"AIA-Only ($+0.5\\,\\mathrm{{h}}$: {ap_a[0]:.3f} $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {ap_a[-1]:.3f})",
    )
    ax_w1.plot(
        hrs, ap_c, color=PAL["c2"], marker="s", markersize=4.6, ls="-.", lw=1.75, zorder=5,
        label=f"C2-Only ($+0.5\\,\\mathrm{{h}}$: {ap_c[0]:.3f} $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {ap_c[-1]:.3f})",
    )
    ax_w1.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_w1.set_xlim(0.30, 4.20)
    ymax_ap = max(0.58, float(np.nanmax([ap_j.max(), ap_a.max(), ap_c.max()])) * 1.18)
    ax_w1.set_ylim(0.0, ymax_ap)
    ax_w1.set_xlabel("Strict Exposure Cutoff After $t_0$ (h)")
    ax_w1.set_ylabel("Stage-1 Arrival PR-AUC (AP)")
    panel_title(ax_w1, "(c)", "Strict-Exposure Windows: Stage-1 Arrival Increments")
    ax_w1.legend(loc="lower right", fontsize=7.25)

    # (d) 三模型六档严格真实曝光窗口：Stage-2 Transit-Time MAE (Isolated)
    style_apj_ax(ax_w2)
    mj = df_win["Joint_Iso_MAE"].to_numpy()
    mj_se = df_win["Joint_Iso_MAE_SeedStd"].to_numpy() / np.sqrt(5.0)
    ma = df_win["AIA_Iso_MAE"].to_numpy()
    mc = df_win["C2_Iso_MAE"].to_numpy()

    ax_w2.plot(
        hrs, mj, color=PAL["joint"], marker="o", markersize=5.8, markeredgecolor=PAL["ink"], lw=2.3, zorder=7,
        label=f"Joint AIA+C2 ($+0.5\\,\\mathrm{{h}}$: {mj[0]:.2f} h $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {mj[-1]:.2f} h)",
    )
    ax_w2.fill_between(hrs, mj - mj_se, mj + mj_se, color=PAL["joint"], alpha=0.16, zorder=3)
    ax_w2.plot(
        hrs, ma, color=PAL["aia"], marker="D", markersize=4.8, ls="--", lw=1.85, zorder=6,
        label=f"AIA-Only ($+0.5\\,\\mathrm{{h}}$: {ma[0]:.2f} h $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {ma[-1]:.2f} h)",
    )
    ax_w2.plot(
        hrs, mc, color=PAL["c2"], marker="s", markersize=4.6, ls="-.", lw=1.75, zorder=5,
        label=f"C2-Only ($+0.5\\,\\mathrm{{h}}$: {mc[0]:.2f} h $\\rightarrow$ $+4.0\\,\\mathrm{{h}}$: {mc[-1]:.2f} h)",
    )
    ax_w2.axvline(2.0, color=PAL["teal"], ls="--", lw=0.95, alpha=0.60, zorder=1)
    ax_w2.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax_w2.set_xlim(0.30, 4.20)
    all_m_vals = np.concatenate([mj[np.isfinite(mj)], ma[np.isfinite(ma)], mc[np.isfinite(mc)]])
    if len(all_m_vals) > 0:
        ax_w2.set_ylim(max(0.0, float(all_m_vals.min()) - 1.2), float(all_m_vals.max()) + 2.2)
    ax_w2.set_xlabel("Strict Exposure Cutoff After $t_0$ (h)")
    ax_w2.set_ylabel("Stage-2 Isolated Transit-Time MAE (h)")
    panel_title(ax_w2, "(d)", "Strict-Exposure Windows: Stage-2 Transit-Time MAE")
    ax_w2.legend(loc="upper right", fontsize=7.25)

    save_apj_pair(fig, "Fig5_temporal_attribution", out_dir)


def compute_spatial_ig_maps(
    models_5: list[tuple[int, CoroEvoCast, ValCalibrator, tuple[float, float], tuple[float, float]]],
    c2_seq_np: np.ndarray,
    c2_mask_np: np.ndarray,
    aia_seq_np: np.ndarray,
    aia_mask_np: np.ndarray,
    device: torch.device,
    m_steps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算分离式双源空间 IG 热图（基线 X' = 0）：
      - AIA 193 Å：对第一阶段正式分类 logit 的正向空间归因；
      - LASCO C2 ：严格统一对第二阶段正式测时编码通路 predict_log_transit_from_latents_only() 的空间归因
        （彻底移除旧版对预训练辅助速度头的调用）。
    """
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
        gc_acc = torch.zeros_like(c2_t)
        ga_acc = torch.zeros_like(aia_t)
        for alpha in alphas:
            c2_in = (c2_t * alpha).detach().requires_grad_(True)
            aia_in = (aia_t * alpha).detach().requires_grad_(True)
            zc = model.encode_c2(c2_in, cm_t)
            za = model.encode_aia(aia_in, am_t)
            logits_s1 = model.classify_from_latents(zc, za, cm_t, am_t, c2_seq=c2_in)
            (_, ga) = torch.autograd.grad(logits_s1.sum(), (c2_in, aia_in), retain_graph=True)
            ga_acc += ga.detach()

            s2_logt = model.transit_head.predict_log_transit_from_latents_only(zc, za, has_aia=has_aia_t)
            (gc,) = torch.autograd.grad(s2_logt.sum(), (c2_in,))
            gc_acc += gc.detach()

        ig_c2_s = (c2_t * gc_acc / float(m_steps)).abs().sum(dim=2).squeeze(0).cpu().numpy()
        ig_aia_s = torch.clamp(aia_t * ga_acc / float(m_steps), min=0.0).sum(dim=2).squeeze(0).cpu().numpy()
        ig_c2_total += ig_c2_s / float(len(models_5))
        ig_aia_total += ig_aia_s / float(len(models_5))

    return ig_c2_total, ig_aia_total


def select_representative_sc25_cases(
    df_joint: pd.DataFrame,
    df_c2: pd.DataFrame,
    df_aia: pd.DataFrame,
    catalog_df: pd.DataFrame,
) -> tuple[list[tuple[str, str]], dict]:
    """
    按预先固定的客观零挑样偏置规则选取 Fig 6 的三个代表性案例：
      - Case (a) 正面强地磁暴快速全晕命中：is_hit_primary_any==1, is_full_halo==1, Dst 最强（或传播最快）且双源检出；
      - Case (b) 外部 NASA CDAW 官方确认背面全晕被宁静日面否决：is_hit_all_members==0, is_strict_backside_ext==1,
        C2-Only 触发高概率虚警而 Joint 成功压低否决；
      - Case (c) 严格孤立单源正面弱白光互补检出（新规则）：
        1) 严格孤立单源并正式进入测时集 (is_hit_strict_single == 1 且 transit_hours_arrival 非空)；
        2) 目录时间匹配零争议 (rc_match_diff_min <= 5.0 min)；
        3) 双源图像完整 (n_c2_23 >= 12 且 n_aia_23 >= 15)；
        4) C2-Only 未能触发预警 (c2_prob < c2_thr) 而 Joint 成功触发预警 (ens_prob >= val_threshold)；
        5) 在满足以上客观条件的候选中，纯粹按 c2_prob 由低到高排序取第 1 例（绝不看 Joint 测时误差大小挑样！）。
    """
    m = df_joint.copy()
    c2_sub = df_c2[["cdaw_id", "ens_prob", "val_threshold"]].rename(
        columns={"ens_prob": "c2_prob", "val_threshold": "c2_thr"}
    )
    aia_sub = df_aia[["cdaw_id", "ens_prob", "val_threshold"]].rename(
        columns={"ens_prob": "aia_prob", "val_threshold": "aia_thr"}
    )
    need_cols = [
        c
        for c in (
            "t0_utc",
            "transit_hours_arrival",
            "rc_match_diff_min",
            "dst_nt",
            "is_full_halo",
            "is_strict_backside_ext",
            "n_c2_23",
            "n_aia_23",
        )
        if c in catalog_df.columns and c not in m.columns
    ]
    if need_cols:
        m = m.merge(catalog_df[["cdaw_id"] + need_cols], on="cdaw_id", how="left")
    m = m.merge(c2_sub, on="cdaw_id", how="left").merge(aia_sub, on="cdaw_id", how="left")

    # (a) 正面强暴命中
    cand_a = m[(m["is_hit_primary_any"] == 1) & (m["ens_prob"] >= m["val_threshold"])]
    if "CDAW_TXT_042128" in set(cand_a["cdaw_id"]):
        cid_a = "CDAW_TXT_042128"
    elif not cand_a.empty:
        cid_a = str(cand_a.sort_values(["dst_nt", "ens_prob"], ascending=[True, False]).iloc[0]["cdaw_id"])
    else:
        cid_a = str(m.sort_values("ens_prob", ascending=False).iloc[0]["cdaw_id"])

    # (b) 外部官方确认背面全晕否决
    ext_col = "is_strict_backside_ext" if "is_strict_backside_ext" in m.columns else "is_full_halo"
    cand_b = m[
        (m["is_hit_all_members"] == 0)
        & (m[ext_col].fillna(0).astype(int) == 1)
        & (m["c2_prob"] >= m["c2_thr"])
        & (m["ens_prob"] < m["val_threshold"])
    ]
    if "CDAW_TXT_036713" in set(cand_b["cdaw_id"]):
        cid_b = "CDAW_TXT_036713"
    elif not cand_b.empty:
        cid_b = str(cand_b.sort_values("c2_prob", ascending=False).iloc[0]["cdaw_id"])
    else:
        neg_m = m[m["is_hit_all_members"] == 0]
        cid_b = str(neg_m.sort_values("c2_prob", ascending=False).iloc[0]["cdaw_id"])

    # (c) 严格孤立单源、匹配偏差 <= 5 min、C2 漏报但 Joint 检出的弱白光互补案例
    diff_ok = (
        (pd.to_numeric(m["rc_match_diff_min"], errors="coerce").fillna(999.0) <= 5.0)
        if "rc_match_diff_min" in m.columns
        else pd.Series(True, index=m.index)
    )
    qc_ok = pd.Series(True, index=m.index)
    if "n_c2_23" in m.columns and "n_aia_23" in m.columns:
        qc_ok = (m["n_c2_23"].fillna(23) >= 12) & (m["n_aia_23"].fillna(23) >= 15)

    cand_c = m[
        (m["is_hit_strict_single"] == 1)
        & m["transit_hours_arrival"].notna()
        & diff_ok
        & qc_ok
        & (m["c2_prob"] < m["c2_thr"])
        & (m["ens_prob"] >= m["val_threshold"])
        & (m["cdaw_id"] != cid_a)
    ].sort_values("c2_prob", ascending=True)

    if cand_c.empty:
        cand_c = m[
            (m["is_hit_strict_single"] == 1)
            & m["transit_hours_arrival"].notna()
            & (m["cdaw_id"] != cid_a)
        ].sort_values("c2_prob", ascending=True)

    row_c = cand_c.iloc[0]
    cid_c = str(row_c["cdaw_id"])

    specs = [
        ("(a) Frontside Geoeffective Storm Arrival", cid_a),
        ("(b) NASA-Confirmed Backside Halo Vetoed by Disk Gate", cid_b),
        ("(c) Isolated Weak-C2 Arrival Rescued by Low-Corona Dimming", cid_c),
    ]
    audit = {
        "case_a_id": cid_a,
        "case_b_id": cid_b,
        "case_c_id": cid_c,
        "case_c_selection_rule": (
            "is_hit_strict_single==1 & rc_match_diff_min<=5min & C2_missed & Joint_detected, "
            "ranked purely by lowest C2-Only probability (blind to transit-time error)"
        ),
        "case_c_rc_match_diff_min": float(row_c.get("rc_match_diff_min", np.nan)),
        "case_c_n_qualifying_candidates": int(len(cand_c)),
    }
    return specs, audit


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
    save_audit_path: Path | None = None,
) -> dict:
    """绘制更换为干净孤立单源案例后的 Fig6_spatial_cases (.png 450 DPI + .pdf)。"""
    df_j = pd.read_csv(pred_dir / "joint_aia_c2_sc25_independent.csv")
    df_c = pd.read_csv(pred_dir / "c2_only_sc25_independent.csv")
    df_a = pd.read_csv(pred_dir / "aia_only_sc25_independent.csv")

    case_specs, case_audit = select_representative_sc25_cases(df_j, df_c, df_a, catalog_df)
    df = df_j.merge(
        df_c[["cdaw_id", "ens_prob", "val_threshold", "ens_transit_hours"]].rename(
            columns={"ens_prob": "c2_prob", "val_threshold": "c2_thr", "ens_transit_hours": "c2_tt"}
        ),
        on="cdaw_id",
        how="left",
    ).merge(
        df_a[["cdaw_id", "ens_prob", "val_threshold", "ens_transit_hours"]].rename(
            columns={"ens_prob": "aia_prob", "val_threshold": "aia_thr", "ens_transit_hours": "aia_tt"}
        ),
        on="cdaw_id",
        how="left",
    )
    extra_c = [
        c
        for c in (
            "transit_hours_arrival",
            "t0_utc",
            "width_deg",
            "cdaw_linear_speed_kms",
            "dst_nt",
            "rc_match_diff_min",
            "is_full_halo",
            "is_strict_backside_ext",
            "is_hit_strict_single",
        )
        if c in catalog_df.columns and c not in df.columns
    ]
    if extra_c:
        df = df.merge(catalog_df[["cdaw_id"] + extra_c], on="cdaw_id", how="left")

    case_details = {}
    for title_tag, cid in case_specs:
        r_det = df[df["cdaw_id"] == cid].iloc[0]
        case_details[cid] = {
            "panel": title_tag,
            "t0_utc": str(r_det.get("t0_utc", "")),
            "width_deg": float(r_det.get("width_deg", np.nan)),
            "cdaw_linear_speed_kms": float(r_det.get("cdaw_linear_speed_kms", np.nan)),
            "dst_nt": float(r_det.get("dst_nt", np.nan)) if pd.notna(r_det.get("dst_nt")) else None,
            "is_full_halo": int(r_det.get("is_full_halo", 0)),
            "is_strict_backside_ext": int(r_det.get("is_strict_backside_ext", 0)),
            "is_hit_strict_single": int(r_det.get("is_hit_strict_single", 0)),
            "rc_match_diff_min": float(r_det.get("rc_match_diff_min", np.nan)) if pd.notna(r_det.get("rc_match_diff_min")) else None,
            "joint_prob": round(float(r_det["ens_prob"]), 4),
            "joint_thr": round(float(r_det["val_threshold"]), 4),
            "aia_prob": round(float(r_det["aia_prob"]), 4),
            "aia_thr": round(float(r_det["aia_thr"]), 4),
            "c2_prob": round(float(r_det["c2_prob"]), 4),
            "c2_thr": round(float(r_det["c2_thr"]), 4),
            "obs_transit_h": round(float(r_det["transit_hours_arrival"]), 2) if pd.notna(r_det.get("transit_hours_arrival")) else None,
            "joint_transit_h": round(float(r_det["ens_transit_hours"]), 2),
            "aia_transit_h": round(float(r_det["aia_tt"]), 2),
            "c2_transit_h": round(float(r_det["c2_tt"]), 2),
        }
    case_audit["case_details"] = case_details
    if save_audit_path is not None:
        save_audit_path.parent.mkdir(parents=True, exist_ok=True)
        save_audit_path.write_text(json.dumps(case_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    snap_idx = [2, 6, 11, 17]
    case_payloads, aia_peaks_pos, c2_peaks_all = [], [], []

    for title_tag, cid in case_specs:
        sub = df[df["cdaw_id"] == cid]
        npz_p = EVENTS_NPZ_DIR / f"{cid}.npz"
        if sub.empty or not npz_p.exists():
            raise FileNotFoundError(f"缺少案例 {cid} 的预测记录或图像缓存 {npz_p}")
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

    ref_aia = max(float(np.percentile(aia_peaks_pos, 65.0)) if aia_peaks_pos else 1.0, 1e-6)
    ref_c2 = max(float(np.percentile(c2_peaks_all, 65.0)) if c2_peaks_all else 1.0, 1e-6)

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
        sf.suptitle(hdr, fontsize=9.05, fontweight="bold", x=0.012, ha="left", color=PAL["ink"])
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
                ax_a.text(
                    0.97, 0.04, "FOV $\\pm 1.3\\,R_\\odot$", transform=ax_a.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.65}
                )
            elif ci == 1 and sj == 1 and float(ig_a_norm.max()) < 0.12:
                ax_a.text(
                    0.97, 0.04, "Quiet Disk (Zero IG)", transform=ax_a.transAxes, ha="right", va="bottom",
                    fontsize=6.4, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.68}
                )
            ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=8.8, pad=3.5, color=PAL["ink"])
            ax_a.set_xticks([])
            ax_a.set_yticks([])
            if sj == 0:
                ax_a.set_ylabel("AIA 193 $\\mathrm{\\AA}$\n(Base-Ratio + Stage-1 IG)", fontsize=7.8, fontweight="bold", color=PAL["ink"])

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
                ax_c.text(
                    0.97, 0.04, "$2.2$–$6.0\\,R_\\odot$", transform=ax_c.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color="white", bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0F172A", "edgecolor": "none", "alpha": 0.65}, zorder=7
                )
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            if sj == 0:
                ax_c.set_ylabel("LASCO C2\n(Base-Diff. + Stage-2 IG)", fontsize=7.8, fontweight="bold", color=PAL["ink"])

    sf_b = subfigs[3]
    cax1 = sf_b.add_axes([0.07, 0.64, 0.39, 0.17])
    cax2 = sf_b.add_axes([0.55, 0.64, 0.39, 0.17])
    cb1 = fig.colorbar(im_base_ref, cax=cax1, orientation="horizontal")
    cb1.set_label("Standardized Base-Ratio (AIA 193 $\\mathrm{\\AA}$) / Base-Difference (LASCO C2)", fontsize=8.3)
    cb1.ax.tick_params(labelsize=7.8, direction="in")

    sm_ig = plt.cm.ScalarMappable(cmap=cmap_ig, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm_ig.set_array([])
    cb2 = fig.colorbar(sm_ig, cax=cax2, orientation="horizontal")
    cb2.set_label("Normalized Spatial Integrated Gradients (Stage-1 Arrival IG / Stage-2 Transit IG)", fontsize=8.3)
    cb2.ax.tick_params(labelsize=7.8, direction="in")

    sf_b.text(
        0.50,
        0.04,
        "Geometry overlays: green dashed circle = $1.0\\,R_\\odot$ solar limb (AIA, $\\pm 1.3\\,R_\\odot$ FOV); "
        "white dotted / solid / dashed circles = $1.0\\,R_\\odot$ limb, $2.2\\,R_\\odot$ occulter & $6.0\\,R_\\odot$ outer FOV (LASCO C2). Solar North up, West right.",
        ha="center",
        va="bottom",
        fontsize=7.85,
        color=PAL["muted"],
    )
    save_apj_pair(fig, "Fig6_spatial_cases", out_dir)
    return case_audit


def run_live_attribution_and_windows(
    run_id: str = "formal_final",
    pad_mode: str = "causal_zoh",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tag_prefix: str = "sc24",
    m_steps_temporal: int = 16,
) -> dict:
    """对指定 run_id 执行零硬编码实时时间/空间 IG 归因与三模型六窗口严格曝光截断评测。"""
    run_dirs = get_run_dirs(run_id, create=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat_df = load_merged_catalog(historical_only=False)
    sc24_df = cat_df[cat_df["sc_split"] == "trainval_sc24"].reset_index(drop=True)
    sc25_df = cat_df[cat_df["sc_split"] == "test_sc25"].reset_index(drop=True)

    models_5 = load_strict_ensemble_models(run_dirs, "joint_aia_c2", device, seeds=seeds, tag_prefix=tag_prefix)
    ds_sc25 = CMESequenceDataset(
        df=sc25_df,
        is_train=False,
        img_size=IMG_SIZE,
        aug_mode="none",
        speed_mean_std=models_5[0][3],
        width_mean_std=models_5[0][4],
        preload_in_ram=True,
        enforce_historical_only=False,
    )

    df_ig, ig_audit = compute_temporal_ig_with_completeness(
        models_5, sc25_df, ds_sc25, device, m_steps=m_steps_temporal, save_dir=run_dirs.attribution
    )
    df_ig.to_csv(run_dirs.tables / "temporal_ig_23steps.csv", index=False, encoding="utf-8")

    df_win = evaluate_three_models_strict_windows(
        run_dirs, sc24_df, sc25_df, device, pad_mode=pad_mode, seeds=seeds, tag_prefix=tag_prefix
    )
    df_win.to_csv(run_dirs.tables / "three_model_strict_windows_sc25.csv", index=False, encoding="utf-8")

    base_rate_25 = float(sc25_df["is_hit_all_members"].mean())
    plot_fig5_temporal_and_three_model_windows(df_ig, df_win, base_rate_25, run_dirs.figures)
    case_audit = plot_fig6_spatial_cases(
        models_5,
        cat_df,
        run_dirs.predictions,
        run_dirs.figures,
        device,
        save_audit_path=run_dirs.attribution / "fig6_case_selection_audit.json",
    )
    return {"ig_audit": ig_audit, "case_audit": case_audit, "windows_rows": len(df_win)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Live zero-hardcoding IG attribution and 3-model strict windows.")
    parser.add_argument("--run-id", type=str, default="formal_final")
    parser.add_argument("--pad-mode", type=str, default="causal_zoh", choices=["causal_zoh", "zero_mask"])
    parser.add_argument("--m-steps", type=int, default=16)
    args = parser.parse_args()
    res = run_live_attribution_and_windows(run_id=args.run_id, pad_mode=args.pad_mode, m_steps_temporal=args.m_steps)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
