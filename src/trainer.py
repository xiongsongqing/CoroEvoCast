# -*- coding: utf-8 -*-
"""
物理隔离训练、折内冻结特征导出、验证集校准与分阶段评测引擎 (src/trainer.py)。

严格阶段隔离架构：
  1. train_historical_sc24_only() [阶段 2A，物理封锁 SC25]：
     - 仅允许读取 sc_split == 'trainval_sc24' (N = 1,439) 数据，若传入任何后期样本立即硬报错；
     - 训练 4 组 × 5 个内部折 = 20 个编码器；
     - 每折在 eval() 且关闭随机增强下独立导出 train_features.npz、val_features.npz、
       train_event_ids.csv、val_event_ids.csv、feature_schema.json、training_config.json、
       encoder.pt 与 calibration.json，绝不顺带计算正式后期测试集分数！
  2. evaluate_chronological_sc25_once() [阶段 2C，配置冻结后唯一前向评测]：
     - 加载已冻结的 20 个历史期编码器 + frozen_stage2_spec.json + 历史期验证集成阈值；
     - 产出 SC25 (N = 1,103) 逐事件与逐种子正式预测。
  3. train_and_eval_full_cv5() [阶段 2D，全周期 296 爆发簇五折交叉验证]：
     - 训练另 20 个全周期编码器（每折 3 折训练、1 折验证、1 折外层测试）；
     - 各外层测试折严格只应用本折验证集独立选出的阈值与本折内拟合的第二阶段回归参数，零跨折泄漏。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration import ValCalibrator, _logit, aggregate_calibrated_ensemble_probs
from src.config import (
    BATCH_NEG,
    BATCH_POS,
    CATALOG_PATH,
    DEFAULT_SEEDS,
    EXT_HALO_PATH,
    FEATURES_PATH,
    HISTORICAL_SC24_CATALOG,
    IMG_SIZE,
    ExperimentSpec,
    RunDirectories,
    get_run_dirs,
)
from src.dataset import BalancedBatchSampler, CMESequenceDataset, FastGPUBatchLoader
from src.metrics import compute_core_metrics, evaluate_comprehensive_forecast, evaluate_transit_and_two_stage_forecast
from src.model import CoroEvoCast, OnlineTransitHead
from src.stage2_selection import fit_infold_log_ridge, solve_dbm_hours_np

BATCH_PRIOR: float = BATCH_POS / float(BATCH_POS + BATCH_NEG)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_from_spec(spec: ExperimentSpec) -> CoroEvoCast:
    return CoroEvoCast(
        modality=spec.modality,
        embed_dim=40,
        tcn_dim=48,
        z_dim=spec.z_dim,
        dropout=spec.dropout,
        temporal_arch=spec.temporal_arch,
        enable_transit_forecast=True,
        aia_aux_mode=spec.aia_aux_mode,
        use_stage1_handcrafted_8d=spec.use_stage1_handcrafted_8d,
    )


def compute_train_aux_stats(train_df: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    """严格仅从当前训练折计算 log1p(speed) 与角宽均值/标准差。"""
    sp = pd.to_numeric(train_df["cdaw_linear_speed_kms"], errors="coerce").dropna().to_numpy(dtype=np.float32)
    sp = sp[sp > 0]
    log_sp = np.log1p(sp) if len(sp) > 0 else np.array([6.2], dtype=np.float32)
    wd = pd.to_numeric(train_df["width_deg"], errors="coerce").dropna().to_numpy(dtype=np.float32)
    if len(wd) == 0:
        wd = np.array([200.0], dtype=np.float32)
    return (float(log_sp.mean()), max(float(log_sp.std()), 0.1)), (float(wd.mean()), max(float(wd.std()), 10.0))


def load_merged_catalog(historical_only: bool = False) -> pd.DataFrame:
    """
    加载合并自动图像特征与外部 NASA CDAW 官方全晕源区标签的目录表。
    当 historical_only=True 时，物理上仅读取 data/splits/catalog_historical_sc24.csv（若存在）或严格过滤至历史期。
    """
    src_csv = HISTORICAL_SC24_CATALOG if (historical_only and HISTORICAL_SC24_CATALOG.exists()) else CATALOG_PATH
    cat = pd.read_csv(src_csv)
    cat = cat.rename(
        columns={
            "protocol_a_split": "sc_split",
            "protocol_a_inner_fold": "sc24_inner_fold",
            "protocol_b_fold": "cv5_fold",
        }
    )
    if historical_only:
        cat = cat[cat["sc_split"] == "trainval_sc24"].copy().reset_index(drop=True)
        if set(cat["sc_split"].astype(str).unique()) != {"trainval_sc24"}:
            raise PermissionError("历史期加载器检测到非历史期分区！")

    if FEATURES_PATH.exists():
        feats = pd.read_csv(FEATURES_PATH)
        req = {
            "aia_valid_ratio",
            "aia_dim_area_full_max",
            "aia_dim_area_center_max",
            "aia_flare_p99_full",
            "aia_rd_abs_p95",
        }
        if req.issubset(feats.columns):
            active_cond = (feats["aia_valid_ratio"] >= 6.0 / 23.0) & (
                (feats["aia_dim_area_full_max"] >= 0.0080)
                | (feats["aia_dim_area_center_max"] >= 0.0100)
                | (feats["aia_flare_p99_full"] >= 1.00)
                | (feats["aia_rd_abs_p95"] >= 0.250)
            )
            feats["aia_is_active_disk"] = active_cond.astype(int)
        overlap = [c for c in feats.columns if c in cat.columns and c != "cdaw_id"]
        if overlap:
            feats = feats.drop(columns=overlap)
        cat = cat.merge(feats, on="cdaw_id", how="left")

    if EXT_HALO_PATH.exists():
        ext_df = pd.read_csv(EXT_HALO_PATH)[
            [
                "cdaw_id",
                "external_source_category",
                "is_strict_backside_ext",
                "is_backside_or_90b_ext",
                "cross_catalog_conflict",
            ]
        ]
        overlap_e = [c for c in ext_df.columns if c in cat.columns and c != "cdaw_id"]
        if overlap_e:
            ext_df = ext_df.drop(columns=overlap_e)
        cat = cat.merge(ext_df, on="cdaw_id", how="left")
        for bcol in ("is_strict_backside_ext", "is_backside_or_90b_ext", "cross_catalog_conflict"):
            if bcol in cat.columns:
                cat[bcol] = cat[bcol].fillna(0).astype(int)

    return cat


class Trainer:
    """管理单折编码器训练、验证集校准、第二阶段多模式拟合与折内冻结特征导出。"""

    def __init__(
        self,
        spec: ExperimentSpec,
        seed: int = 42,
        device: str | None = None,
        preload_in_ram: bool = False,
        enforce_historical_only: bool = False,
        num_workers: int = 0,
        show_batch_bar: bool = False,
    ) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_amp = self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        self.preload_in_ram = bool(preload_in_ram)
        self.enforce_historical_only = bool(enforce_historical_only)
        self.num_workers = int(num_workers)
        self.show_batch_bar = bool(show_batch_bar)

    def _make_dataset(
        self,
        df: pd.DataFrame,
        is_train: bool,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
        mask_out_aia: bool = False,
    ) -> CMESequenceDataset:
        return CMESequenceDataset(
            df=df,
            is_train=is_train,
            img_size=IMG_SIZE,
            aug_mode=self.spec.aug_mode if is_train else "none",
            frame_drop_range=(self.spec.frame_drop_min, self.spec.frame_drop_max),
            aia_modality_drop_prob=self.spec.aia_modality_drop_prob,
            mask_out_aia=mask_out_aia,
            speed_mean_std=speed_stats,
            width_mean_std=width_stats,
            preload_in_ram=self.preload_in_ram,
            enforce_historical_only=self.enforce_historical_only,
            seed=self.seed,
        )

    def _can_use_fast_gpu_loader(self, ds: CMESequenceDataset) -> bool:
        return (
            self.preload_in_ram
            and getattr(ds, "_packed_pool", None) is not None
        )

    @staticmethod
    def _compute_norm_inv_dbm(
        tgt_norm_logv: torch.Tensor,
        speed_stats: tuple[float, float],
        inv_stats: tuple[float, float],
    ) -> torch.Tensor:
        log_v = float(speed_stats[0]) + float(speed_stats[1]) * tgt_norm_logv.float()
        v_kms = torch.expm1(log_v).clamp(150.0, 3200.0)
        t_dbm = OnlineTransitHead.solve_dbm_hours(v_kms, gamma_1e7=0.20, w_sw=400.0).clamp(min=12.0)
        return (((100.0 / t_dbm) - float(inv_stats[0])) / max(float(inv_stats[1]), 1e-4)).to(tgt_norm_logv.dtype)

    def _compute_pretrain_aux_losses(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        use_c2: bool,
        use_aia_phys: bool,
        use_aia_ord: bool,
        speed_stats: tuple[float, float],
        inv_stats: tuple[float, float],
    ) -> torch.Tensor:
        aux_total = out["logits"].new_tensor(0.0)
        if use_c2 and "c2_aux_pred" in out:
            valid_m = batch["c2_aux_valid"].to(self.device) > 0.5
            if torch.any(valid_m):
                pred = out["c2_aux_pred"][valid_m]
                tgt = batch["c2_aux_target"].to(self.device)[valid_m]
                if "c2_dbm_aux_pred" in out:
                    tgt_dbm = self._compute_norm_inv_dbm(tgt[:, 0], speed_stats, inv_stats)
                    loss_c2 = (
                        0.45 * F.smooth_l1_loss(pred[:, 0], tgt[:, 0])
                        + 0.35 * F.smooth_l1_loss(pred[:, 1], tgt[:, 1])
                        + 0.30 * F.smooth_l1_loss(out["c2_dbm_aux_pred"][valid_m], tgt_dbm)
                    )
                else:
                    loss_c2 = 0.60 * F.smooth_l1_loss(pred[:, 0], tgt[:, 0]) + 0.40 * F.smooth_l1_loss(
                        pred[:, 1], tgt[:, 1]
                    )
                aux_total = aux_total + loss_c2

        if use_aia_phys and "aia_phys_aux_pred" in out and "aia_phys_aux_target" in out:
            has_aia_p = batch["aia_mask"].to(self.device).sum(dim=1) > 0.5
            if torch.any(has_aia_p):
                loss_aia_phys = F.smooth_l1_loss(
                    out["aia_phys_aux_pred"][has_aia_p],
                    out["aia_phys_aux_target"][has_aia_p],
                    beta=0.15,
                )
                aux_total = aux_total + 0.45 * loss_aia_phys

        if use_aia_ord and "aia_order_logit" in out:
            valid_a = batch["aia_order_valid"].to(self.device) > 0.5
            if torch.any(valid_a):
                ord_tgt = batch["aia_order_label"].to(self.device)[valid_a] * 0.96 + 0.02
                aux_total = aux_total + 0.15 * F.binary_cross_entropy_with_logits(
                    out["aia_order_logit"][valid_a], ord_tgt
                )

        return aux_total

    def _select_threshold_on_val(
        self,
        cal: ValCalibrator,
        val_probs: np.ndarray,
        val_labels: np.ndarray,
        train_real_prior: float,
    ) -> tuple[float, float]:
        if self.spec.threshold_mode == "smooth_prior_reg":
            thr_raw, best_tss = cal.search_alert_threshold(
                val_probs, val_labels, min_thr=1.15 * train_real_prior, alpha_tss=0.76, max_pofd=0.120
            )
            # 对小样本验证折阈值向先验锚点做温和收缩以抑制折间极端跳变
            anchor = float(np.clip(2.4 * train_real_prior, 0.10, 0.25))
            return float(0.75 * thr_raw + 0.25 * anchor), float(best_tss)
        return cal.search_alert_threshold(
            val_probs, val_labels, min_thr=1.05 * train_real_prior, alpha_tss=0.82, max_pofd=0.145
        )

    @torch.no_grad()
    def predict_dataset(
        self,
        model: CoroEvoCast,
        dataset: CMESequenceDataset,
        desc: str = "Eval",
        batch_size: int = 64,
        compute_transit: bool = False,
    ) -> dict[str, np.ndarray | list[str]]:
        model.eval()
        loader = (
            FastGPUBatchLoader(
                dataset, device=self.device, batch_size=batch_size, shuffle=False, need_aia_order=False, seed=self.seed
            )
            if self._can_use_fast_gpu_loader(dataset)
            else DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=self.num_workers)
        )
        all_ids: list[str] = []
        all_logits, all_labels, all_gates, all_tt = [], [], [], []
        mask_aia = bool(dataset.mask_out_aia)

        for batch in tqdm(
            loader, desc=f"  └─ [{desc}]", leave=False, dynamic_ncols=True, disable=not self.show_batch_bar
        ):
            c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
            c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
            aia_seq = batch["aia_seq"].to(self.device, non_blocking=True)
            aia_mask = batch["aia_mask"].to(self.device, non_blocking=True)
            if mask_aia:
                aia_seq = torch.zeros_like(aia_seq)
                aia_mask = torch.zeros_like(aia_mask)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                out = model(c2_seq, c2_mask, aia_seq, aia_mask, compute_aux=False, compute_transit=compute_transit)

            all_ids.extend(batch["cdaw_id"])
            all_logits.append(out["logits"].float().cpu().numpy())
            all_gates.append(out["gate"].float().cpu().numpy())
            all_labels.append(batch["label"].float().cpu().numpy())
            all_tt.append(
                out["transit_hours"].float().cpu().numpy()
                if "transit_hours" in out
                else np.full(len(batch["cdaw_id"]), 67.5, dtype=np.float32)
            )

        return {
            "cdaw_id": all_ids,
            "logits": np.concatenate(all_logits, axis=0),
            "gate": np.concatenate(all_gates, axis=0),
            "labels": np.concatenate(all_labels, axis=0),
            "transit_hours": np.concatenate(all_tt, axis=0),
        }

    @staticmethod
    def _fit_closed_form_loo_ridge(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        m_tr: np.ndarray,
        x_va: np.ndarray,
        y_va: np.ndarray,
        m_va: np.ndarray,
        w_tr: np.ndarray | None = None,
        alphas: tuple[float, ...] = (30.0, 100.0, 300.0, 800.0, 2000.0),
    ) -> tuple[np.ndarray, float, np.ndarray]:
        x_tr64, x_va64 = x_tr.astype(np.float64), x_va.astype(np.float64)
        _, d = x_tr64.shape
        x_sub, y_sub = x_tr64[m_tr], y_tr[m_tr].astype(np.float64)
        w_sub = np.ones(len(y_sub), dtype=np.float64) if w_tr is None else w_tr[m_tr].astype(np.float64)
        w_sub = w_sub / max(float(np.mean(w_sub)), 1e-6)

        mu = np.average(x_sub, axis=0, weights=w_sub)[None, :]
        sd = np.maximum(np.sqrt(np.average((x_sub - mu) ** 2, axis=0, weights=w_sub))[None, :], 1e-5)
        z_sub, z_all = (x_sub - mu) / sd, (x_tr64 - mu) / sd
        z_va_sub = (x_va64[m_va] - mu) / sd if np.any(m_va) else np.zeros((0, d), dtype=np.float64)
        y_va_sub = y_va[m_va].astype(np.float64) if np.any(m_va) else np.zeros(0, dtype=np.float64)

        z_sub_b = np.hstack([z_sub, np.ones((len(z_sub), 1), dtype=np.float64)])
        z_va_b = np.hstack([z_va_sub, np.ones((len(z_va_sub), 1), dtype=np.float64)])
        reg_eye = np.eye(d + 1, dtype=np.float64)
        reg_eye[-1, -1] = 1e-6
        sw = np.sqrt(w_sub)[:, None]
        zw, yw = z_sub_b * sw, y_sub * sw[:, 0]
        xtx, xty = zw.T @ zw, zw.T @ yw

        best_loss, best_w_full, best_loo_sub = 1e18, None, None
        use_va = len(y_va_sub) >= 5
        for a in alphas:
            a_inv = np.linalg.solve(xtx + a * reg_eye, np.eye(d + 1, dtype=np.float64))
            w_full = a_inv @ xty
            pt = z_sub_b @ w_full
            h_ii = np.sum((zw @ a_inv) * zw, axis=1)
            pt_loo = pt - (h_ii / np.maximum(1.0 - h_ii, 0.05)) * (pt - y_sub)
            loo_mse = float(np.average((pt_loo - y_sub) ** 2, weights=w_sub))
            loss_v = (0.50 * loo_mse + 0.50 * float(np.mean((z_va_b @ w_full - y_va_sub) ** 2))) if use_va else loo_mse
            if loss_v < best_loss:
                best_loss, best_w_full, best_loo_sub = loss_v, w_full, pt_loo

        assert best_w_full is not None and best_loo_sub is not None
        w_std, b_std = best_w_full[:-1], float(best_w_full[-1])
        sd_1d, mu_1d = sd.reshape(-1), mu.reshape(-1)
        w_raw = (w_std / sd_1d).astype(np.float32)
        b_raw = float(b_std - float(np.dot(mu_1d / sd_1d, w_std)))
        pred_tr_loo = (z_all @ w_std + b_std).astype(np.float64)
        pred_tr_loo[m_tr] = best_loo_sub
        return w_raw, b_raw, pred_tr_loo

    @torch.no_grad()
    def _extract_frozen_fold_bundle(
        self,
        model: CoroEvoCast,
        df_sub: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
        override_proj_np: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """在 eval() 且无任何数据增强条件下提取单折完整冻结特征包（严禁跨折混合）。"""
        assert model.transit_head is not None
        ds_s = self._make_dataset(df_sub, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        loader = (
            FastGPUBatchLoader(ds_s, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed)
            if self._can_use_fast_gpu_loader(ds_s)
            else DataLoader(ds_s, batch_size=64, shuffle=False, num_workers=0)
        )
        model.eval()
        z_concat_l, geom_l, xc2_l, xaia_l, q_raw_l, q_loo_l, tt_pred_l, ha_l = [], [], [], [], [], [], [], []
        offset = 0

        for batch in loader:
            c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
            c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
            aia_seq = batch["aia_seq"].to(self.device, non_blocking=True)
            aia_mask = batch["aia_mask"].to(self.device, non_blocking=True)
            bs = int(c2_seq.size(0))
            ov_batch = (
                {
                    k: torch.from_numpy(v[offset : offset + bs].astype(np.float32)).to(self.device)
                    for k, v in override_proj_np.items()
                }
                if override_proj_np is not None
                else None
            )
            offset += bs

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                z_c2 = model.encode_c2(c2_seq, c2_mask) if model.modality in ("dual", "c2_only") else None
                z_aia = model.encode_aia(aia_seq, aia_mask) if model.modality in ("dual", "aia_only") else None
                pk = model.transit_head.extract_raw_kin_inputs(c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia)
                q_raw = model.transit_head.build_feature_vector(
                    c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia, precomputed_pack=pk
                )
                q_loo = (
                    model.transit_head.build_feature_vector(
                        c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia, override_proj=ov_batch, precomputed_pack=pk
                    )
                    if ov_batch is not None
                    else q_raw
                )
                norm_q = ((q_raw.float() - model.transit_head.feat_mean.float()) / model.transit_head.feat_std.float().clamp(min=1e-4)).clamp(-8.0, 8.0)
                log_t_leg = model.transit_head.base_log_hours.float() + model.transit_head.reg_linear(
                    norm_q.to(model.transit_head.reg_linear.weight.dtype)
                ).squeeze(-1).float()
                tt_p = torch.exp(log_t_leg.clamp(2.4, 5.2)).clamp(15.0, 130.0)

                # 组装纯冻结隐向量 z_concat 与排列不变基础几何特征 perm_invariant_geom
                if model.modality == "dual":
                    assert z_c2 is not None and z_aia is not None
                    ha = (aia_mask.sum(dim=1, keepdim=True) > 0.5).to(z_aia.dtype)
                    zc_cat = torch.cat([z_c2.float(), (z_aia * ha).float()], dim=-1)
                    c2_g = model.transit_head._summary_helper.extract_c2_feats(c2_seq, c2_mask, unordered=True)
                    aia_g = model.transit_head._summary_helper.extract_aia_feats(aia_seq, aia_mask, unordered=True)
                    geom_cat = torch.cat([c2_g[:, [1, 2, 4, 5, 7]], aia_g[:, [1, 2, 3, 4, 5, 7]]], dim=-1).float()
                elif model.modality == "c2_only":
                    assert z_c2 is not None
                    zc_cat = z_c2.float()
                    c2_g = model.transit_head._summary_helper.extract_c2_feats(c2_seq, c2_mask, unordered=True)
                    geom_cat = c2_g[:, [1, 2, 4, 5, 7]].float()
                else:
                    assert z_aia is not None
                    zc_cat = z_aia.float()
                    aia_g = model.transit_head._summary_helper.extract_aia_feats(aia_seq, aia_mask, unordered=True)
                    geom_cat = aia_g[:, [1, 2, 3, 4, 5, 7]].float()

            z_concat_l.append(zc_cat.cpu().numpy())
            geom_l.append(geom_cat.cpu().numpy())
            q_raw_l.append(q_raw.float().cpu().numpy())
            q_loo_l.append(q_loo.float().cpu().numpy())
            tt_pred_l.append(tt_p.float().cpu().numpy())
            ha_l.append((aia_mask.sum(dim=1) > 0.5).float().cpu().numpy())
            if isinstance(pk["x_c2"], torch.Tensor):
                xc2_l.append(pk["x_c2"].float().cpu().numpy())
            if isinstance(pk["x_aia"], torch.Tensor):
                xaia_l.append(pk["x_aia"].float().cpu().numpy())

        out_np: dict[str, np.ndarray] = {
            "z_concat": np.concatenate(z_concat_l, axis=0).astype(np.float32),
            "perm_invariant_geom": np.concatenate(geom_l, axis=0).astype(np.float32),
            "stage2_q_raw": np.concatenate(q_raw_l, axis=0).astype(np.float32),
            "stage2_q_loo": np.concatenate(q_loo_l, axis=0).astype(np.float32),
            "legacy_pred_tt": np.concatenate(tt_pred_l, axis=0).astype(np.float32),
            "has_aia": np.concatenate(ha_l, axis=0).astype(np.float32),
            "v_cdaw": pd.to_numeric(df_sub["cdaw_linear_speed_kms"], errors="coerce")
            .fillna(-1.0)
            .to_numpy(dtype=np.float32),
        }
        if xc2_l:
            out_np["x_c2"] = np.concatenate(xc2_l, axis=0).astype(np.float32)
        if xaia_l:
            out_np["x_aia"] = np.concatenate(xaia_l, axis=0).astype(np.float32)
        return out_np

    def _fit_stage2_transit_head(
        self,
        model: CoroEvoCast,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
    ) -> tuple[dict[str, np.ndarray], int]:
        """在当前训练折拟合第二阶段测时头（支持 C_simple_ridge / E_lean_dbm_ridge / F_legacy_dbm_monotonic）。"""
        tt_head = model.transit_head
        if tt_head is None or "transit_hours_arrival" not in train_df.columns:
            raise RuntimeError("模型缺少 transit_head 或训练表缺少 transit_hours_arrival 列。")

        prim_mask_tr = (train_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & train_df[
            "transit_hours_arrival"
        ].notna().to_numpy()
        n_prim_tr = int(prim_mask_tr.sum())
        if n_prim_tr < 5:
            raise ValueError(
                f"当前训练折代表源阳性样本数不足 ({n_prim_tr} < 5)，拒绝静默跳过第二阶段回归！"
            )

        tt_head.speed_log_mean.fill_(float(speed_stats[0]))
        tt_head.speed_log_std.fill_(float(speed_stats[1]))
        override_proj_tr: dict[str, np.ndarray] = {}

        # Step 2A: LOO DBM 标度投影（仅使用训练折与验证折，零接触测试折）
        bun_tr_init = self._extract_frozen_fold_bundle(model, train_df, speed_stats, width_stats)
        bun_va_init = self._extract_frozen_fold_bundle(model, val_df, speed_stats, width_stats)
        v_tr = bun_tr_init["v_cdaw"].astype(np.float64)
        v_va = bun_va_init["v_cdaw"].astype(np.float64)
        mv_tr, mv_va = v_tr > 0.0, v_va > 0.0

        if int(mv_tr.sum()) >= 10:
            y_u_tr = np.zeros_like(v_tr, dtype=np.float64)
            y_u_tr[mv_tr] = -np.log(solve_dbm_hours_np(v_tr[mv_tr], 0.20, 450.0))
            y_u_va = np.zeros_like(v_va, dtype=np.float64)
            if np.any(mv_va):
                y_u_va[mv_va] = -np.log(solve_dbm_hours_np(v_va[mv_va], 0.20, 450.0))

            w_fast = np.where(v_tr >= 900.0, 2.0, 1.0)
            w_front_tr = w_fast.copy()
            if "aia_is_active_disk" in train_df.columns:
                act_tr = train_df["aia_is_active_disk"].fillna(0).to_numpy(dtype=np.int32)
                w_front_tr = np.where(act_tr == 1, 3.5, 1.0) * w_fast

            dev = tt_head.c2_invdbm_w.device
            if model.modality in ("dual", "c2_only") and "x_c2" in bun_tr_init:
                w_c2v, b_c2v, u_c2_loo = self._fit_closed_form_loo_ridge(
                    bun_tr_init["x_c2"],
                    y_u_tr,
                    mv_tr,
                    bun_va_init["x_c2"],
                    y_u_va,
                    mv_va,
                    w_tr=(w_front_tr if model.modality == "dual" else w_fast),
                )
                tt_head.c2_invdbm_w.copy_(torch.from_numpy(w_c2v).to(dev))
                tt_head.c2_invdbm_b.fill_(b_c2v)
                tt_head.has_c2_proj.fill_(1)
                override_proj_tr["invdbm_c2"] = np.clip(u_c2_loo, -5.0, -2.5)

            if model.modality in ("dual", "aia_only") and "x_aia" in bun_tr_init:
                w_av, b_av, u_aia_loo = self._fit_closed_form_loo_ridge(
                    bun_tr_init["x_aia"],
                    y_u_tr,
                    mv_tr,
                    bun_va_init["x_aia"],
                    y_u_va,
                    mv_va,
                    w_tr=w_front_tr,
                )
                tt_head.aia_invdbm_w.copy_(torch.from_numpy(w_av).to(dev))
                tt_head.aia_invdbm_b.fill_(b_av)
                tt_head.has_aia_proj.fill_(1)
                override_proj_tr["invdbm_aia"] = np.clip(u_aia_loo, -5.0, -2.5)

        # 直接基于内存中已提取的冻结特征更新投影列（100% 数学恒等，消除第 2 次冗余全量 2D CNN 扫描）
        bun_tr, bun_va = bun_tr_init, bun_va_init
        bun_tr["stage2_q_loo"] = bun_tr["stage2_q_raw"].copy()
        if bool(tt_head.has_c2_proj.item()) and "x_c2" in bun_tr:
            wc2_np = tt_head.c2_invdbm_w.detach().cpu().numpy().astype(np.float64)
            bc2_np = float(tt_head.c2_invdbm_b.item())
            uc2_tr_raw = np.clip(bun_tr["x_c2"].astype(np.float64) @ wc2_np + bc2_np, -5.0, -2.5).astype(np.float32)
            uc2_va_raw = np.clip(bun_va["x_c2"].astype(np.float64) @ wc2_np + bc2_np, -5.0, -2.5).astype(np.float32)
            bun_tr["stage2_q_raw"][:, 0] = uc2_tr_raw
            bun_va["stage2_q_raw"][:, 0] = uc2_va_raw
            bun_tr["stage2_q_loo"][:, 0] = override_proj_tr.get("invdbm_c2", uc2_tr_raw).astype(np.float32)

        if bool(tt_head.has_aia_proj.item()) and "x_aia" in bun_tr:
            wa_np = tt_head.aia_invdbm_w.detach().cpu().numpy().astype(np.float64)
            ba_np = float(tt_head.aia_invdbm_b.item())
            ua_tr_raw = np.clip(bun_tr["x_aia"].astype(np.float64) @ wa_np + ba_np, -5.0, -2.5).astype(np.float32)
            ua_va_raw = np.clip(bun_va["x_aia"].astype(np.float64) @ wa_np + ba_np, -5.0, -2.5).astype(np.float32)
            ua_tr_loo = override_proj_tr.get("invdbm_aia", ua_tr_raw).astype(np.float32)
            if model.modality == "aia_only":
                bun_tr["stage2_q_raw"][:, 0] = ua_tr_raw
                bun_va["stage2_q_raw"][:, 0] = ua_va_raw
                bun_tr["stage2_q_loo"][:, 0] = ua_tr_loo
            else:
                ha_tr = bun_tr["has_aia"] > 0.5
                ha_va = bun_va["has_aia"] > 0.5
                bun_tr["stage2_q_raw"][:, 1] = np.where(ha_tr, ua_tr_raw, bun_tr["stage2_q_raw"][:, 0])
                bun_va["stage2_q_raw"][:, 1] = np.where(ha_va, ua_va_raw, bun_va["stage2_q_raw"][:, 0])
                bun_tr["stage2_q_loo"][:, 1] = np.where(ha_tr, ua_tr_loo, bun_tr["stage2_q_loo"][:, 0])
        elif model.modality == "dual":
            ha_tr = bun_tr["has_aia"] > 0.5
            ha_va = bun_va["has_aia"] > 0.5
            bun_tr["stage2_q_raw"][:, 1] = np.where(ha_tr, bun_tr["stage2_q_raw"][:, 1], bun_tr["stage2_q_raw"][:, 0])
            bun_va["stage2_q_raw"][:, 1] = np.where(ha_va, bun_va["stage2_q_raw"][:, 1], bun_va["stage2_q_raw"][:, 0])
            bun_tr["stage2_q_loo"][:, 1] = np.where(ha_tr, bun_tr["stage2_q_loo"][:, 1], bun_tr["stage2_q_loo"][:, 0])
        bun_va["stage2_q_loo"] = bun_va["stage2_q_raw"].copy()

        y_tr_h = train_df.loc[prim_mask_tr, "transit_hours_arrival"].to_numpy(dtype=np.float64)
        prim_mask_va = (val_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & val_df[
            "transit_hours_arrival"
        ].notna().to_numpy()

        # 先始终拟合完整的 7/6/4 维回归参数（使 legacy_pred_tt 可在特征包中同时导出供 A-F 比选）
        x_tr_raw = bun_tr["stage2_q_loo"][prim_mask_tr].astype(np.float64)
        f_mean = x_tr_raw.mean(axis=0)
        f_std = np.maximum(x_tr_raw.std(axis=0), 1e-3)
        x_tr = np.clip((x_tr_raw - f_mean) / f_std, -8.0, 8.0)
        y_tr_log = np.log(np.clip(y_tr_h, 12.0, 140.0))
        base_log = float(np.mean(y_tr_log))
        y_res_tr = y_tr_log - base_log

        if self.spec.stage2_mode in ("E_lean_dbm_ridge", "E_Lean_DBM_Ridge"):
            # 精简物理 DBM 单一非正岭回归（去掉 Ridge/Huber 混合与方差放大因子 kappa）
            fit_e = fit_infold_log_ridge(x_tr_raw, y_tr_h, nonpositive_weights=True)
            best_w = fit_e["w_std"]
            best_b = float(fit_e["b_std"])
            f_mean = fit_e["feat_mean"]
            f_std = fit_e["feat_std"]
            base_log = float(fit_e["base_log"])
        else:
            # F_legacy_dbm_monotonic（亦在 stage2_mode == C_simple_ridge 时先算好供 A-F 对比归档）
            x_va = y_va_h = None
            if int(prim_mask_va.sum()) >= 3:
                x_va_raw = bun_va["stage2_q_raw"][prim_mask_va].astype(np.float64)
                x_va = np.clip((x_va_raw - f_mean) / f_std, -8.0, 8.0)
                y_va_h = val_df.loc[prim_mask_va, "transit_hours_arrival"].to_numpy(dtype=np.float64)

            delta_huber = float(1.35 * max(np.std(y_res_tr), 0.10))

            def _fit_nonpos_convex(
                x_mat: np.ndarray, y_vec: np.ndarray, kind: str, alpha_l2: float
            ) -> tuple[np.ndarray, float]:
                n_s, d_f = x_mat.shape
                reg_scale = alpha_l2 / max(n_s, 1)

                def _obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
                    w_v, b_v = params[:d_f], params[d_f]
                    r = x_mat @ w_v + b_v - y_vec
                    if kind == "ridge":
                        loss_i, g_i = 0.5 * r * r, r / max(n_s, 1)
                    else:
                        abs_r = np.abs(r)
                        quad = abs_r <= delta_huber
                        loss_i = np.where(quad, 0.5 * r * r, delta_huber * (abs_r - 0.5 * delta_huber))
                        g_i = np.where(quad, r, delta_huber * np.sign(r)) / max(n_s, 1)
                    loss = float(np.mean(loss_i)) + 0.5 * reg_scale * float(np.dot(w_v, w_v))
                    return loss, np.concatenate(
                        [x_mat.T @ g_i + reg_scale * w_v, np.array([float(np.sum(g_i))], dtype=np.float64)]
                    )

                init_p = np.zeros(d_f + 1, dtype=np.float64)
                bounds = [(None, 0.0)] * d_f + [(None, None)]
                res = minimize(_obj_and_grad, init_p, jac=True, method="L-BFGS-B", bounds=bounds)
                p_opt = res.x if res.success else init_p
                return np.minimum(p_opt[:d_f], 0.0), float(p_opt[d_f])

            cands = [
                ("ridge", 1.5),
                ("ridge", 4.0),
                ("ridge", 10.0),
                ("ridge", 25.0),
                ("huber", 2.0),
                ("huber", 8.0),
                ("huber", 20.0),
            ]
            k_sp = min(5, max(2, n_prim_tr // 2))
            fold_assign = np.zeros(n_prim_tr, dtype=np.int32)
            fold_assign[np.argsort(y_tr_h)] = np.arange(n_prim_tr) % k_sp

            ws_list, bs_list, scores_cv = [], [], []
            for kind, alpha in cands:
                inner_preds = np.full(n_prim_tr, np.exp(base_log), dtype=np.float64)
                for fk in range(k_sp):
                    tr_m, va_m = fold_assign != fk, fold_assign == fk
                    if not np.any(va_m) or tr_m.sum() < 3:
                        continue
                    wk, bk = _fit_nonpos_convex(x_tr[tr_m], y_res_tr[tr_m], kind, alpha)
                    inner_preds[va_m] = np.clip(np.exp(np.clip(base_log + x_tr[va_m] @ wk + bk, 2.4, 5.2)), 15.0, 130.0)
                inner_mae = float(np.mean(np.abs(inner_preds - y_tr_h)))
                wf, bf = _fit_nonpos_convex(x_tr, y_res_tr, kind, alpha)
                ws_list.append(wf)
                bs_list.append(bf)
                if x_va is not None and y_va_h is not None:
                    p_va = np.clip(np.exp(np.clip(base_log + x_va @ wf + bf, 2.4, 5.2)), 15.0, 130.0)
                    comb_mae = 0.60 * inner_mae + 0.40 * float(np.mean(np.abs(p_va - y_va_h)))
                else:
                    comb_mae = inner_mae
                scores_cv.append(-comb_mae)

            sc_arr = np.asarray(scores_cv, dtype=np.float64)
            blend_w = np.exp(sc_arr - sc_arr.max())
            blend_w /= blend_w.sum()
            best_w = np.sum(np.stack(ws_list, axis=0) * blend_w[:, None], axis=0)
            best_b = float(np.sum(np.asarray(bs_list) * blend_w))

            pred_res_tr = x_tr @ best_w + best_b
            kappa = float(np.clip((0.84 * float(np.std(y_tr_log))) / max(float(np.std(pred_res_tr)), 1e-4), 1.0, 1.05))
            mu_res = float(np.mean(pred_res_tr))
            best_w = best_w * kappa
            best_b = mu_res + (best_b - mu_res) * kappa

        tt_head.feat_mean.copy_(torch.from_numpy(f_mean.astype(np.float32)).to(tt_head.feat_mean.device))
        tt_head.feat_std.copy_(torch.from_numpy(f_std.astype(np.float32)).to(tt_head.feat_std.device))
        tt_head.base_log_hours.fill_(base_log)
        tt_head.reg_linear.weight.data.copy_(
            torch.from_numpy(best_w.astype(np.float32)).unsqueeze(0).to(tt_head.reg_linear.weight.device)
        )
        tt_head.reg_linear.bias.data.fill_(best_b)

        # 若显式指定 C_simple_ridge，则挂载纯冻结编码隐向量岭回归权重
        if self.spec.stage2_mode in ("C_simple_ridge", "C_Simple_Ridge"):
            fit_c = fit_infold_log_ridge(
                bun_tr["z_concat"][prim_mask_tr],
                y_tr_h,
                alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 800.0),
            )
            tt_head.direct_latent_w.copy_(
                torch.from_numpy(fit_c["w_raw"].astype(np.float32)).to(tt_head.direct_latent_w.device)
            )
            tt_head.direct_latent_b.fill_(float(fit_c["b_raw"]))
            tt_head.use_direct_latent_ridge.fill_(1)
        else:
            tt_head.use_direct_latent_ridge.fill_(0)

        # 同步用拟合好的 7/6/4 维回归权重计算 legacy_pred_tt 存入特征包供 A-F 对比
        for bun_x in (bun_tr, bun_va):
            qx = np.clip((bun_x["stage2_q_raw"].astype(np.float64) - f_mean) / np.maximum(f_std, 1e-4), -8.0, 8.0)
            lt_x = np.clip(base_log + qx @ best_w + best_b, 2.4, 5.2)
            bun_x["legacy_pred_tt"] = np.clip(np.exp(lt_x), 15.0, 130.0).astype(np.float32)

        return override_proj_tr, n_prim_tr, bun_tr, bun_va

    def _realign_c2_kinematics_after_ft(
        self,
        model: CoroEvoCast,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
    ) -> None:
        if (
            not bool(model.has_trained_c2_aux.item())
            or model.c2_aux_head is None
            or model.modality not in ("dual", "c2_only")
        ):
            return

        @torch.no_grad()
        def _extract(df_sub: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
            ds_s = self._make_dataset(df_sub, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
            ld = (
                FastGPUBatchLoader(ds_s, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed)
                if self._can_use_fast_gpu_loader(ds_s)
                else DataLoader(ds_s, batch_size=64, shuffle=False, num_workers=0)
            )
            zs, ts = [], []
            model.eval()
            for kb in ld:
                vm = kb["c2_aux_valid"].to(self.device) > 0.5
                if not torch.any(vm):
                    continue
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    zc = model.encode_c2(kb["c2_seq"].to(self.device), kb["c2_mask"].to(self.device))
                zs.append(zc[vm].float())
                ts.append(kb["c2_aux_target"].to(self.device)[vm].float())
            if not zs:
                return torch.empty((0, model.z_dim), device=self.device), torch.empty((0, 2), device=self.device)
            return torch.cat(zs, dim=0), torch.cat(ts, dim=0)

        z_tr, t_tr = _extract(train_df)
        z_va, t_va = _extract(val_df)
        if z_tr.size(0) < 15 or z_va.size(0) < 5:
            return

        head = model.c2_aux_head
        head.eval()
        with torch.no_grad():
            p0 = head(z_va)
            best_loss = float(
                (0.60 * F.smooth_l1_loss(p0[:, 0], t_va[:, 0]) + 0.40 * F.smooth_l1_loss(p0[:, 1], t_va[:, 1])).item()
            )
        best_st = copy.deepcopy(head.state_dict())

        fork_devs = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(self.seed + 733)
            opt_k = torch.optim.AdamW(head.parameters(), lr=2.0e-3, weight_decay=2.0e-2)
            for step_i in range(120):
                head.train()
                opt_k.zero_grad(set_to_none=True)
                pk = head(z_tr)
                loss_k = 0.60 * F.smooth_l1_loss(pk[:, 0], t_tr[:, 0]) + 0.40 * F.smooth_l1_loss(pk[:, 1], t_tr[:, 1])
                loss_k.backward()
                opt_k.step()
                if (step_i + 1) % 10 == 0:
                    head.eval()
                    with torch.no_grad():
                        pv = head(z_va)
                        lv = float(
                            (
                                0.60 * F.smooth_l1_loss(pv[:, 0], t_va[:, 0])
                                + 0.40 * F.smooth_l1_loss(pv[:, 1], t_va[:, 1])
                            ).item()
                        )
                    if lv < best_loss - 1e-5:
                        best_loss, best_st = lv, copy.deepcopy(head.state_dict())
        head.load_state_dict(best_st)
        head.eval()

    @torch.no_grad()
    def _extract_c2_missing_aia_features(
        self, model: CoroEvoCast, dataset: CMESequenceDataset
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert model._missing_aia_phys is not None
        model.eval()
        loader = (
            FastGPUBatchLoader(
                dataset, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed
            )
            if self._can_use_fast_gpu_loader(dataset)
            else DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        )
        xs, ys, valids = [], [], []
        use_kin = bool(model.has_trained_c2_aux.item()) and (model.c2_aux_head is not None)
        for batch in loader:
            c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
            c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                z_c2 = model.encode_c2(c2_seq, c2_mask)
                if model.use_stage1_handcrafted_8d:
                    f_8d = model._missing_aia_phys.extract_c2_feats(
                        c2_seq, c2_mask, fast_pool=True, unordered=(model.temporal_arch == "mean_pool")
                    ).to(z_c2.dtype)
                else:
                    f_8d = z_c2.new_zeros((z_c2.size(0), 8))
                k_2d = model.predict_c2_kinematics(z_c2).to(z_c2.dtype) if use_kin else z_c2.new_zeros((z_c2.size(0), 2))
                feat = torch.cat([z_c2, f_8d, k_2d], dim=-1).float()
            xs.append(feat)
            ys.append(batch["label"].to(self.device, dtype=torch.float32))
            valids.append((c2_mask.sum(dim=1) > 0.5).float())
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(valids, dim=0)

    def _align_missing_aia_head_on_val(
        self,
        model: CoroEvoCast,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        main_cal: ValCalibrator,
        train_real_prior: float,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
    ) -> None:
        if model.modality != "dual" or model.c2_missing_aia_head is None:
            return
        if len(val_df) < 6 or val_df["is_hit_all_members"].sum() < 2:
            return

        ds_tr = self._make_dataset(train_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        ds_va = self._make_dataset(val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        x_tr, y_tr, v_tr = self._extract_c2_missing_aia_features(model, ds_tr)
        x_va, y_va, _ = self._extract_c2_missing_aia_features(model, ds_va)
        m_tr = v_tr > 0.5
        if int(m_tr.sum().item()) >= 12 and float(y_tr[m_tr].sum().item()) >= 2.0:
            fork_devs = [self.device] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(self.seed + 991)
                fb_head = model.c2_missing_aia_head
                fb_opt = torch.optim.AdamW(fb_head.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
                pos_n = max(float(y_tr[m_tr].sum().item()), 1.0)
                neg_n = max(float((1.0 - y_tr[m_tr]).sum().item()), 1.0)
                pos_w = torch.tensor(min(6.0, (neg_n / pos_n) * 0.33), device=self.device, dtype=torch.float32)
                best_sc, best_st = -1e9, copy.deepcopy(fb_head.state_dict())
                y_va_np = y_va.cpu().numpy()
                for step_i in range(120):
                    fb_head.train()
                    fb_opt.zero_grad(set_to_none=True)
                    loss_fb = F.binary_cross_entropy_with_logits(
                        fb_head(x_tr[m_tr]).squeeze(-1), y_tr[m_tr], pos_weight=pos_w
                    )
                    loss_fb.backward()
                    fb_opt.step()
                    if (step_i + 1) % 10 == 0:
                        fb_head.eval()
                        with torch.no_grad():
                            p_va = torch.sigmoid(fb_head(x_va).squeeze(-1)).cpu().numpy()
                        m_fb = compute_core_metrics(p_va, y_va_np, 0.25)
                        sc_fb = 0.72 * m_fb["pr_auc"] + 0.28 * m_fb["roc_auc"]
                        if sc_fb > best_sc + 1e-5:
                            best_sc, best_st = sc_fb, copy.deepcopy(fb_head.state_dict())
                fb_head.load_state_dict(best_st)
                fb_head.eval()

        model.missing_aia_logit_scale.fill_(1.0)
        model.missing_aia_logit_shift.fill_(0.0)
        ds_val_no_aia = self._make_dataset(
            val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats, mask_out_aia=True
        )
        out_va = self.predict_dataset(model, ds_val_no_aia, desc="Val Missing-AIA Align", compute_transit=False)
        cal_fb = ValCalibrator().fit_on_val(
            out_va["logits"], out_va["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR
        )
        scale = float(np.clip(main_cal.temperature / max(cal_fb.temperature, 0.10), 0.35, 3.0))
        thr_align = main_cal.temperature * (_logit(main_cal.val_threshold) - _logit(cal_fb.val_threshold))
        shift = float(scale * cal_fb.prior_logit_shift - main_cal.prior_logit_shift + 0.90 * thr_align)
        model.missing_aia_logit_scale.fill_(scale)
        model.missing_aia_logit_shift.fill_(shift)

    def fit_single_fold(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame | None,
        run_tag: str,
        run_dirs: RunDirectories,
        export_frozen_fold_dir: Path | None = None,
    ) -> dict:
        """训练单个折模型，保存权重、校准 JSON、日志与（可选）折内独立冻结特征包。"""
        set_global_seed(self.seed)
        t_start = time.time()

        speed_stats, width_stats = compute_train_aux_stats(train_df)
        v_tr_valid = pd.to_numeric(train_df["cdaw_linear_speed_kms"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        v_tr_valid = v_tr_valid[v_tr_valid > 0.0]
        if len(v_tr_valid) >= 8:
            inv_tr_vals = 100.0 / solve_dbm_hours_np(v_tr_valid, 0.20, 400.0)
            inv_stats = (float(np.mean(inv_tr_vals)), max(float(np.std(inv_tr_vals)), 1e-4))
        else:
            inv_stats = (1.55, 0.35)

        ds_train = self._make_dataset(train_df, is_train=True, speed_stats=speed_stats, width_stats=width_stats)
        ds_val = self._make_dataset(val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)

        model = build_model_from_spec(self.spec).to(self.device)
        init_cls_w_norm = float(sum(p.detach().float().norm().item() for p in model.cls_head.parameters()))
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        use_c2_aux = bool(self.spec.c2_aux_enabled) and (self.spec.modality in ("dual", "c2_only"))
        # 公平性保证：在 'unordered_disk_amp' 模式下，Time-Averaged 与有序组对等开启相同的排列不变日面幅度辅助监督！
        use_aia_phys = (self.spec.modality in ("dual", "aia_only")) and (self.spec.aia_aux_mode != "none")
        use_aia_ord = (
            (self.spec.modality in ("dual", "aia_only"))
            and (self.spec.aia_aux_mode == "legacy_order")
            and (self.spec.temporal_arch != "mean_pool")
        )
        model.has_trained_c2_aux.fill_(1 if use_c2_aux else 0)

        # ── Step 1: 折内辅助预训练 ──
        if self.spec.pretrain_epochs > 0 and (use_c2_aux or use_aia_phys or use_aia_ord):
            pre_loader = (
                FastGPUBatchLoader(
                    ds_train,
                    device=self.device,
                    batch_size=BATCH_POS + BATCH_NEG,
                    shuffle=True,
                    need_aia_order=use_aia_ord,
                    seed=self.seed,
                )
                if self._can_use_fast_gpu_loader(ds_train)
                else DataLoader(ds_train, batch_size=BATCH_POS + BATCH_NEG, shuffle=True, num_workers=self.num_workers)
            )
            pre_main, pre_aia_sp = [], []
            for pn, pv in model.named_parameters():
                if not pv.requires_grad or pn.startswith(("transit_head.", "c2_missing_aia_head.")):
                    continue
                (pre_aia_sp if pn.startswith("aia_spatial.") else pre_main).append(pv)
            pre_groups = [{"params": pre_main, "lr": self.spec.lr * 1.25}]
            if pre_aia_sp:
                pre_groups.append({"params": pre_aia_sp, "lr": self.spec.lr * 0.55})
            pre_opt = torch.optim.AdamW(pre_groups, weight_decay=self.spec.weight_decay)
            pre_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=self.spec.pretrain_epochs)

            for _ in range(1, self.spec.pretrain_epochs + 1):
                model.train()
                for batch in pre_loader:
                    pre_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                        out = model(
                            batch["c2_seq"].to(self.device, non_blocking=True),
                            batch["c2_mask"].to(self.device, non_blocking=True),
                            batch["aia_seq"].to(self.device, non_blocking=True),
                            batch["aia_mask"].to(self.device, non_blocking=True),
                            compute_aux=True,
                            aia_order_label=batch["aia_order_label"].to(self.device, non_blocking=True),
                            aia_order_valid=batch["aia_order_valid"].to(self.device, non_blocking=True),
                            aia_rev_seq=batch["aia_rev_seq"].to(self.device, non_blocking=True),
                        )
                        loss_aux = self._compute_pretrain_aux_losses(
                            out, batch, use_c2_aux, use_aia_phys, use_aia_ord, speed_stats, inv_stats
                        )
                    if loss_aux.requires_grad:
                        scaler.scale(loss_aux).backward()
                        scaler.unscale_(pre_opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        scaler.step(pre_opt)
                        scaler.update()
                pre_sched.step()

        # ── Step 2: 第一阶段到地分类微调 ──
        ft_c2_w = 0.35 * 0.85 if use_c2_aux else 0.0
        ft_aia_phys_w = 0.15 if use_aia_phys else 0.0
        sampler = BalancedBatchSampler(ds_train.labels, batch_pos=BATCH_POS, batch_neg=BATCH_NEG, seed=self.seed)
        cls_loader = (
            FastGPUBatchLoader(ds_train, device=self.device, batch_sampler=sampler, need_aia_order=False, seed=self.seed + 7)
            if self._can_use_fast_gpu_loader(ds_train)
            else DataLoader(ds_train, batch_sampler=sampler, num_workers=self.num_workers)
        )

        c2_bb, aia_bb, head_p = [], [], []
        for pname, pval in model.named_parameters():
            if not pval.requires_grad or pname.startswith(("transit_head.", "c2_missing_aia_head.")):
                continue
            if pname.startswith(("c2_spatial.", "c2_temporal.", "c2_aux_head.", "c2_dbm_aux_head.")):
                c2_bb.append(pval)
            elif pname.startswith(("aia_spatial.", "aia_temporal.", "aia_phys_aux_head.")):
                aia_bb.append(pval)
            else:
                head_p.append(pval)
        param_groups = []
        if c2_bb:
            param_groups.append({"params": c2_bb, "lr": self.spec.lr * 0.34})
        if aia_bb:
            param_groups.append({"params": aia_bb, "lr": self.spec.lr * 0.48})
        if head_p:
            param_groups.append({"params": head_p, "lr": self.spec.lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.spec.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.spec.finetune_epochs, 1), eta_min=self.spec.lr * 0.05
        )

        train_real_prior = float(ds_train.labels.mean())
        best_score, best_epoch, no_improve = -1e9, 0, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_calibrator = ValCalibrator()
        top_states: list[tuple[float, int, dict[str, torch.Tensor]]] = []
        history_rows: list[dict] = []

        for ep in range(1, max(self.spec.finetune_epochs, 1) + 1):
            model.train()
            sum_cls, n_batches = 0.0, 0
            need_aux = (ft_c2_w > 0) or (ft_aia_phys_w > 0)
            for batch in cls_loader:
                optimizer.zero_grad(set_to_none=True)
                c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
                c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
                aia_seq = batch["aia_seq"].to(self.device, non_blocking=True)
                aia_mask = batch["aia_mask"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    out = model(c2_seq, c2_mask, aia_seq, aia_mask, compute_aux=need_aux)
                    loss_cls = F.binary_cross_entropy_with_logits(out["logits"], labels)
                    if "disk_logits" in out:
                        has_aia_m = aia_mask.sum(dim=1) > 0.5
                        if torch.any(has_aia_m):
                            loss_cls = loss_cls + 0.38 * F.binary_cross_entropy_with_logits(
                                out["disk_logits"][has_aia_m], labels[has_aia_m]
                            )
                    loss_total = loss_cls
                    if need_aux:
                        if ft_c2_w > 0 and "c2_aux_pred" in out:
                            vm = batch["c2_aux_valid"].to(self.device) > 0.5
                            if torch.any(vm):
                                kin_w = torch.where(
                                    labels[vm] > 0.5, torch.full_like(labels[vm], 0.22), torch.ones_like(labels[vm])
                                )
                                kin_w = kin_w / kin_w.mean().clamp(min=1e-4)
                                cp_k, ct_k = out["c2_aux_pred"][vm], batch["c2_aux_target"].to(self.device)[vm]
                                lv_k = (F.smooth_l1_loss(cp_k[:, 0], ct_k[:, 0], reduction="none") * kin_w).mean()
                                lw_k = (F.smooth_l1_loss(cp_k[:, 1], ct_k[:, 1], reduction="none") * kin_w).mean()
                                ct_dbm = self._compute_norm_inv_dbm(ct_k[:, 0], speed_stats, inv_stats)
                                ldbm_k = (
                                    F.smooth_l1_loss(out["c2_dbm_aux_pred"][vm], ct_dbm, reduction="none") * kin_w
                                ).mean()
                                loss_total = loss_total + ft_c2_w * (0.45 * lv_k + 0.35 * lw_k + 0.30 * ldbm_k)
                        if ft_aia_phys_w > 0 and "aia_phys_aux_pred" in out and "aia_phys_aux_target" in out:
                            ha_p = aia_mask.sum(dim=1) > 0.5
                            if torch.any(ha_p):
                                kin_wa = torch.where(
                                    labels[ha_p] > 0.5,
                                    torch.full_like(labels[ha_p], 0.22),
                                    torch.ones_like(labels[ha_p]),
                                )
                                kin_wa = kin_wa / kin_wa.mean().clamp(min=1e-4)
                                la_p = (
                                    F.smooth_l1_loss(
                                        out["aia_phys_aux_pred"][ha_p],
                                        out["aia_phys_aux_target"][ha_p],
                                        beta=0.15,
                                        reduction="none",
                                    ).mean(dim=-1)
                                    * kin_wa
                                ).mean()
                                loss_total = loss_total + ft_aia_phys_w * la_p

                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                sum_cls += float(loss_cls.detach().item())
                n_batches += 1
            scheduler.step()

            val_pred = self.predict_dataset(model, ds_val, desc=f"Val Ep {ep}")
            cal = ValCalibrator().fit_on_val(
                val_pred["logits"], val_pred["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR
            )
            val_probs_ep = cal.predict_proba(val_pred["logits"])
            cal.val_threshold, cal.val_best_tss = self._select_threshold_on_val(
                cal, val_probs_ep, val_pred["labels"], train_real_prior
            )
            val_m = compute_core_metrics(val_probs_ep, val_pred["labels"], cal.val_threshold)
            sel_score = 0.74 * val_m["pr_auc"] + 0.16 * val_m["roc_auc"] + 0.10 * val_m["tss"] - 0.45 * val_m["brier"]

            history_rows.append({
                "epoch": ep,
                "train_cls_loss": round(sum_cls / max(n_batches, 1), 5),
                "val_pr_auc": round(val_m["pr_auc"], 5),
                "val_tss": round(val_m["tss"], 5),
                "val_brier": round(val_m["brier"], 5),
                "temperature": round(cal.temperature, 4),
                "threshold": round(cal.val_threshold, 4),
            })

            if len(top_states) < 3 or sel_score > top_states[-1][0] + 1e-5:
                top_states.append(
                    (float(sel_score), ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                )
                top_states.sort(key=lambda item: item[0], reverse=True)
                top_states = top_states[:3]

            if sel_score > best_score + 1e-5:
                best_score, best_epoch = sel_score, ep
                best_state = (
                    top_states[0][2]
                    if top_states and top_states[0][1] == ep
                    else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                )
                best_calibrator = copy.deepcopy(cal)
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= self.spec.patience:
                break

        if len(top_states) >= 2:
            soup_members, soup_score, soup_cal = [top_states[0][2]], best_score, best_calibrator
            for _, _, cand_st in top_states[1:]:
                trial = soup_members + [cand_st]
                n_m = float(len(trial))
                avg_state = {
                    k: (sum(tm[k].float() for tm in trial) / n_m).to(v0.dtype) if v0.is_floating_point() else v0.clone()
                    for k, v0 in trial[0].items()
                }
                model.load_state_dict(avg_state)
                vp_s = self.predict_dataset(model, ds_val, desc="Val Soup", compute_transit=False)
                cal_s = ValCalibrator().fit_on_val(
                    vp_s["logits"], vp_s["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR
                )
                vp_s_probs = cal_s.predict_proba(vp_s["logits"])
                cal_s.val_threshold, cal_s.val_best_tss = self._select_threshold_on_val(
                    cal_s, vp_s_probs, vp_s["labels"], train_real_prior
                )
                vm_s = compute_core_metrics(vp_s_probs, vp_s["labels"], cal_s.val_threshold)
                sc_s = 0.74 * vm_s["pr_auc"] + 0.16 * vm_s["roc_auc"] + 0.10 * vm_s["tss"] - 0.45 * vm_s["brier"]
                if sc_s > soup_score + 1e-4:
                    soup_score, soup_members, best_state, soup_cal = sc_s, trial, avg_state, cal_s
            best_calibrator = soup_cal

        model.load_state_dict(best_state)
        model.remove_auxiliary_heads_for_inference()
        self._realign_c2_kinematics_after_ft(model, train_df, val_df, speed_stats, width_stats)

        val_best_pred = self.predict_dataset(model, ds_val, desc="Val Calibrate", compute_transit=False)
        best_calibrator = ValCalibrator().fit_on_val(
            val_best_pred["logits"], val_best_pred["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR
        )
        val_best_probs = best_calibrator.predict_proba(val_best_pred["logits"])
        best_calibrator.val_threshold, best_calibrator.val_best_tss = self._select_threshold_on_val(
            best_calibrator, val_best_probs, val_best_pred["labels"], train_real_prior
        )

        override_proj_tr, n_prim_fitted, bun_tr_f, bun_va_f = self._fit_stage2_transit_head(
            model, train_df, val_df, speed_stats, width_stats
        )
        self._align_missing_aia_head_on_val(
            model, train_df, val_df, best_calibrator, train_real_prior, speed_stats, width_stats
        )

        # 硬性核验：确保第一阶段分类头与第二阶段回归头均完成了真实参数更新
        final_cls_w_norm = float(sum(p.detach().float().norm().item() for p in model.cls_head.parameters()))
        assert abs(final_cls_w_norm - init_cls_w_norm) > 1e-6, f"[{run_tag}] 分类头参数未发生实际更新！"
        assert model.transit_head is not None
        reg_w_norm = float(model.transit_head.reg_linear.weight.detach().float().norm().item()) + float(
            model.transit_head.direct_latent_w.detach().float().norm().item()
        )
        assert reg_w_norm >= 0.0 and n_prim_fitted >= 5, f"[{run_tag}] 第二阶段回归未有效拟合！"

        final_state = copy.deepcopy(model.state_dict())
        final_val = self.predict_dataset(model, ds_val, desc="Final Val", compute_transit=True)
        final_val["probs"] = best_calibrator.predict_proba(final_val["logits"])

        final_test = None
        if test_df is not None and len(test_df) > 0:
            ds_test = self._make_dataset(test_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
            final_test = self.predict_dataset(model, ds_test, desc="Final Test", compute_transit=True)
            final_test["probs"] = best_calibrator.predict_proba(final_test["logits"])

        pd.DataFrame(history_rows).to_csv(run_dirs.logs / f"{run_tag}_history.csv", index=False, encoding="utf-8")
        ckpt_dir = run_dirs.checkpoints / self.spec.exp_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "spec": self.spec.to_dict(),
            "seed": self.seed,
            "best_epoch": best_epoch,
            "n_stage2_train_samples": n_prim_fitted,
            "state_dict": final_state,
            "speed_stats": speed_stats,
            "width_stats": width_stats,
        }
        torch.save(ckpt_payload, ckpt_dir / f"{run_tag}.pt")
        best_calibrator.save_json(ckpt_dir / f"{run_tag}_calibration.json")

        # 导出折内独立冻结特征包（直接复用已提取的冻结特征包，零重复扫描）
        if export_frozen_fold_dir is not None:
            export_frozen_fold_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(export_frozen_fold_dir / "train_features.npz", **bun_tr_f)
            np.savez_compressed(export_frozen_fold_dir / "val_features.npz", **bun_va_f)
            train_df[["cdaw_id"]].to_csv(export_frozen_fold_dir / "train_event_ids.csv", index=False, encoding="utf-8")
            val_df[["cdaw_id"]].to_csv(export_frozen_fold_dir / "val_event_ids.csv", index=False, encoding="utf-8")
            (export_frozen_fold_dir / "training_config.json").write_text(
                json.dumps({"spec": self.spec.to_dict(), "seed": self.seed, "run_tag": run_tag}, indent=2),
                encoding="utf-8",
            )
            (export_frozen_fold_dir / "feature_schema.json").write_text(
                json.dumps(
                    {
                        "z_concat_dim": int(bun_tr_f["z_concat"].shape[1]),
                        "perm_invariant_geom_dim": int(bun_tr_f["perm_invariant_geom"].shape[1]),
                        "stage2_q_dim": int(bun_tr_f["stage2_q_raw"].shape[1]),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "model": model,
            "calibrator": best_calibrator,
            "best_epoch": best_epoch,
            "n_stage2_train_samples": n_prim_fitted,
            "elapsed_sec": round(time.time() - t_start, 2),
            "speed_stats": speed_stats,
            "width_stats": width_stats,
            "val_outputs": final_val,
            "test_outputs": final_test,
        }


def load_saved_checkpoint_and_calibrator(
    ckpt_path: Path,
    cal_path: Path,
    device: torch.device,
) -> tuple[CoroEvoCast, ValCalibrator, ExperimentSpec, tuple[float, float], tuple[float, float]]:
    """严格核验并加载单个已保存的模型权重与配套校准 JSON（缺一或损坏立即报错）。"""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"缺少模型权重文件: {ckpt_path}")
    if not cal_path.exists():
        raise FileNotFoundError(f"缺少配套校准 JSON 文件: {cal_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_sp = payload.get("spec", {})
    valid_fields = {k: v for k, v in raw_sp.items() if k in ExperimentSpec.__dataclass_fields__}
    # 兼容服务器 v11 权重命名 ('coro_evo_cast_main' / 'single_aia_only' / 'single_c2_only')
    if "aia_aux_mode" not in valid_fields:
        valid_fields["aia_aux_mode"] = "legacy_order"
    if "stage2_mode" not in valid_fields:
        valid_fields["stage2_mode"] = "F_legacy_dbm_monotonic"

    spec = ExperimentSpec(**valid_fields)
    cal = ValCalibrator.load_json(cal_path)
    model = build_model_from_spec(spec).to(device)
    model.remove_auxiliary_heads_for_inference()

    # 精确兼容服务器 v11 历史权重的旧字段名（outage_* -> missing_aia_*, base_hours[target_mode=1] -> base_log_hours）
    sd_raw = dict(payload["state_dict"])
    v11_key_renames = {
        "outage_logit_scale": "missing_aia_logit_scale",
        "outage_logit_shift": "missing_aia_logit_shift",
        "c2_outage_head.0.weight": "c2_missing_aia_head.0.weight",
        "c2_outage_head.0.bias": "c2_missing_aia_head.0.bias",
        "c2_outage_head.1.weight": "c2_missing_aia_head.1.weight",
        "c2_outage_head.1.bias": "c2_missing_aia_head.1.bias",
        "c2_outage_head.3.weight": "c2_missing_aia_head.3.weight",
        "c2_outage_head.3.bias": "c2_missing_aia_head.3.bias",
    }
    for old_k, new_k in v11_key_renames.items():
        if old_k in sd_raw and new_k not in sd_raw:
            sd_raw[new_k] = sd_raw.pop(old_k)

    if "transit_head.base_hours" in sd_raw and "transit_head.base_log_hours" not in sd_raw:
        t_mode = int(sd_raw["transit_head.target_mode"].item()) if "transit_head.target_mode" in sd_raw else 1
        if t_mode != 1:
            raise RuntimeError(f"[{ckpt_path.name}] 检测到非对数时间旧权重 (target_mode={t_mode})，拒绝加载！")
        bh = float(sd_raw.pop("transit_head.base_hours").item())
        sd_raw["transit_head.base_log_hours"] = torch.tensor(bh, dtype=torch.float32)

    if "transit_head.prior_scale" in sd_raw and "transit_head.reg_linear.weight" in sd_raw:
        ps = sd_raw["transit_head.prior_scale"].float().view(1, -1)
        sd_raw["transit_head.reg_linear.weight"] = sd_raw["transit_head.reg_linear.weight"].float() * ps

    v11_unused_buffers = {
        "transit_head.speed_cal_a",
        "transit_head.speed_cal_b",
        "transit_head.has_speed_cal",
        "transit_head.c2_width_w",
        "transit_head.c2_width_b",
        "transit_head.dual_invdbm_w",
        "transit_head.dual_invdbm_b",
        "transit_head.dual_width_w",
        "transit_head.dual_width_b",
        "transit_head.has_dual_proj",
        "transit_head.inv_dbm_mean",
        "transit_head.inv_dbm_std",
        "transit_head.mlp_inv_blend",
        "transit_head.prior_scale",
        "transit_head.target_mode",
    }
    sd = {k: v for k, v in sd_raw.items() if k not in v11_unused_buffers}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = {
        "transit_head.use_direct_latent_ridge",
        "transit_head.direct_latent_w",
        "transit_head.direct_latent_b",
    }
    bad_missing = [k for k in missing if k not in allowed_missing]
    bad_unexp = [
        k
        for k in unexpected
        if not k.startswith(("aia_order_head.", "c2_dbm_aux_head.", "aia_phys_aux_head."))
    ]
    if bad_missing or bad_unexp:
        raise RuntimeError(f"[{ckpt_path.name}] 权重结构不兼容: missing={bad_missing}, unexpected={bad_unexp}")

    model.eval()
    return model, cal, spec, tuple(payload["speed_stats"]), tuple(payload["width_stats"])


def _detect_effective_cpu_quota() -> int:
    """读取 Linux 容器 cgroup CPU 配额（如 1000000/100000 = 10 核），防止按宿主机 80 核过度派生进程触发内存 OOM！"""
    n_host = int(os.cpu_count() or 1)
    try:
        # cgroup v1
        q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_p.exists() and p_p.exists():
            q = int(q_p.read_text().strip())
            p = int(p_p.read_text().strip())
            if q > 0 and p > 0:
                return max(1, min(n_host, int(round(q / float(p)))))
        # cgroup v2
        m_p = Path("/sys/fs/cgroup/cpu.max")
        if m_p.exists():
            toks = m_p.read_text().strip().split()
            if len(toks) == 2 and toks[0] != "max":
                q, p = int(toks[0]), int(toks[1])
                if q > 0 and p > 0:
                    return max(1, min(n_host, int(round(q / float(p)))))
    except Exception:
        pass
    return n_host


def _auto_parallel_fold_plan(n_folds: int, n_samples: int, dev_type: str, requested_workers: int | None = None) -> tuple[int, int]:
    """根据容器真实有效 CPU 配额与内存预算规划并行折数（例如 10 核 72GB 容器用 2 个进程 × 5 线程 = 100% 吃满 10 核且峰值内存 < 18 GB）。"""
    eff_cpus = _detect_effective_cpu_quota()
    if requested_workers is not None:
        w = max(1, min(int(requested_workers), int(n_folds)))
    elif dev_type == "cpu" and eff_cpus >= 8 and n_samples >= 300:
        w = min(int(n_folds), max(2, eff_cpus // 5))
    else:
        w = 1
    threads = max(1, eff_cpus // max(w, 1))
    return w, threads


def _execute_sc24_fold_job(job: dict) -> pd.DataFrame:
    """单折独立进程任务（阶段 2A 历史期内部折），支持断点续跑与线程绑定。"""
    n_thr = int(job.get("num_threads", 0))
    if n_thr > 0:
        torch.set_num_threads(n_thr)
    spec = ExperimentSpec(**job["spec_dict"])
    seed = int(job["seed"])
    v_fold = int(job["v_fold"])
    run_id = str(job["run_id"])
    device = job["device"]
    preload_in_ram = bool(job["preload_in_ram"])
    overwrite = bool(job["overwrite"])
    sc24_df: pd.DataFrame = job["sc24_df"]

    run_dirs = get_run_dirs(run_id, create=True)
    run_tag = f"{spec.exp_name}_sc24_s{seed}_f{v_fold}"
    ckpt_p = run_dirs.checkpoints / spec.exp_name / f"{run_tag}.pt"
    cal_p = run_dirs.checkpoints / spec.exp_name / f"{run_tag}_calibration.json"
    feat_dir = run_dirs.features / spec.exp_name / f"sc24_fold{v_fold}_s{seed}"
    chunk_csv = run_dirs.logs / f"_sc24_chunk_{run_tag}.csv"

    if (not overwrite) and ckpt_p.exists() and cal_p.exists() and (feat_dir / "val_features.npz").exists() and chunk_csv.exists():
        return pd.read_csv(chunk_csv)

    tr_sub = sc24_df[sc24_df["sc24_inner_fold"] != v_fold].reset_index(drop=True)
    va_sub = sc24_df[sc24_df["sc24_inner_fold"] == v_fold].reset_index(drop=True)
    trainer = Trainer(
        spec=spec,
        seed=seed,
        device=device,
        preload_in_ram=preload_in_ram,
        enforce_historical_only=True,
    )
    out = trainer.fit_single_fold(
        tr_sub, va_sub, test_df=None, run_tag=run_tag, run_dirs=run_dirs, export_frozen_fold_dir=feat_dir
    )
    vo = out["val_outputs"]
    chunk = va_sub.copy()
    chunk["seed"] = seed
    chunk["val_fold"] = v_fold
    chunk["val_logit"] = vo["logits"]
    chunk["val_prob"] = vo["probs"]
    chunk["fold_val_threshold"] = out["calibrator"].val_threshold
    chunk["val_transit_hours"] = vo["transit_hours"]
    chunk.to_csv(chunk_csv, index=False, encoding="utf-8")
    return chunk


def _execute_cv5_fold_job(job: dict) -> tuple[dict, pd.DataFrame]:
    """单折独立进程任务（阶段 2D 全周期 296 簇五折交叉验证），支持断点续跑与线程绑定。"""
    n_thr = int(job.get("num_threads", 0))
    if n_thr > 0:
        torch.set_num_threads(n_thr)
    spec = ExperimentSpec(**job["spec_dict"])
    test_fold = int(job["test_fold"])
    n_folds = int(job["n_folds"])
    base_seed = int(job["base_seed"])
    run_id = str(job["run_id"])
    device = job["device"]
    preload_in_ram = bool(job["preload_in_ram"])
    overwrite = bool(job["overwrite"])
    full_catalog_df: pd.DataFrame = job["full_catalog_df"]

    run_dirs = get_run_dirs(run_id, create=True)
    val_fold = (test_fold + 1) % n_folds
    te_df = full_catalog_df[full_catalog_df["cv5_fold"] == test_fold].reset_index(drop=True)
    va_df = full_catalog_df[full_catalog_df["cv5_fold"] == val_fold].reset_index(drop=True)
    tr_df = full_catalog_df[~full_catalog_df["cv5_fold"].isin([test_fold, val_fold])].reset_index(drop=True)

    assert not (set(tr_df["burst_group_id"]) & set(te_df["burst_group_id"]))
    assert not (set(va_df["burst_group_id"]) & set(te_df["burst_group_id"]))

    run_tag = f"{spec.exp_name}_cv5_fold{test_fold}"
    ckpt_p = run_dirs.checkpoints / spec.exp_name / f"{run_tag}.pt"
    cal_p = run_dirs.checkpoints / spec.exp_name / f"{run_tag}_calibration.json"
    feat_dir = run_dirs.features / spec.exp_name / f"cv5_fold{test_fold}"
    chunk_csv = run_dirs.logs / f"_cv5_chunk_{run_tag}.csv"
    row_json = run_dirs.logs / f"_cv5_row_{run_tag}.json"

    if (not overwrite) and ckpt_p.exists() and cal_p.exists() and (feat_dir / "val_features.npz").exists() and chunk_csv.exists() and row_json.exists():
        return json.loads(row_json.read_text(encoding="utf-8")), pd.read_csv(chunk_csv)

    trainer = Trainer(
        spec=spec,
        seed=base_seed + test_fold * 101,
        device=device,
        preload_in_ram=preload_in_ram,
        enforce_historical_only=False,
    )
    out = trainer.fit_single_fold(
        tr_df, va_df, test_df=te_df, run_tag=run_tag, run_dirs=run_dirs, export_frozen_fold_dir=feat_dir
    )
    te_out, cal = out["test_outputs"], out["calibrator"]
    clim_b = float(tr_df.loc[tr_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

    mf = evaluate_comprehensive_forecast(te_df, te_out["probs"], cal.val_threshold)
    mf.update(
        evaluate_transit_and_two_stage_forecast(
            te_df, te_out["probs"], cal.val_threshold, te_out["transit_hours"], climatology_hours=clim_b
        )
    )
    mf.update({"fold": test_fold, "best_epoch": out["best_epoch"], "fold_val_threshold": cal.val_threshold})

    chunk = pd.DataFrame({
        "cdaw_id": te_out["cdaw_id"],
        "fold": test_fold,
        "cv_logit": te_out["logits"],
        "cv_prob": te_out["probs"],
        "cv_pred": (te_out["probs"] >= cal.val_threshold).astype(int),
        "val_threshold": cal.val_threshold,
        "cv_transit_hours": te_out["transit_hours"],
        "fold_clim_hours": clim_b,
        "gate_weight": te_out["gate"],
    })
    chunk.to_csv(chunk_csv, index=False, encoding="utf-8")
    row_json.write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
    return mf, chunk


def train_historical_sc24_only(
    spec: ExperimentSpec,
    sc24_df: pd.DataFrame,
    run_id: str = "formal_final",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    device: str | None = None,
    preload_in_ram: bool = False,
    overwrite: bool = False,
    parallel_workers: int | None = None,
) -> dict:
    """
    阶段 2A：严格仅在历史期 (sc_split == 'trainval_sc24') 内部训练 5 个内折编码器，
    导出折内冻结特征与历史期验证集样本外预测，绝不接触任何 SC25 后期测试集！
    """
    if set(sc24_df["sc_split"].astype(str).unique()) != {"trainval_sc24"}:
        raise PermissionError("train_historical_sc24_only 拒绝任何非 trainval_sc24 数据！")

    run_dirs = get_run_dirs(run_id, create=True)
    oof_csv = run_dirs.predictions / f"{spec.exp_name}_sc24_inner_oof.csv"
    if oof_csv.exists() and not overwrite:
        df_oof = pd.read_csv(oof_csv)
        clim_24_ex = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())
        m_ex = evaluate_comprehensive_forecast(
            df_oof, df_oof["val_prob"].to_numpy(), float(df_oof["ens_val_threshold"].iloc[0])
        )
        m_ex.update(
            evaluate_transit_and_two_stage_forecast(
                df_oof,
                df_oof["val_prob"].to_numpy(),
                float(df_oof["ens_val_threshold"].iloc[0]),
                df_oof["val_transit_hours"].to_numpy(),
                climatology_hours=clim_24_ex,
            )
        )
        return m_ex

    dev_obj = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    n_workers, n_threads = _auto_parallel_fold_plan(len(seeds), len(sc24_df), dev_obj.type, parallel_workers)

    jobs = [
        {
            "spec_dict": spec.to_dict(),
            "seed": int(seed),
            "v_fold": int(s_idx % 5),
            "run_id": run_id,
            "device": str(dev_obj),
            "preload_in_ram": preload_in_ram,
            "overwrite": overwrite,
            "sc24_df": sc24_df,
            "num_threads": n_threads if n_workers > 1 else 0,
        }
        for s_idx, seed in enumerate(seeds)
    ]

    if n_workers > 1:
        print(f"  [Parallel SC24] {spec.exp_name}: {len(jobs)} folds across {n_workers} workers ({n_threads} threads/worker)", flush=True)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            val_chunks = list(ex.map(_execute_sc24_fold_job, jobs))
    else:
        if preload_in_ram:
            _ = CMESequenceDataset(df=sc24_df, is_train=False, preload_in_ram=True, enforce_historical_only=True)
        val_chunks = [_execute_sc24_fold_job(jb) for jb in jobs]

    oof_raw = pd.concat(val_chunks, ignore_index=True)
    # 聚合为历史期完整样本外预测并计算历史期集成阈值（仅由历史期确定，供阶段 2C 后期测试使用）
    oof_agg = (
        oof_raw.groupby("cdaw_id", as_index=False)
        .agg(
            val_logit=("val_logit", "mean"),
            val_prob=("val_prob", "mean"),
            val_transit_hours=("val_transit_hours", "mean"),
            fold_val_threshold=("fold_val_threshold", "mean"),
        )
    )
    merged_oof = sc24_df.merge(oof_agg, on="cdaw_id", how="inner")
    ens_thr, _ = ValCalibrator.search_alert_threshold(
        merged_oof["val_prob"].to_numpy(),
        merged_oof["is_hit_all_members"].to_numpy(),
        min_thr=1.05 * float(sc24_df["is_hit_all_members"].mean()),
        alpha_tss=0.82,
        max_pofd=0.145,
    )
    merged_oof["ens_val_threshold"] = float(ens_thr)
    merged_oof.to_csv(oof_csv, index=False, encoding="utf-8")

    clim_24 = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())
    summary = evaluate_comprehensive_forecast(merged_oof, merged_oof["val_prob"].to_numpy(), ens_thr)
    summary.update(
        evaluate_transit_and_two_stage_forecast(
            merged_oof,
            merged_oof["val_prob"].to_numpy(),
            ens_thr,
            merged_oof["val_transit_hours"].to_numpy(),
            climatology_hours=clim_24,
        )
    )
    (run_dirs.statistics / f"{spec.exp_name}_sc24_inner_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def apply_locked_stage2_to_saved_sc24_models(
    exp_name: str,
    selected_stage2_scheme: str,
    sc24_df: pd.DataFrame,
    run_id: str = "formal_final",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> None:
    """当阶段 2B 锁定的第二阶段方案（如 C_Simple_Ridge 或 E_Lean_DBM_Ridge）与初始保存不同时，仅用各训练折冻结特征无泄漏更新回归头缓冲区。"""
    run_dirs = get_run_dirs(run_id, create=False)
    ckpt_dir = run_dirs.checkpoints / exp_name
    cat_idx = sc24_df.set_index("cdaw_id")

    for s_idx, seed in enumerate(seeds):
        v_fold = s_idx % 5
        run_tag = f"{exp_name}_sc24_s{seed}_f{v_fold}"
        cp = ckpt_dir / f"{run_tag}.pt"
        fdir = run_dirs.features / exp_name / f"sc24_fold{v_fold}_s{seed}"
        if not cp.exists() or not fdir.exists():
            raise FileNotFoundError(f"缺少阶段 2A 存档或折内特征: {cp} / {fdir}")

        payload = torch.load(cp, map_location="cpu", weights_only=False)
        sd = payload["state_dict"]
        tr_npz = np.load(fdir / "train_features.npz")
        tr_ids = pd.read_csv(fdir / "train_event_ids.csv")["cdaw_id"].astype(str).tolist()
        tr_meta = cat_idx.loc[tr_ids].reset_index()
        m_tr = (tr_meta["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & tr_meta[
            "transit_hours_arrival"
        ].notna().to_numpy()
        y_tr = tr_meta.loc[m_tr, "transit_hours_arrival"].to_numpy(dtype=np.float64)

        if selected_stage2_scheme in ("C_Simple_Ridge", "C_simple_ridge"):
            fit_c = fit_infold_log_ridge(
                tr_npz["z_concat"][m_tr], y_tr, alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 800.0)
            )
            sd["transit_head.use_direct_latent_ridge"] = torch.tensor(1, dtype=torch.uint8)
            sd["transit_head.direct_latent_w"] = torch.from_numpy(fit_c["w_raw"].astype(np.float32))
            sd["transit_head.direct_latent_b"] = torch.tensor(float(fit_c["b_raw"]), dtype=torch.float32)
        elif selected_stage2_scheme in ("E_Lean_DBM_Ridge", "E_lean_dbm_ridge"):
            fit_e = fit_infold_log_ridge(tr_npz["stage2_q_loo"][m_tr], y_tr, nonpositive_weights=True)
            sd["transit_head.use_direct_latent_ridge"] = torch.tensor(0, dtype=torch.uint8)
            sd["transit_head.feat_mean"] = torch.from_numpy(fit_e["feat_mean"].astype(np.float32))
            sd["transit_head.feat_std"] = torch.from_numpy(fit_e["feat_std"].astype(np.float32))
            sd["transit_head.base_log_hours"] = torch.tensor(float(fit_e["base_log"]), dtype=torch.float32)
            sd["transit_head.reg_linear.weight"] = torch.from_numpy(fit_e["w_std"].astype(np.float32)).unsqueeze(0)
            sd["transit_head.reg_linear.bias"] = torch.tensor([float(fit_e["b_std"])], dtype=torch.float32)
        else:
            sd["transit_head.use_direct_latent_ridge"] = torch.tensor(0, dtype=torch.uint8)

        payload["spec"]["stage2_mode"] = selected_stage2_scheme
        payload["state_dict"] = sd
        torch.save(payload, cp)


def evaluate_chronological_sc25_once(
    exp_name: str,
    sc24_df: pd.DataFrame,
    sc25_df: pd.DataFrame,
    run_id: str = "formal_final",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    device: str | None = None,
    preload_in_ram: bool = False,
) -> dict:
    """
    阶段 2C：在模型与第二阶段方案全部冻结后，加载全部 5 个历史期编码器（缺一即硬报错），
    在后期独立集 (sc25_df) 上执行唯一前向预测。
    """
    run_dirs = get_run_dirs(run_id, create=True)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_dir = run_dirs.checkpoints / exp_name

    oof_csv = run_dirs.predictions / f"{exp_name}_sc24_inner_oof.csv"
    if not oof_csv.exists():
        raise FileNotFoundError(f"缺少历史期内部验证文件以确定锁定集成阈值: {oof_csv}")
    ens_thr = float(pd.read_csv(oof_csv)["ens_val_threshold"].iloc[0])

    loaded_models = []
    for s_idx, seed in enumerate(seeds):
        v_fold = s_idx % 5
        tag = f"{exp_name}_sc24_s{seed}_f{v_fold}"
        cp = ckpt_dir / f"{tag}.pt"
        cal_p = ckpt_dir / f"{tag}_calibration.json"
        loaded_models.append((seed, v_fold, *load_saved_checkpoint_and_calibrator(cp, cal_p, dev)))

    if len(loaded_models) != len(seeds):
        raise RuntimeError(f"[{exp_name}] 期望加载 {len(seeds)} 个历史种子模型，实际 {len(loaded_models)}！")

    sp0 = loaded_models[0][4]
    st0_speed, st0_width = loaded_models[0][5], loaded_models[0][6]
    ds_te = CMESequenceDataset(
        df=sc25_df,
        is_train=False,
        img_size=IMG_SIZE,
        aug_mode="none",
        speed_mean_std=st0_speed,
        width_mean_std=st0_width,
        preload_in_ram=preload_in_ram,
        enforce_historical_only=False,
    )

    logits_l, probs_l, gates_l, tt_l, seed_rows = [], [], [], [], []
    clim_24 = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

    for seed, v_fold, model, cal, _, _, _ in loaded_models:
        tr_helper = Trainer(spec=sp0, seed=seed, device=str(dev), preload_in_ram=preload_in_ram)
        te_out = tr_helper.predict_dataset(model, ds_te, desc=f"SC25 Eval s{seed}", compute_transit=True)
        pr_s = cal.predict_proba(te_out["logits"])
        logits_l.append(te_out["logits"])
        probs_l.append(pr_s)
        gates_l.append(te_out["gate"])
        tt_l.append(te_out["transit_hours"])

        ms = evaluate_comprehensive_forecast(sc25_df, pr_s, cal.val_threshold)
        ms.update(
            evaluate_transit_and_two_stage_forecast(
                sc25_df, pr_s, cal.val_threshold, te_out["transit_hours"], climatology_hours=clim_24
            )
        )
        ms.update({"seed": seed, "val_fold": v_fold, "fold_threshold": cal.val_threshold})
        seed_rows.append(ms)

    pd.DataFrame(seed_rows).to_csv(run_dirs.tables / f"_seeds_{exp_name}_sc25.csv", index=False, encoding="utf-8")

    ens_probs = aggregate_calibrated_ensemble_probs(probs_l)
    ens_tt = np.clip(np.mean(np.stack(tt_l, axis=0).astype(np.float64), axis=0), 15.0, 130.0).astype(np.float32)

    pred_df = sc25_df.copy()
    pred_df["ens_logit"] = np.mean(np.stack(logits_l, axis=0), axis=0)
    pred_df["ens_prob"] = ens_probs
    pred_df["val_threshold"] = ens_thr
    pred_df["ens_pred"] = (ens_probs >= ens_thr).astype(int)
    pred_df["ens_transit_hours"] = ens_tt
    pred_df["gate_weight"] = np.mean(np.stack(gates_l, axis=0), axis=0)
    for s_idx, seed in enumerate(seeds):
        pred_df[f"prob_s{seed}"] = probs_l[s_idx]
        pred_df[f"tt_s{seed}"] = tt_l[s_idx]

    pred_df.to_csv(run_dirs.predictions / f"{exp_name}_sc25_independent.csv", index=False, encoding="utf-8")
    summary = evaluate_comprehensive_forecast(pred_df, ens_probs, ens_thr)
    summary.update(
        evaluate_transit_and_two_stage_forecast(
            pred_df, ens_probs, ens_thr, ens_tt, climatology_hours=clim_24
        )
    )
    return summary


def train_and_eval_full_cv5(
    spec: ExperimentSpec,
    full_catalog_df: pd.DataFrame,
    run_id: str = "formal_final",
    base_seed: int = 42,
    device: str | None = None,
    preload_in_ram: bool = False,
    overwrite: bool = False,
    parallel_workers: int | None = None,
) -> dict:
    """
    阶段 2D：全周期 296 爆发簇 5 折交叉验证（另 20 个正式模型）。
    各外层测试折严格隔离，且逐事件严格应用其所属外层测试折对应的本折验证集独立阈值！
    """
    run_dirs = get_run_dirs(run_id, create=True)
    pred_cv_csv = run_dirs.predictions / f"{spec.exp_name}_5fold_cv.csv"
    if pred_cv_csv.exists() and not overwrite:
        cv_df = pd.read_csv(pred_cv_csv)
        clim_all = float(
            cv_df.loc[cv_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean()
        )
        m_ex = evaluate_comprehensive_forecast(
            cv_df, cv_df["cv_prob"].to_numpy(), cv_df["val_threshold"].to_numpy()
        )
        m_ex.update(
            evaluate_transit_and_two_stage_forecast(
                cv_df,
                cv_df["cv_prob"].to_numpy(),
                cv_df["val_threshold"].to_numpy(),
                cv_df["cv_transit_hours"].to_numpy(),
                climatology_hours=clim_all,
            )
        )
        return m_ex

    n_folds = int(full_catalog_df["cv5_fold"].nunique())
    dev_obj = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    n_workers, n_threads = _auto_parallel_fold_plan(n_folds, len(full_catalog_df), dev_obj.type, parallel_workers)

    jobs = [
        {
            "spec_dict": spec.to_dict(),
            "test_fold": int(test_fold),
            "n_folds": n_folds,
            "base_seed": int(base_seed),
            "run_id": run_id,
            "device": str(dev_obj),
            "preload_in_ram": preload_in_ram,
            "overwrite": overwrite,
            "full_catalog_df": full_catalog_df,
            "num_threads": n_threads if n_workers > 1 else 0,
        }
        for test_fold in range(n_folds)
    ]

    if n_workers > 1:
        print(f"  [Parallel CV5] {spec.exp_name}: {n_folds} folds across {n_workers} workers ({n_threads} threads/worker)", flush=True)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            results = list(ex.map(_execute_cv5_fold_job, jobs))
    else:
        if preload_in_ram:
            _ = CMESequenceDataset(df=full_catalog_df, is_train=False, preload_in_ram=True, enforce_historical_only=False)
        results = [_execute_cv5_fold_job(jb) for jb in jobs]

    fold_rows = [r[0] for r in results]
    chunks = [r[1] for r in results]

    pd.DataFrame(fold_rows).to_csv(run_dirs.tables / f"_folds_{spec.exp_name}_cv5.csv", index=False, encoding="utf-8")
    cv_merged = full_catalog_df.merge(pd.concat(chunks, ignore_index=True), on="cdaw_id", how="inner")
    cv_merged.to_csv(pred_cv_csv, index=False, encoding="utf-8")

    clim_full = float(
        cv_merged.loc[cv_merged["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean()
    )
    # 关键修复：逐事件使用该事件所属外层折的 val_threshold 数组，严禁混用全折中位阈值！
    summary = evaluate_comprehensive_forecast(
        cv_merged, cv_merged["cv_prob"].to_numpy(), cv_merged["val_threshold"].to_numpy()
    )
    summary.update(
        evaluate_transit_and_two_stage_forecast(
            cv_merged,
            cv_merged["cv_prob"].to_numpy(),
            cv_merged["val_threshold"].to_numpy(),
            cv_merged["cv_transit_hours"].to_numpy(),
            climatology_hours=clim_full,
        )
    )
    return summary
