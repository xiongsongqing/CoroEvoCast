# -*- coding: utf-8 -*-
"""
Training, validation-only calibration, and evaluation engine (trainer.py).

Implements the exact pipeline described in Section 3 and Appendix Table A1:
  1. In-fold encoder pretraining (14 epochs on all wide-angle CMEs in the training fold);
  2. Stage-1 Earth-arrival fine-tuning (up to 28 epochs, patience 8, 1:3 balanced batches)
     with top-3 validation greedy weight averaging (Model Soup) and post-finetune
     kinematic linear head realignment on the natural training distribution;
  3. Validation-only prior-shift correction, temperature scaling, and TSS/HSS threshold selection;
  4. Frozen-encoder Stage-2 transit-time calibration (closed-form LOO ridge onto u = -ln T_DBM)
     and equal-weight non-positive convex regression in ln(T) space (Eqs. 3-4);
  5. Evaluation under (a) full 296 burst-cluster 5-fold CV and (b) SC24 -> SC25 independent test.
"""

from __future__ import annotations

import copy
import os
import random
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.calibration import ValCalibrator, _logit, aggregate_calibrated_ensemble_probs
from src.config import (
    BATCH_NEG,
    BATCH_POS,
    BATCH_PRIOR,
    CATALOG_PATH,
    CHECKPOINTS_DIR,
    DEFAULT_SEEDS,
    FEATURES_PATH,
    LOGS_DIR,
    PREDICTIONS_DIR,
    TABLES_DIR,
    ExperimentSpec,
    ensure_output_dirs,
)
from src.dataset import BalancedBatchSampler, CMESequenceDataset, FastGPUBatchLoader
from src.metrics import compute_core_metrics, evaluate_comprehensive_forecast, evaluate_transit_and_two_stage_forecast
from src.model import CoroEvoCast, OnlineTransitHead


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_from_spec(spec: ExperimentSpec) -> CoroEvoCast:
    return CoroEvoCast(
        modality=spec.modality,
        embed_dim=spec.embed_dim,
        tcn_dim=spec.embed_dim + 8,
        z_dim=64,
        dropout=spec.dropout,
        temporal_arch=spec.temporal_arch,
        enable_transit_forecast=spec.enable_transit_forecast,
    )


def compute_train_aux_stats(train_df: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute log1p(speed) and angular-width mean/std strictly from the training fold."""
    sp = train_df["cdaw_linear_speed_kms"].dropna().to_numpy(dtype=np.float32)
    sp = sp[sp > 0]
    log_sp = np.log1p(sp) if len(sp) > 0 else np.array([6.2], dtype=np.float32)
    wd = train_df["width_deg"].dropna().to_numpy(dtype=np.float32)
    if len(wd) == 0:
        wd = np.array([200.0], dtype=np.float32)
    return (float(log_sp.mean()), max(float(log_sp.std()), 0.1)), (float(wd.mean()), max(float(wd.std()), 10.0))


class Trainer:
    """Manages in-fold pretraining, fine-tuning, Stage-2 regression, calibration, and inference."""

    def __init__(
        self,
        spec: ExperimentSpec,
        seed: int = 42,
        device: str | None = None,
        preload_in_ram: bool = False,
        num_workers: int = 0,
        show_batch_bar: bool = True,
    ) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        self.preload_in_ram = bool(preload_in_ram)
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
            img_size=self.spec.img_size,
            aug_mode=self.spec.aug_mode if is_train else "none",
            frame_drop_range=self.spec.frame_drop_range,
            aia_modality_drop_prob=self.spec.aia_modality_drop_prob,
            mask_out_aia=mask_out_aia,
            speed_mean_std=speed_stats,
            width_mean_std=width_stats,
            preload_in_ram=self.preload_in_ram,
            seed=self.seed,
        )

    @staticmethod
    def _solve_dbm_hours_np(v0_kms: np.ndarray, gamma_1e7: float = 0.20, w_sw: float = 400.0) -> np.ndarray:
        """Vectorized 1D DBM transit time (Eq. 3; Vrsnak et al. 2013) from 5 R_sun to 1 AU."""
        dist_km = 1.461e8
        g = gamma_1e7 * 1e-7
        dv = v0_kms - w_sw
        abs_dv = np.abs(dv)
        sgn = np.where(dv >= 0.0, 1.0, -1.0)
        lo = np.full_like(v0_kms, 14.0, dtype=np.float64)
        hi = np.full_like(v0_kms, 140.0, dtype=np.float64)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            t_sec = mid * 3600.0
            drag = np.where(abs_dv > 1.0, sgn * np.log1p(np.maximum(g * abs_dv * t_sec, 0.0)) / g, dv * t_sec)
            s = w_sw * t_sec + drag
            lo = np.where(s < dist_km, mid, lo)
            hi = np.where(s >= dist_km, mid, hi)
        return 0.5 * (lo + hi)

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
        use_aia: bool,
        speed_stats: tuple[float, float],
        inv_stats: tuple[float, float],
    ) -> tuple[torch.Tensor, float, float]:
        aux_total = out["logits"].new_tensor(0.0)
        c2_val, aia_val = 0.0, 0.0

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
                    loss_c2 = 0.60 * F.smooth_l1_loss(pred[:, 0], tgt[:, 0]) + 0.40 * F.smooth_l1_loss(pred[:, 1], tgt[:, 1])
                aux_total = aux_total + loss_c2
                c2_val = float(loss_c2.detach().item())

        if use_aia and "aia_phys_aux_pred" in out and "aia_phys_aux_target" in out:
            has_aia_p = batch["aia_mask"].to(self.device).sum(dim=1) > 0.5
            if torch.any(has_aia_p):
                loss_aia_phys = F.smooth_l1_loss(
                    out["aia_phys_aux_pred"][has_aia_p],
                    out["aia_phys_aux_target"][has_aia_p],
                    beta=0.15,
                )
                aux_total = aux_total + 0.45 * loss_aia_phys
                aia_val += float(loss_aia_phys.detach().item())

        if use_aia and "aia_order_logit" in out:
            valid_a = batch["aia_order_valid"].to(self.device) > 0.5
            if torch.any(valid_a):
                ord_tgt_smooth = batch["aia_order_label"].to(self.device)[valid_a] * 0.96 + 0.02
                loss_ord = F.binary_cross_entropy_with_logits(out["aia_order_logit"][valid_a], ord_tgt_smooth)
                aux_total = aux_total + 0.15 * loss_ord
                aia_val += float(loss_ord.detach().item())

        return aux_total, c2_val, aia_val

    def _can_use_fast_gpu_loader(self, ds: CMESequenceDataset) -> bool:
        return (
            self.device.type == "cuda"
            and self.preload_in_ram
            and getattr(ds, "_packed_pool", None) is not None
        )

    @torch.no_grad()
    def predict_dataset(
        self,
        model: CoroEvoCast,
        dataset: CMESequenceDataset,
        desc: str = "Evaluating",
        batch_size: int = 64,
        compute_transit: bool = False,
    ) -> dict[str, np.ndarray | list[str]]:
        model.eval()
        loader = (
            FastGPUBatchLoader(dataset, device=self.device, batch_size=batch_size, shuffle=False, need_aia_order=False, seed=self.seed)
            if self._can_use_fast_gpu_loader(dataset)
            else DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=self.num_workers)
        )
        all_ids: list[str] = []
        all_logits, all_labels, all_gates, all_tt = [], [], [], []
        mask_aia = bool(dataset.mask_out_aia)

        for batch in tqdm(loader, desc=f"  └─ [{desc}]", leave=False, dynamic_ncols=True, disable=not self.show_batch_bar):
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
            all_tt.append(out["transit_hours"].float().cpu().numpy() if "transit_hours" in out else np.full(len(batch["cdaw_id"]), 67.5, dtype=np.float32))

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
        """Closed-form weighted LOO ridge calibration onto u = -ln T_DBM(V0) strictly within train/val folds."""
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
    def _collect_kin_proj_inputs(
        self,
        model: CoroEvoCast,
        df_sub: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
    ) -> dict[str, np.ndarray]:
        assert model.transit_head is not None
        ds_s = self._make_dataset(df_sub, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        loader = (
            FastGPUBatchLoader(ds_s, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed)
            if self._can_use_fast_gpu_loader(ds_s)
            else DataLoader(ds_s, batch_size=64, shuffle=False, num_workers=0)
        )
        model.eval()
        xc2_l, xaia_l = [], []
        for batch in loader:
            c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
            c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
            aia_seq = batch["aia_seq"].to(self.device, non_blocking=True)
            aia_mask = batch["aia_mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                c2_tt_in = model._to_unordered_bag_frames(c2_seq, c2_mask) if model.temporal_arch == "mean_pool" else c2_seq
                aia_tt_in = model._to_unordered_bag_frames(aia_seq, aia_mask) if model.temporal_arch == "mean_pool" else aia_seq
                z_c2 = model.encode_c2(c2_seq, c2_mask) if model.modality in ("dual", "c2_only") else None
                z_aia = model.encode_aia(aia_seq, aia_mask) if model.modality in ("dual", "aia_only") else None
                pk = model.transit_head.extract_raw_kin_inputs(c2_tt_in, c2_mask, aia_tt_in, aia_mask, z_c2, z_aia)
            if isinstance(pk["x_c2"], torch.Tensor):
                xc2_l.append(pk["x_c2"].float().cpu().numpy())
            if isinstance(pk["x_aia"], torch.Tensor):
                xaia_l.append(pk["x_aia"].float().cpu().numpy())

        res: dict[str, np.ndarray] = {"v_cdaw": df_sub["cdaw_linear_speed_kms"].fillna(-1.0).to_numpy(dtype=np.float64)}
        if xc2_l:
            res["x_c2"] = np.concatenate(xc2_l, axis=0)
        if xaia_l:
            res["x_aia"] = np.concatenate(xaia_l, axis=0)
        return res

    @torch.no_grad()
    def _extract_transit_features(
        self,
        model: CoroEvoCast,
        dataset: CMESequenceDataset,
        override_proj_np: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        assert model.transit_head is not None
        model.eval()
        loader = (
            FastGPUBatchLoader(dataset, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed)
            if self._can_use_fast_gpu_loader(dataset)
            else DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        )
        vecs, offset = [], 0
        for batch in loader:
            c2_seq = batch["c2_seq"].to(self.device, non_blocking=True)
            c2_mask = batch["c2_mask"].to(self.device, non_blocking=True)
            aia_seq = batch["aia_seq"].to(self.device, non_blocking=True)
            aia_mask = batch["aia_mask"].to(self.device, non_blocking=True)
            bs = int(c2_seq.size(0))
            ov_batch = (
                {k: torch.from_numpy(v[offset : offset + bs].astype(np.float32)).to(self.device) for k, v in override_proj_np.items()}
                if override_proj_np is not None
                else None
            )
            offset += bs
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                c2_tt_in = model._to_unordered_bag_frames(c2_seq, c2_mask) if model.temporal_arch == "mean_pool" else c2_seq
                aia_tt_in = model._to_unordered_bag_frames(aia_seq, aia_mask) if model.temporal_arch == "mean_pool" else aia_seq
                z_c2 = model.encode_c2(c2_seq, c2_mask) if model.modality in ("dual", "c2_only") else None
                z_aia = model.encode_aia(aia_seq, aia_mask) if model.modality in ("dual", "aia_only") else None
                fv = model.transit_head.build_feature_vector(
                    c2_tt_in, c2_mask, aia_tt_in, aia_mask, z_c2, z_aia, override_proj=ov_batch
                )
            vecs.append(fv.float().cpu().numpy())
        return np.concatenate(vecs, axis=0)

    def _fit_stage2_transit_head(
        self,
        model: CoroEvoCast,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
    ) -> None:
        """Fit frozen-encoder Stage-2 DBM LOO ridge projections and equal-weight non-positive ln(T) regression."""
        tt_head = model.transit_head
        if tt_head is None or "transit_hours_arrival" not in train_df.columns:
            return

        prim_tr = train_df[
            (train_df["is_hit_primary_any"].fillna(0).astype(int) == 1) & train_df["transit_hours_arrival"].notna()
        ].reset_index(drop=True)
        if len(prim_tr) < 8:
            return
        prim_va = val_df[
            (val_df["is_hit_primary_any"].fillna(0).astype(int) == 1) & val_df["transit_hours_arrival"].notna()
        ].reset_index(drop=True)

        tt_head.speed_log_mean.fill_(float(speed_stats[0]))
        tt_head.speed_log_std.fill_(float(speed_stats[1]))
        prim_mask_tr = (
            (train_df["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1)
            & train_df["transit_hours_arrival"].notna().to_numpy()
        )
        override_proj_tr: dict[str, np.ndarray] = {}

        # Stage 2A: In-fold closed-form LOO ridge calibration onto u = -ln T_DBM(V0, w_sw=450 km/s)
        pk_tr = self._collect_kin_proj_inputs(model, train_df, speed_stats, width_stats)
        pk_va = self._collect_kin_proj_inputs(model, val_df, speed_stats, width_stats)
        v_tr, v_va = pk_tr["v_cdaw"], pk_va["v_cdaw"]
        mv_tr, mv_va = v_tr > 0.0, v_va > 0.0

        if int(mv_tr.sum()) >= 15:
            y_u_tr = np.zeros_like(v_tr, dtype=np.float64)
            y_u_tr[mv_tr] = -np.log(self._solve_dbm_hours_np(np.clip(v_tr[mv_tr], 150.0, 3200.0), 0.20, 450.0))
            y_u_va = np.zeros_like(v_va, dtype=np.float64)
            if np.any(mv_va):
                y_u_va[mv_va] = -np.log(self._solve_dbm_hours_np(np.clip(v_va[mv_va], 150.0, 3200.0), 0.20, 450.0))

            w_fast = np.where(v_tr >= 900.0, 2.0, 1.0)
            w_front_tr = w_fast.copy()
            if "aia_is_active_disk" in train_df.columns:
                act_tr = train_df["aia_is_active_disk"].fillna(0).to_numpy(dtype=np.int32)
                w_front_tr = np.where(act_tr == 1, 3.5, 1.0) * w_fast

            dev = tt_head.c2_invdbm_w.device
            if model.modality in ("dual", "c2_only") and "x_c2" in pk_tr:
                w_c2v, b_c2v, u_c2_loo = self._fit_closed_form_loo_ridge(
                    pk_tr["x_c2"], y_u_tr, mv_tr, pk_va["x_c2"], y_u_va, mv_va,
                    w_tr=(w_front_tr if model.modality == "dual" else w_fast),
                )
                tt_head.c2_invdbm_w.copy_(torch.from_numpy(w_c2v).to(dev))
                tt_head.c2_invdbm_b.fill_(b_c2v)
                tt_head.has_c2_proj.fill_(1)
                override_proj_tr["invdbm_c2"] = np.clip(u_c2_loo[prim_mask_tr], -5.0, -2.5)

            if model.modality in ("dual", "aia_only") and "x_aia" in pk_tr:
                w_av, b_av, u_aia_loo = self._fit_closed_form_loo_ridge(
                    pk_tr["x_aia"], y_u_tr, mv_tr, pk_va["x_aia"], y_u_va, mv_va,
                    w_tr=w_front_tr,
                )
                tt_head.aia_invdbm_w.copy_(torch.from_numpy(w_av).to(dev))
                tt_head.aia_invdbm_b.fill_(b_av)
                tt_head.has_aia_proj.fill_(1)
                override_proj_tr["invdbm_aia"] = np.clip(u_aia_loo[prim_mask_tr], -5.0, -2.5)

        # Stage 2B: Equal-weight non-positive convex regression in ln(T) space (Eq. 4)
        ds_tt_tr = self._make_dataset(prim_tr, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        x_tr_raw = self._extract_transit_features(model, ds_tt_tr, override_proj_np=(override_proj_tr or None)).astype(np.float64)
        y_tr_h = prim_tr["transit_hours_arrival"].to_numpy(dtype=np.float64)

        f_mean = x_tr_raw.mean(axis=0)
        f_std = np.maximum(x_tr_raw.std(axis=0), 1e-3)
        x_tr = np.clip((x_tr_raw - f_mean) / f_std, -8.0, 8.0)

        y_tr_log = np.log(np.clip(y_tr_h, 12.0, 140.0))
        base_log = float(np.mean(y_tr_log))
        y_res_tr = y_tr_log - base_log

        x_va = y_va_h = None
        if len(prim_va) >= 4:
            ds_tt_va = self._make_dataset(prim_va, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
            x_va_raw = self._extract_transit_features(model, ds_tt_va).astype(np.float64)
            x_va = np.clip((x_va_raw - f_mean) / f_std, -8.0, 8.0)
            y_va_h = prim_va["transit_hours_arrival"].to_numpy(dtype=np.float64)

        delta_huber = float(1.35 * max(np.std(y_res_tr), 0.10))

        def _fit_nonpos_convex(x_mat: np.ndarray, y_vec: np.ndarray, kind: str, alpha_l2: float) -> tuple[np.ndarray, float]:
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
                return loss, np.concatenate([x_mat.T @ g_i + reg_scale * w_v, np.array([float(np.sum(g_i))], dtype=np.float64)])

            init_p = np.zeros(d_f + 1, dtype=np.float64)
            bounds = [(None, 0.0)] * d_f + [(None, None)]
            res = minimize(_obj_and_grad, init_p, jac=True, method="L-BFGS-B", bounds=bounds)
            p_opt = res.x if res.success else init_p
            return np.minimum(p_opt[:d_f], 0.0), float(p_opt[d_f])

        cands = [("ridge", 1.5), ("ridge", 4.0), ("ridge", 10.0), ("ridge", 25.0), ("huber", 2.0), ("huber", 8.0), ("huber", 20.0)]
        n_tr_tt = len(y_tr_h)
        fold_assign = np.zeros(n_tr_tt, dtype=np.int32)
        fold_assign[np.argsort(y_tr_h)] = np.arange(n_tr_tt) % 5

        ws_list, bs_list, scores_cv = [], [], []
        for kind, alpha in cands:
            inner_preds = np.zeros(n_tr_tt, dtype=np.float64)
            for fk in range(5):
                tr_m, va_m = fold_assign != fk, fold_assign == fk
                if not np.any(va_m) or tr_m.sum() < 5:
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

        # Mild training-fold variance preservation factor (kappa <= 1.05)
        pred_res_tr = x_tr @ best_w + best_b
        kappa = float(np.clip((0.84 * float(np.std(y_tr_log))) / max(float(np.std(pred_res_tr)), 1e-4), 1.0, 1.05))
        mu_res = float(np.mean(pred_res_tr))
        best_w = best_w * kappa
        best_b = mu_res + (best_b - mu_res) * kappa

        tt_head.feat_mean.copy_(torch.from_numpy(f_mean.astype(np.float32)).to(tt_head.feat_mean.device))
        tt_head.feat_std.copy_(torch.from_numpy(f_std.astype(np.float32)).to(tt_head.feat_std.device))
        tt_head.base_log_hours.fill_(base_log)
        tt_head.reg_linear.weight.data.copy_(torch.from_numpy(best_w.astype(np.float32)).unsqueeze(0).to(tt_head.reg_linear.weight.device))
        tt_head.reg_linear.bias.data.fill_(best_b)

    def _realign_c2_kinematics_after_ft(
        self,
        model: CoroEvoCast,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        speed_stats: tuple[float, float],
        width_stats: tuple[float, float],
        run_tag: str = "",
    ) -> None:
        """Realign the lightweight C2 kinematics head on the natural training distribution after encoder freezing."""
        if not bool(model.has_trained_c2_aux.item()) or model.c2_aux_head is None or model.modality not in ("dual", "c2_only"):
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
        if z_tr.size(0) < 30 or z_va.size(0) < 15:
            return

        head = model.c2_aux_head
        head.eval()
        with torch.no_grad():
            p0 = head(z_va)
            best_loss = float((0.60 * F.smooth_l1_loss(p0[:, 0], t_va[:, 0]) + 0.40 * F.smooth_l1_loss(p0[:, 1], t_va[:, 1])).item())
        best_st = copy.deepcopy(head.state_dict())

        fork_devs = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(self.seed + 733)
            opt_k = torch.optim.AdamW(head.parameters(), lr=2.0e-3, weight_decay=2.0e-2)
            for step_i in range(140):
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
                        lv = float((0.60 * F.smooth_l1_loss(pv[:, 0], t_va[:, 0]) + 0.40 * F.smooth_l1_loss(pv[:, 1], t_va[:, 1])).item())
                    if lv < best_loss - 1e-5:
                        best_loss, best_st = lv, copy.deepcopy(head.state_dict())
        head.load_state_dict(best_st)
        head.eval()

    @torch.no_grad()
    def _extract_c2_missing_aia_features(self, model: CoroEvoCast, dataset: CMESequenceDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert model._missing_aia_phys is not None
        model.eval()
        loader = (
            FastGPUBatchLoader(dataset, device=self.device, batch_size=64, shuffle=False, need_aia_order=False, seed=self.seed)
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
                c2_in = model._to_unordered_bag_frames(c2_seq, c2_mask) if model.temporal_arch == "mean_pool" else c2_seq
                f_8d = model._missing_aia_phys.extract_c2_feats(c2_in, c2_mask, fast_pool=True).to(z_c2.dtype)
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
        """Fit and validation-align the C2-only fallback branch used for the 8 catalog events with 0 valid AIA frames."""
        if model.modality != "dual" or model.c2_missing_aia_head is None:
            return
        if len(val_df) < 10 or val_df["is_hit_all_members"].sum() < 2:
            return

        ds_tr = self._make_dataset(train_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        ds_va = self._make_dataset(val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
        x_tr, y_tr, v_tr = self._extract_c2_missing_aia_features(model, ds_tr)
        x_va, y_va, _ = self._extract_c2_missing_aia_features(model, ds_va)
        m_tr = v_tr > 0.5
        if int(m_tr.sum().item()) >= 16 and float(y_tr[m_tr].sum().item()) >= 3.0:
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
                for step_i in range(150):
                    fb_head.train()
                    fb_opt.zero_grad(set_to_none=True)
                    loss_fb = F.binary_cross_entropy_with_logits(fb_head(x_tr[m_tr]).squeeze(-1), y_tr[m_tr], pos_weight=pos_w)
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
        ds_val_no_aia = self._make_dataset(val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats, mask_out_aia=True)
        out_va = self.predict_dataset(model, ds_val_no_aia, desc="Val Missing-AIA Align", compute_transit=False)
        cal_fb = ValCalibrator().fit_on_val(out_va["logits"], out_va["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR)
        scale = float(np.clip(main_cal.temperature / max(cal_fb.temperature, 0.10), 0.35, 3.0))
        thr_align = main_cal.temperature * (_logit(main_cal.val_threshold) - _logit(cal_fb.val_threshold))
        shift = float(scale * cal_fb.prior_logit_shift - main_cal.prior_logit_shift + 0.90 * thr_align)
        model.missing_aia_logit_scale.fill_(scale)
        model.missing_aia_logit_shift.fill_(shift)

    def fit_and_evaluate(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame | None,
        run_tag: str,
        save_checkpoint: bool = True,
    ) -> dict:
        set_global_seed(self.seed)
        t_start = time.time()

        speed_stats, width_stats = compute_train_aux_stats(train_df)
        v_tr_valid = train_df["cdaw_linear_speed_kms"].dropna().to_numpy(dtype=np.float64)
        v_tr_valid = v_tr_valid[v_tr_valid > 0.0]
        if len(v_tr_valid) >= 10:
            inv_tr_vals = 100.0 / self._solve_dbm_hours_np(np.clip(v_tr_valid, 150.0, 3200.0), 0.20, 400.0)
            inv_stats = (float(np.mean(inv_tr_vals)), max(float(np.std(inv_tr_vals)), 1e-4))
        else:
            inv_stats = (1.55, 0.35)

        ds_train = self._make_dataset(train_df, is_train=True, speed_stats=speed_stats, width_stats=width_stats)
        ds_val = self._make_dataset(val_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)

        model = build_model_from_spec(self.spec).to(self.device)
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        use_c2_aux = self.spec.modality in ("dual", "c2_only")
        use_aia_aux = (self.spec.modality in ("dual", "aia_only")) and (self.spec.temporal_arch != "mean_pool")
        model.has_trained_c2_aux.fill_(1 if use_c2_aux else 0)

        # ── Step 1: In-fold encoder pretraining (14 epochs on all wide-angle CMEs in training fold) ──
        if self.spec.pretrain_epochs > 0 and (use_c2_aux or use_aia_aux):
            pre_loader = (
                FastGPUBatchLoader(ds_train, device=self.device, batch_size=BATCH_POS + BATCH_NEG, shuffle=True, need_aia_order=use_aia_aux, seed=self.seed)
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

            for ep in tqdm(range(1, self.spec.pretrain_epochs + 1), desc=f"[{run_tag} | Pretrain]", dynamic_ncols=True):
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
                        loss_aux, _, _ = self._compute_pretrain_aux_losses(out, batch, use_c2_aux, use_aia_aux, speed_stats, inv_stats)
                    if loss_aux.requires_grad:
                        scaler.scale(loss_aux).backward()
                        scaler.unscale_(pre_opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        scaler.step(pre_opt)
                        scaler.update()
                pre_sched.step()

        # ── Step 2: Stage-1 Earth-arrival fine-tuning (1:3 balanced batches) ──
        ft_c2_w = self.spec.aux_c2_weight * 0.85 if use_c2_aux else 0.0
        ft_aia_phys_w = 0.15 if use_aia_aux else 0.0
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
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.spec.finetune_epochs, 1), eta_min=self.spec.lr * 0.05)

        train_real_prior = float(ds_train.labels.mean())
        best_score, best_epoch, no_improve = -1e9, 0, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_calibrator = ValCalibrator()
        top_states: list[tuple[float, int, dict[str, torch.Tensor]]] = []
        history_rows: list[dict] = []

        for ep in tqdm(range(1, self.spec.finetune_epochs + 1), desc=f"[{run_tag} | Stage-1 Finetune]", dynamic_ncols=True):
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
                            loss_cls = loss_cls + 0.38 * F.binary_cross_entropy_with_logits(out["disk_logits"][has_aia_m], labels[has_aia_m])
                    loss_total = loss_cls
                    if need_aux:
                        if ft_c2_w > 0 and "c2_aux_pred" in out:
                            vm = batch["c2_aux_valid"].to(self.device) > 0.5
                            if torch.any(vm):
                                kin_w = torch.where(labels[vm] > 0.5, torch.full_like(labels[vm], 0.22), torch.ones_like(labels[vm]))
                                kin_w = kin_w / kin_w.mean().clamp(min=1e-4)
                                cp_k, ct_k = out["c2_aux_pred"][vm], batch["c2_aux_target"].to(self.device)[vm]
                                lv_k = (F.smooth_l1_loss(cp_k[:, 0], ct_k[:, 0], reduction="none") * kin_w).mean()
                                lw_k = (F.smooth_l1_loss(cp_k[:, 1], ct_k[:, 1], reduction="none") * kin_w).mean()
                                ct_dbm = self._compute_norm_inv_dbm(ct_k[:, 0], speed_stats, inv_stats)
                                ldbm_k = (F.smooth_l1_loss(out["c2_dbm_aux_pred"][vm], ct_dbm, reduction="none") * kin_w).mean()
                                loss_total = loss_total + ft_c2_w * (0.45 * lv_k + 0.35 * lw_k + 0.30 * ldbm_k)
                        if ft_aia_phys_w > 0 and "aia_phys_aux_pred" in out and "aia_phys_aux_target" in out:
                            ha_p = aia_mask.sum(dim=1) > 0.5
                            if torch.any(ha_p):
                                kin_wa = torch.where(labels[ha_p] > 0.5, torch.full_like(labels[ha_p], 0.22), torch.ones_like(labels[ha_p]))
                                kin_wa = kin_wa / kin_wa.mean().clamp(min=1e-4)
                                la_p = (F.smooth_l1_loss(out["aia_phys_aux_pred"][ha_p], out["aia_phys_aux_target"][ha_p], beta=0.15, reduction="none").mean(dim=-1) * kin_wa).mean()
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
            cal = ValCalibrator().fit_on_val(val_pred["logits"], val_pred["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR)
            val_m = compute_core_metrics(cal.predict_proba(val_pred["logits"]), val_pred["labels"], cal.val_threshold)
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
                top_states.append((float(sel_score), ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
                top_states.sort(key=lambda item: item[0], reverse=True)
                top_states = top_states[:3]

            if sel_score > best_score + 1e-5:
                best_score, best_epoch = sel_score, ep
                best_state = top_states[0][2] if top_states and top_states[0][1] == ep else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_calibrator = copy.deepcopy(cal)
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= self.spec.patience:
                break

        # Top-3 validation greedy weight averaging (accepted only when strictly improving validation score)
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
                vp_s = self.predict_dataset(model, ds_val, desc="Val Avg", compute_transit=False)
                cal_s = ValCalibrator().fit_on_val(vp_s["logits"], vp_s["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR)
                vm_s = compute_core_metrics(cal_s.predict_proba(vp_s["logits"]), vp_s["labels"], cal_s.val_threshold)
                sc_s = 0.74 * vm_s["pr_auc"] + 0.16 * vm_s["roc_auc"] + 0.10 * vm_s["tss"] - 0.45 * vm_s["brier"]
                if sc_s > soup_score + 1e-4:
                    soup_score, soup_members, best_state, soup_cal = sc_s, trial, avg_state, cal_s
            best_calibrator = soup_cal

        # Restore best encoder, remove pure-training aux heads, realign C2 head, fit validation calibration & Stage-2
        model.load_state_dict(best_state)
        model.remove_auxiliary_heads_for_inference()
        self._realign_c2_kinematics_after_ft(model, train_df, val_df, speed_stats, width_stats, run_tag=run_tag)

        val_best_pred = self.predict_dataset(model, ds_val, desc="Val Calibrate", compute_transit=False)
        best_calibrator = ValCalibrator().fit_on_val(
            val_best_pred["logits"], val_best_pred["labels"], train_real_prior=train_real_prior, batch_prior=BATCH_PRIOR
        )
        val_best_probs = best_calibrator.predict_proba(val_best_pred["logits"])
        best_calibrator.val_threshold, best_calibrator.val_best_tss = best_calibrator.search_alert_threshold(
            val_best_probs, val_best_pred["labels"], min_thr=1.20 * train_real_prior, alpha_tss=0.76, max_pofd=0.120
        )

        if self.spec.enable_transit_forecast:
            self._fit_stage2_transit_head(model, train_df, val_df, speed_stats, width_stats)
        self._align_missing_aia_head_on_val(model, train_df, val_df, best_calibrator, train_real_prior, speed_stats, width_stats)
        final_state = copy.deepcopy(model.state_dict())

        final_val = self.predict_dataset(model, ds_val, desc="Final Val", compute_transit=self.spec.enable_transit_forecast)
        final_val["probs"] = best_calibrator.predict_proba(final_val["logits"])

        final_test = None
        if test_df is not None and len(test_df) > 0:
            ds_test = self._make_dataset(test_df, is_train=False, speed_stats=speed_stats, width_stats=width_stats)
            final_test = self.predict_dataset(model, ds_test, desc="Final Test", compute_transit=self.spec.enable_transit_forecast)
            final_test["probs"] = best_calibrator.predict_proba(final_test["logits"])

        pd.DataFrame(history_rows).to_csv(LOGS_DIR / f"{run_tag}_history.csv", index=False, encoding="utf-8")
        if save_checkpoint:
            ckpt_dir = CHECKPOINTS_DIR / self.spec.exp_name
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "spec": self.spec.__dict__,
                    "seed": self.seed,
                    "best_epoch": best_epoch,
                    "state_dict": final_state,
                    "speed_stats": speed_stats,
                    "width_stats": width_stats,
                },
                ckpt_dir / f"{run_tag}.pt",
            )
            best_calibrator.save_json(ckpt_dir / f"{run_tag}_calibration.json")

        del optimizer, scheduler, scaler, best_state, final_state
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "model": model,
            "calibrator": best_calibrator,
            "best_epoch": best_epoch,
            "elapsed_sec": round(time.time() - t_start, 2),
            "speed_stats": speed_stats,
            "width_stats": width_stats,
            "val_outputs": final_val,
            "test_outputs": final_test,
        }


def load_merged_catalog() -> pd.DataFrame:
    """Load the curated 2,542-event catalog merged with automated image summary statistics and active-disk flags."""
    cat = pd.read_csv(CATALOG_PATH)
    cat = cat.rename(columns={
        "protocol_a_split": "sc_split",
        "protocol_a_inner_fold": "sc24_inner_fold",
        "protocol_b_fold": "cv5_fold",
    })
    if FEATURES_PATH.exists():
        feats = pd.read_csv(FEATURES_PATH)
        if {"aia_valid_ratio", "aia_dim_area_full_max", "aia_dim_area_center_max", "aia_flare_p99_full", "aia_rd_abs_p95"}.issubset(feats.columns):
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
    return cat


def run_deep_experiment(
    spec: ExperimentSpec,
    catalog_df: pd.DataFrame,
    schemes: tuple[str, ...] = ("cv5", "sc25"),
    seeds: list[int] | None = None,
    device: str | None = None,
    preload_in_ram: bool = False,
    num_workers: int = 0,
    overwrite: bool = False,
) -> dict[str, dict]:
    """Run full 5-fold burst-cluster CV (`cv5`) and/or SC24 -> SC25 independent test (`sc25`)."""
    ensure_output_dirs()
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    if seeds is None:
        seeds = list(DEFAULT_SEEDS)
    if preload_in_ram:
        _ = CMESequenceDataset(df=catalog_df, is_train=False, img_size=spec.img_size, preload_in_ram=True)

    results_summary: dict[str, dict] = {}

    # ── Scheme 1: SC24 -> SC25 Chronological Independent Test ──
    if "sc25" in schemes:
        pred_sc25_csv = PREDICTIONS_DIR / f"{spec.exp_name}_sc25_independent.csv"
        sum_sc25_csv = TABLES_DIR / f"_run_{spec.exp_name}_sc25_seeds.csv"
        if pred_sc25_csv.exists() and sum_sc25_csv.exists() and not overwrite:
            print(f"[Skip completed] {spec.exp_name} (SC25) -> {pred_sc25_csv.name}", flush=True)
            results_summary["sc25"] = pd.read_csv(sum_sc25_csv).mean(numeric_only=True).to_dict()
        else:
            sc24_df = catalog_df[catalog_df["sc_split"] == "trainval_sc24"].reset_index(drop=True)
            sc25_df = catalog_df[catalog_df["sc_split"] == "test_sc25"].reset_index(drop=True)
            sc24_clim = float(sc24_df.loc[sc24_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

            seed_rows, logits_l, probs_l, gates_l, tt_l, val_records = [], [], [], [], [], []
            for s_idx, seed in enumerate(tqdm(seeds, desc=f"[{spec.exp_name} | SC24->SC25 Seeds]", dynamic_ncols=True)):
                v_fold = s_idx % 5
                tr_sub = sc24_df[sc24_df["sc24_inner_fold"] != v_fold].reset_index(drop=True)
                va_sub = sc24_df[sc24_df["sc24_inner_fold"] == v_fold].reset_index(drop=True)
                trainer = Trainer(spec=spec, seed=seed, device=device, preload_in_ram=preload_in_ram, num_workers=num_workers)
                out = trainer.fit_and_evaluate(tr_sub, va_sub, sc25_df, run_tag=f"{spec.exp_name}_sc25_s{seed}_f{v_fold}")
                te_out, cal = out["test_outputs"], out["calibrator"]

                m_s = evaluate_comprehensive_forecast(sc25_df, te_out["probs"], cal.val_threshold)
                m_s.update(evaluate_transit_and_two_stage_forecast(sc25_df, te_out["probs"], cal.val_threshold, te_out["transit_hours"], climatology_hours=sc24_clim))
                m_s.update({"seed": seed, "val_fold": v_fold, "best_epoch": out["best_epoch"], "temperature": cal.temperature})
                seed_rows.append(m_s)

                logits_l.append(te_out["logits"])
                probs_l.append(te_out["probs"])
                gates_l.append(te_out["gate"])
                tt_l.append(te_out["transit_hours"])
                val_records.append(pd.DataFrame({"cdaw_id": out["val_outputs"]["cdaw_id"], "val_prob": out["val_outputs"]["probs"], "label": out["val_outputs"]["labels"]}))

            pd.DataFrame(seed_rows).to_csv(sum_sc25_csv, index=False, encoding="utf-8")
            val_df_all = pd.concat(val_records, ignore_index=True).groupby("cdaw_id", as_index=False).mean(numeric_only=True)
            ens_thr, _ = ValCalibrator.search_alert_threshold(
                val_df_all["val_prob"].to_numpy(), val_df_all["label"].to_numpy(),
                min_thr=1.05 * float(sc24_df["is_hit_all_members"].mean()), alpha_tss=0.82, max_pofd=0.145,
            )
            ens_probs = aggregate_calibrated_ensemble_probs(probs_l)
            ens_tt = np.clip(np.mean(np.stack(tt_l, axis=0).astype(np.float64), axis=0), 15.0, 130.0).astype(np.float32)

            keep_cols = [c for c in ["cdaw_id", "t0_utc", "is_hit_all_members", "is_hit_primary_any", "is_hit_strict_single",
                                     "transit_hours_arrival", "ambiguous_neg", "is_full_halo", "is_storm_dst50", "is_storm_dst100",
                                     "burst_group_id", "aia_is_active_disk"] if c in sc25_df.columns]
            pred_df = sc25_df[keep_cols].copy()
            pred_df["ens_logit"] = np.mean(np.stack(logits_l, axis=0), axis=0)
            pred_df["ens_prob"] = ens_probs
            pred_df["val_threshold"] = ens_thr
            pred_df["ens_transit_hours"] = ens_tt
            pred_df["gate_weight"] = np.mean(np.stack(gates_l, axis=0), axis=0)
            for s_idx, seed in enumerate(seeds):
                pred_df[f"prob_s{seed}"] = probs_l[s_idx]
                pred_df[f"tt_s{seed}"] = tt_l[s_idx]
            pred_df.to_csv(pred_sc25_csv, index=False, encoding="utf-8")
            results_summary["sc25"] = evaluate_comprehensive_forecast(sc25_df, ens_probs, ens_thr)

    # ── Scheme 2: Full 296 Burst-Cluster 5-Fold CV ──
    if "cv5" in schemes:
        pred_cv_csv = PREDICTIONS_DIR / f"{spec.exp_name}_5fold_cv.csv"
        sum_cv_csv = TABLES_DIR / f"_run_{spec.exp_name}_cv5_folds.csv"
        if pred_cv_csv.exists() and sum_cv_csv.exists() and not overwrite:
            print(f"[Skip completed] {spec.exp_name} (5-Fold CV) -> {pred_cv_csv.name}", flush=True)
            cv_df = pd.read_csv(pred_cv_csv)
            results_summary["cv5"] = evaluate_comprehensive_forecast(catalog_df, cv_df["cv_prob"].to_numpy(), float(cv_df["val_threshold"].median()))
        else:
            fold_rows, chunks = [], []
            base_seed = seeds[0] if seeds else 42
            for test_fold in tqdm(range(5), desc=f"[{spec.exp_name} | 5-Fold Burst-Cluster CV]", dynamic_ncols=True):
                val_fold = (test_fold + 1) % 5
                te_df = catalog_df[catalog_df["cv5_fold"] == test_fold].reset_index(drop=True)
                va_df = catalog_df[catalog_df["cv5_fold"] == val_fold].reset_index(drop=True)
                tr_df = catalog_df[~catalog_df["cv5_fold"].isin([test_fold, val_fold])].reset_index(drop=True)

                trainer = Trainer(spec=spec, seed=base_seed + test_fold * 101, device=device, preload_in_ram=preload_in_ram, num_workers=num_workers)
                out = trainer.fit_and_evaluate(tr_df, va_df, te_df, run_tag=f"{spec.exp_name}_cv5_fold{test_fold}")
                te_out, cal = out["test_outputs"], out["calibrator"]
                clim_b = float(tr_df.loc[tr_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean())

                m_f = evaluate_comprehensive_forecast(te_df, te_out["probs"], cal.val_threshold)
                m_f.update(evaluate_transit_and_two_stage_forecast(te_df, te_out["probs"], cal.val_threshold, te_out["transit_hours"], climatology_hours=clim_b))
                m_f.update({"fold": test_fold, "best_epoch": out["best_epoch"]})
                fold_rows.append(m_f)

                chunks.append(pd.DataFrame({
                    "cdaw_id": te_out["cdaw_id"],
                    "fold": test_fold,
                    "cv_logit": te_out["logits"],
                    "cv_prob": te_out["probs"],
                    "cv_pred": (te_out["probs"] >= cal.val_threshold).astype(int),
                    "val_threshold": cal.val_threshold,
                    "cv_transit_hours": te_out["transit_hours"],
                    "fold_clim_hours": clim_b,
                    "gate_weight": te_out["gate"],
                }))

            pd.DataFrame(fold_rows).to_csv(sum_cv_csv, index=False, encoding="utf-8")
            cv_merged = catalog_df.merge(pd.concat(chunks, ignore_index=True), on="cdaw_id", how="inner")
            cv_merged.to_csv(pred_cv_csv, index=False, encoding="utf-8")
            results_summary["cv5"] = evaluate_comprehensive_forecast(cv_merged, cv_merged["cv_prob"].to_numpy(), float(cv_merged["val_threshold"].median()))

    return results_summary
