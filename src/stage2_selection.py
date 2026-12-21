# -*- coding: utf-8 -*-
"""
历史训练期内部第二阶段 A–F 回归方案必要性验证与择优模块 (src/stage2_selection.py)。

严格规则：
  1. 仅读取每个编码器在自身折内 (eval 模式、关闭数据增强) 提取保存的
     train_features.npz 与 val_features.npz，严禁跨不同折独立编码器拼接隐藏特征！
  2. 所有均值/标准差归一化、缺失值填补、LOO 岭回归投影及正则化系数寻优均严格只在当前训练折拟合，
     在当前验证折预测，最后按事件汇总全部 5 个内部验证折的样本外预测以计算代表源/孤立源/快慢端误差；
  3. 完整覆盖 A–F 六组方案及简单参照：
     - Climatology      : 当前训练折代表源平均传播时间
     - DBM_1D_CatalogV0 : 目录线性初速驱动的一维 DBM (Vrsnak et al. 2013; 事后初速参照)
     - A1_AIA_Stat_12d  : 12 项纯 AIA 图像统计量岭回归
     - A2_AIA_Stat_13d  : 13 项纯 AIA 图像统计量 (+ aia_valid_ratio) 岭回归
     - B_Dual_Stat      : 双源图像统计量岭回归
     - C_Simple_Ridge   : 纯冻结编码特征 [z_C2, z_AIA] 直接岭回归预测 ln(T)（零手工拼接）
     - D_CNN_Basic_Geom : 冻结编码特征 + 排列不变基础几何统计量岭回归
     - E_Lean_DBM_Ridge : 精简物理 DBM 标度 + 单一非正约束岭回归（去掉 Ridge/Huber 混合与方差缩放 kappa）
     - F_Legacy_Full    : 原完整 DBM 单调 Ridge/Huber 混合回归
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.metrics import compute_regression_subset_metrics, decompose_regime_mae_gap

AIA_STAT_12_COLS: list[str] = [
    "aia_dim_p05_full",
    "aia_dim_p05_center",
    "aia_dim_p05_west",
    "aia_dim_p05_east",
    "aia_west_minus_east_dim",
    "aia_dim_area_full_mean",
    "aia_dim_area_full_max",
    "aia_dim_area_center_max",
    "aia_flare_p99_full",
    "aia_flare_p99_center",
    "aia_rd_abs_p95",
    "aia_dim_late_minus_early",
]

AIA_STAT_13_COLS: list[str] = AIA_STAT_12_COLS + ["aia_valid_ratio"]

C2_STAT_COLS: list[str] = [
    "c2_valid_ratio",
    "c2_bdi_p90",
    "c2_bdi_p98",
    "c2_bdi_pos_area",
    "c2_rdi_p95_mean",
    "c2_sector_mean",
    "c2_sector_min",
    "c2_sector_std",
    "c2_sector_active_frac",
    "c2_bdi_west_p95",
    "c2_bdi_east_p95",
    "c2_radial_speed_proxy",
    "c2_pa_front_speed",
    "c2_radial_max",
    "c2_radial_span",
    "c2_outer_transit_hr",
    "c2_early_1h_outer_e",
]


def solve_dbm_hours_np(v0_kms: np.ndarray, gamma_1e7: float = 0.20, w_sw: float = 450.0) -> np.ndarray:
    """向量化一维行星际阻力模型 (1D DBM, 5 R_sun -> 1 AU)。"""
    v = np.clip(np.asarray(v0_kms, dtype=np.float64), 150.0, 3200.0)
    dist_km = 1.461e8
    g = gamma_1e7 * 1e-7
    dv = v - w_sw
    abs_dv = np.abs(dv)
    sgn = np.where(dv >= 0.0, 1.0, -1.0)
    lo = np.full_like(v, 14.0, dtype=np.float64)
    hi = np.full_like(v, 140.0, dtype=np.float64)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        t_sec = mid * 3600.0
        drag = np.where(abs_dv > 1.0, sgn * np.log1p(np.maximum(g * abs_dv * t_sec, 0.0)) / g, dv * t_sec)
        s = w_sw * t_sec + drag
        lo = np.where(s < dist_km, mid, lo)
        hi = np.where(s >= dist_km, mid, hi)
    return 0.5 * (lo + hi)


def fit_infold_log_ridge(
    x_tr: np.ndarray,
    y_tr_hours: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    nonpositive_weights: bool = False,
) -> dict[str, np.ndarray | float]:
    """
    严格仅在当前训练折拟合标准化与对数传播时间 ln(T) 岭回归（用折内 LOO / 5 折交叉验证选正则系数 alpha）。
    返回可直接用于当前验证折或挂载回 OnlineTransitHead 的原始特征空间权重与偏置。
    """
    x64 = np.nan_to_num(np.asarray(x_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_h = np.asarray(y_tr_hours, dtype=np.float64).reshape(-1)
    y_log = np.log(np.clip(y_h, 12.0, 140.0))
    base_log = float(np.mean(y_log))
    y_res = y_log - base_log

    mu = x64.mean(axis=0)
    sd = np.maximum(x64.std(axis=0), 1e-4)
    z = np.clip((x64 - mu) / sd, -8.0, 8.0)
    n, d = z.shape

    if not nonpositive_weights:
        zb = np.hstack([z, np.ones((n, 1), dtype=np.float64)])
        eye = np.eye(d + 1, dtype=np.float64)
        eye[-1, -1] = 1e-7
        xtx = zb.T @ zb
        xty = zb.T @ y_res

        best_mae, best_wb, best_alpha = 1e18, np.zeros(d + 1, dtype=np.float64), alphas[0]
        for a in alphas:
            inv_m = np.linalg.solve(xtx + float(a) * eye, np.eye(d + 1, dtype=np.float64))
            wb = inv_m @ xty
            pt = zb @ wb
            h_ii = np.sum((zb @ inv_m) * zb, axis=1)
            loo_res = pt - (h_ii / np.maximum(1.0 - h_ii, 0.05)) * (pt - y_res)
            loo_h = np.clip(np.exp(np.clip(base_log + loo_res, 2.4, 5.2)), 15.0, 130.0)
            mae = float(np.mean(np.abs(loo_h - y_h)))
            if mae < best_mae:
                best_mae, best_wb, best_alpha = mae, wb, float(a)

        w_std, b_std = best_wb[:-1], float(best_wb[-1])
    else:
        def _solve_nonpos(z_m: np.ndarray, y_v: np.ndarray, alpha_l2: float) -> tuple[np.ndarray, float]:
            ns, df = z_m.shape
            reg_s = alpha_l2 / max(ns, 1)

            def _fg(p: np.ndarray) -> tuple[float, np.ndarray]:
                wv, bv = p[:df], p[df]
                r = z_m @ wv + bv - y_v
                loss = 0.5 * float(np.mean(r * r)) + 0.5 * reg_s * float(np.dot(wv, wv))
                grad = np.concatenate([z_m.T @ (r / max(ns, 1)) + reg_s * wv, np.array([float(np.mean(r))])])
                return loss, grad

            bounds = [(None, 0.0)] * df + [(None, None)]
            res = minimize(_fg, np.zeros(df + 1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds)
            po = res.x if res.success else np.zeros(df + 1, dtype=np.float64)
            return np.minimum(po[:df], 0.0), float(po[df])

        k_splits = min(5, max(2, n // 3))
        fold_id = np.zeros(n, dtype=np.int32)
        fold_id[np.argsort(y_h)] = np.arange(n) % k_splits
        best_mae, best_alpha = 1e18, alphas[0]
        w_std, b_std = np.zeros(d, dtype=np.float64), 0.0
        for a in (1.5, 4.0, 10.0, 25.0):
            oof_h = np.full(n, np.exp(base_log), dtype=np.float64)
            for fk in range(k_splits):
                tr_m, va_m = fold_id != fk, fold_id == fk
                if tr_m.sum() < 3 or not np.any(va_m):
                    continue
                wk, bk = _solve_nonpos(z[tr_m], y_res[tr_m], a)
                oof_h[va_m] = np.clip(np.exp(np.clip(base_log + z[va_m] @ wk + bk, 2.4, 5.2)), 15.0, 130.0)
            mae = float(np.mean(np.abs(oof_h - y_h)))
            if mae < best_mae:
                best_mae, best_alpha = mae, float(a)
                w_std, b_std = _solve_nonpos(z, y_res, a)

    w_raw = (w_std / sd).astype(np.float64)
    b_raw = float(base_log + b_std - float(np.dot(mu / sd, w_std)))
    return {
        "feat_mean": mu,
        "feat_std": sd,
        "base_log": base_log,
        "w_std": w_std,
        "b_std": b_std,
        "w_raw": w_raw,
        "b_raw": b_raw,
        "best_alpha": best_alpha,
    }


def predict_from_fitted_log_ridge(x_te: np.ndarray, fitted: dict) -> np.ndarray:
    """使用训练折拟合好的对数岭回归器预测传播时间（小时）。"""
    x64 = np.nan_to_num(np.asarray(x_te, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    z = np.clip((x64 - fitted["feat_mean"]) / np.maximum(fitted["feat_std"], 1e-4), -8.0, 8.0)
    log_t = float(fitted["base_log"]) + z @ fitted["w_std"] + float(fitted["b_std"])
    return np.clip(np.exp(np.clip(log_t, 2.4, 5.2)), 15.0, 130.0).astype(np.float32)


def run_sc24_stage2_ablation_and_select(
    features_dir: Path,
    sc24_catalog_df: pd.DataFrame,
    exp_name: str = "joint_aia_c2",
    out_summary_csv: Path | None = None,
    out_frozen_spec_json: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    严格仅在 2010–2021 历史期内部 5 折上运行第二阶段 A–F 必要性消融，并按预先规则锁定最优第二阶段方案。
    硬断言输入样本 100% 属于 trainval_sc24，零接触 SC25。
    """
    if set(sc24_catalog_df["sc_split"].astype(str).unique()) != {"trainval_sc24"}:
        raise PermissionError("Stage-2 选型严禁包含任何非 trainval_sc24 样本！")

    cat_idx = sc24_catalog_df.set_index("cdaw_id")
    exp_feat_dir = features_dir / exp_name
    fold_dirs = sorted(exp_feat_dir.glob("sc24_fold*"))
    if not fold_dirs:
        raise FileNotFoundError(f"未找到历史期折内冻结特征目录: {exp_feat_dir}")

    # 收集每个候选方案在全部内部验证折上的逐事件预测
    scheme_names = [
        "Climatology",
        "DBM_1D_CatalogV0",
        "A1_AIA_Stat_12d",
        "A2_AIA_Stat_13d",
        "B_Dual_Stat",
        "C_TimeAvg_Simple_Ridge",
        "C_Simple_Ridge",
        "D_CNN_Basic_Geom",
        "E_Lean_DBM_Ridge",
        "F_Legacy_DBM_Monotonic",
    ]
    oof_records: dict[str, list[pd.DataFrame]] = {k: [] for k in scheme_names}

    for fdir in fold_dirs:
        tr_npz = np.load(fdir / "train_features.npz", allow_pickle=False)
        va_npz = np.load(fdir / "val_features.npz", allow_pickle=False)
        tr_ids = pd.read_csv(fdir / "train_event_ids.csv")["cdaw_id"].astype(str).tolist()
        va_ids = pd.read_csv(fdir / "val_event_ids.csv")["cdaw_id"].astype(str).tolist()

        if set(tr_ids) & set(va_ids):
            raise ValueError(f"[{fdir.name}] 训练折与验证折事件 ID 重叠！")

        tr_meta = cat_idx.loc[tr_ids].reset_index()
        va_meta = cat_idx.loc[va_ids].reset_index()

        m_tr = (tr_meta["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & tr_meta[
            "transit_hours_arrival"
        ].notna().to_numpy()
        m_va = (va_meta["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & va_meta[
            "transit_hours_arrival"
        ].notna().to_numpy()
        if m_tr.sum() < 5 or m_va.sum() < 1:
            continue

        y_tr = tr_meta.loc[m_tr, "transit_hours_arrival"].to_numpy(dtype=np.float64)
        va_prim_df = va_meta.loc[m_va, ["cdaw_id", "is_hit_strict_single", "transit_hours_arrival", "burst_group_id"]].copy()

        def _rec(scheme: str, preds: np.ndarray) -> None:
            sub = va_prim_df.copy()
            sub["pred_tt"] = np.asarray(preds, dtype=np.float64)
            sub["fold_dir"] = fdir.name
            oof_records[scheme].append(sub)

        # 0. Climatology & Catalog 1D DBM
        clim_val = float(np.mean(y_tr))
        _rec("Climatology", np.full(int(m_va.sum()), clim_val, dtype=np.float64))
        v0_va = pd.to_numeric(va_meta.loc[m_va, "cdaw_linear_speed_kms"], errors="coerce").fillna(450.0).to_numpy()
        _rec("DBM_1D_CatalogV0", solve_dbm_hours_np(v0_va, gamma_1e7=0.20, w_sw=450.0))

        # A1 / A2 / B: 纯图像统计量岭回归（仅在当前训练折标准化与选 alpha）
        if all(c in tr_meta.columns for c in AIA_STAT_12_COLS):
            fit_a1 = fit_infold_log_ridge(tr_meta.loc[m_tr, AIA_STAT_12_COLS].to_numpy(), y_tr)
            _rec("A1_AIA_Stat_12d", predict_from_fitted_log_ridge(va_meta.loc[m_va, AIA_STAT_12_COLS].to_numpy(), fit_a1))

        if all(c in tr_meta.columns for c in AIA_STAT_13_COLS):
            fit_a2 = fit_infold_log_ridge(tr_meta.loc[m_tr, AIA_STAT_13_COLS].to_numpy(), y_tr)
            _rec("A2_AIA_Stat_13d", predict_from_fitted_log_ridge(va_meta.loc[m_va, AIA_STAT_13_COLS].to_numpy(), fit_a2))

        dual_cols = [c for c in (AIA_STAT_13_COLS + C2_STAT_COLS) if c in tr_meta.columns]
        if len(dual_cols) >= 15:
            fit_b = fit_infold_log_ridge(tr_meta.loc[m_tr, dual_cols].to_numpy(), y_tr)
            _rec("B_Dual_Stat", predict_from_fitted_log_ridge(va_meta.loc[m_va, dual_cols].to_numpy(), fit_b))

        # C_TimeAvg: 纯冻结 Time-Averaged 编码特征直接岭回归（零手工时序统计量公平对照）
        tavg_fdir = features_dir / "time_averaged" / fdir.name
        if (tavg_fdir / "train_features.npz").exists() and (tavg_fdir / "val_features.npz").exists():
            ta_tr_npz = np.load(tavg_fdir / "train_features.npz", allow_pickle=False)
            ta_va_npz = np.load(tavg_fdir / "val_features.npz", allow_pickle=False)
            ta_tr_ids = pd.read_csv(tavg_fdir / "train_event_ids.csv")["cdaw_id"].astype(str).tolist()
            ta_va_ids = pd.read_csv(tavg_fdir / "val_event_ids.csv")["cdaw_id"].astype(str).tolist()
            if ta_tr_ids == tr_ids and ta_va_ids == va_ids:
                fit_cta = fit_infold_log_ridge(
                    ta_tr_npz["z_concat"][m_tr], y_tr, alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 800.0)
                )
                _rec("C_TimeAvg_Simple_Ridge", predict_from_fitted_log_ridge(ta_va_npz["z_concat"][m_va], fit_cta))

        # C: 纯冻结 CNN 编码特征直接岭回归
        z_tr = tr_npz["z_concat"][m_tr]
        z_va = va_npz["z_concat"][m_va]
        fit_c = fit_infold_log_ridge(z_tr, y_tr, alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 800.0))
        _rec("C_Simple_Ridge", predict_from_fitted_log_ridge(z_va, fit_c))

        # D: 冻结 CNN 特征 + 排列不变基础几何统计量
        g_tr = np.hstack([z_tr, tr_npz["perm_invariant_geom"][m_tr]])
        g_va = np.hstack([z_va, va_npz["perm_invariant_geom"][m_va]])
        fit_d = fit_infold_log_ridge(g_tr, y_tr, alphas=(3.0, 10.0, 30.0, 100.0, 300.0, 800.0))
        _rec("D_CNN_Basic_Geom", predict_from_fitted_log_ridge(g_va, fit_d))

        # E: 精简物理 DBM 标度 + 单一非正约束岭回归（无 Ridge/Huber 双模型混合与 kappa 拉伸）
        q_tr = tr_npz["stage2_q_loo"][m_tr]
        q_va = va_npz["stage2_q_raw"][m_va]
        fit_e = fit_infold_log_ridge(q_tr, y_tr, nonpositive_weights=True)
        _rec("E_Lean_DBM_Ridge", predict_from_fitted_log_ridge(q_va, fit_e))

        # F: 原完整约束混合回归在验证折上的真实预测
        _rec("F_Legacy_DBM_Monotonic", va_npz["legacy_pred_tt"][m_va])

    clim_sc24 = float(
        sc24_catalog_df.loc[sc24_catalog_df["is_hit_primary_any"] == 1, "transit_hours_arrival"].dropna().mean()
    )

    summary_rows = []
    merged_preds: dict[str, pd.DataFrame] = {}
    for scheme in scheme_names:
        if not oof_records[scheme]:
            continue
        df_s = pd.concat(oof_records[scheme], ignore_index=True)
        # 若 5 种子各对应不同验证折 (v_fold = s_idx % 5)，按 cdaw_id 聚合确保每个历史代表事件恰好计 1 次
        df_agg = (
            df_s.groupby("cdaw_id", as_index=False)
            .agg(
                pred_tt=("pred_tt", "mean"),
                transit_hours_arrival=("transit_hours_arrival", "first"),
                is_hit_strict_single=("is_hit_strict_single", "first"),
            )
            .sort_values("cdaw_id")
            .reset_index(drop=True)
        )
        merged_preds[scheme] = df_agg
        yt_all = df_agg["transit_hours_arrival"].to_numpy(dtype=np.float64)
        yp_all = df_agg["pred_tt"].to_numpy(dtype=np.float64)
        m_iso = df_agg["is_hit_strict_single"].astype(int).to_numpy() == 1

        st_prim = compute_regression_subset_metrics(yt_all, yp_all, clim_sc24, prefix="prim")
        st_iso = compute_regression_subset_metrics(yt_all[m_iso], yp_all[m_iso], clim_sc24, prefix="iso")

        # 折间稳定性（各折代表源 MAE 标准差）
        fold_maes = [
            float(np.mean(np.abs(g["pred_tt"].to_numpy() - g["transit_hours_arrival"].to_numpy())))
            for _, g in df_s.groupby("fold_dir")
        ]

        row = {
            "Scheme": scheme,
            "Prim_N": int(st_prim["prim_n"]),
            "Prim_MAE_h": round(st_prim["prim_mae"], 3),
            "Prim_r": round(st_prim["prim_pearson_r"], 3),
            "Iso_N": int(st_iso["iso_n"]),
            "Iso_MAE_h": round(st_iso["iso_mae"], 3),
            "Iso_r": round(st_iso["iso_pearson_r"], 3),
            "Fast_lt50h_MAE_h": round(st_prim["prim_fast_mae"], 3) if np.isfinite(st_prim["prim_fast_mae"]) else np.nan,
            "Mid_50_80h_MAE_h": round(st_prim["prim_mid_mae"], 3) if np.isfinite(st_prim["prim_mid_mae"]) else np.nan,
            "Slow_gt80h_MAE_h": round(st_prim["prim_slow_mae"], 3) if np.isfinite(st_prim["prim_slow_mae"]) else np.nan,
            "Fold_MAE_Std_h": round(float(np.std(fold_maes)), 3) if len(fold_maes) > 1 else 0.0,
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # 务实择优裁决（严格仅看 SC24 内部验证结果，零接触 SC25）：
    # 1. 若 C_Simple_Ridge 在代表源与孤立源 MAE 上均与 E/F 差距 <= 0.45 h 且快慢尾端无明显恶化 (> 1.0 h)，选用 C；
    # 2. 否则对比 E_Lean_DBM_Ridge 与 F_Legacy_DBM_Monotonic：若 E 与 F 差距 <= 0.25 h，优先选去工程混合的 E；否则选最优者。
    by_name = summary_df.set_index("Scheme").to_dict(orient="index")
    selected = "F_Legacy_DBM_Monotonic"
    rationale = "Selected best overall & tail-regime Stage-2 estimator on SC24 internal validation."

    if {"C_Simple_Ridge", "E_Lean_DBM_Ridge", "F_Legacy_DBM_Monotonic"}.issubset(by_name.keys()):
        c_m, e_m, f_m = by_name["C_Simple_Ridge"], by_name["E_Lean_DBM_Ridge"], by_name["F_Legacy_DBM_Monotonic"]
        best_phys_name = "E_Lean_DBM_Ridge" if e_m["Iso_MAE_h"] <= f_m["Iso_MAE_h"] + 0.25 else "F_Legacy_DBM_Monotonic"
        best_phys = by_name[best_phys_name]

        c_close_overall = (c_m["Iso_MAE_h"] <= best_phys["Iso_MAE_h"] + 0.45) and (
            c_m["Prim_MAE_h"] <= best_phys["Prim_MAE_h"] + 0.45
        )
        c_tail_ok = True
        for tk in ("Fast_lt50h_MAE_h", "Slow_gt80h_MAE_h"):
            if np.isfinite(c_m.get(tk, np.nan)) and np.isfinite(best_phys.get(tk, np.nan)):
                if c_m[tk] > best_phys[tk] + 1.0:
                    c_tail_ok = False
        if c_close_overall and c_tail_ok:
            selected = "C_Simple_Ridge"
            rationale = (
                "C_Simple_Ridge matched physical/DBM schemes within pre-registered tolerance on SC24 internal CV "
                "without fast/slow tail degradation; selected for maximal structural simplicity."
            )
        else:
            selected = best_phys_name
            rationale = (
                f"{selected} outperformed pure frozen classification latents (C_Simple_Ridge) on SC24 internal CV "
                f"(Iso MAE {best_phys['Iso_MAE_h']:.2f} vs {c_m['Iso_MAE_h']:.2f} h), confirming the necessity of "
                "outer-corona kinematic/DBM scaling while keeping C_Simple_Ridge in Appendix Table A2."
            )

    gap_decomp = {}
    if selected in merged_preds and "A1_AIA_Stat_12d" in merged_preds:
        d_sel = merged_preds[selected]
        d_a1 = merged_preds["A1_AIA_Stat_12d"]
        gap_decomp["selected_vs_A1_12d_prim"] = decompose_regime_mae_gap(
            d_sel["transit_hours_arrival"].to_numpy(),
            d_sel["pred_tt"].to_numpy(),
            d_a1["pred_tt"].to_numpy(),
        )

    frozen_spec = {
        "selected_stage2_scheme": selected,
        "selection_domain": "trainval_sc24_internal_5fold_only (zero_sc25_access)",
        "rationale": rationale,
        "sc24_ablation_table": summary_rows,
        "regime_gap_decomposition": gap_decomp,
    }

    if out_summary_csv is not None:
        out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out_summary_csv, index=False, encoding="utf-8")
    if out_frozen_spec_json is not None:
        out_frozen_spec_json.parent.mkdir(parents=True, exist_ok=True)
        out_frozen_spec_json.write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary_df, frozen_spec
