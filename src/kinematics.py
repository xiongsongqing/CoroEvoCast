# -*- coding: utf-8 -*-
"""
1D Aerodynamic Drag-Based Model (DBM; Vršnak et al. 2013) solver and in-fold
non-positive constrained log-transit-time ridge regression utilities (src/kinematics.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


def solve_dbm_hours_np(v0_kms: np.ndarray, gamma_1e7: float = 0.20, w_sw: float = 450.0) -> np.ndarray:
    """Vectorized 1D interplanetary aerodynamic drag transit-time solver (5 R_sun -> 1 AU)."""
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
    Fit standardized log-transit-time ridge regression strictly within the current training fold,
    selecting L2 regularization via in-fold cross-validation.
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
    """Predict transit times (hours) from a training-fold fitted log-ridge dictionary."""
    x64 = np.nan_to_num(np.asarray(x_te, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    z = np.clip((x64 - fitted["feat_mean"]) / np.maximum(fitted["feat_std"], 1e-4), -8.0, 8.0)
    log_t = float(fitted["base_log"]) + z @ fitted["w_std"] + float(fitted["b_std"])
    return np.clip(np.exp(np.clip(log_t, 2.4, 5.2)), 15.0, 130.0).astype(np.float32)


def fit_1d_catalog_dbm_cv_predictions(df_cv: pd.DataFrame) -> np.ndarray:
    """Out-of-fold 1D analytic DBM baseline calibrated strictly on each outer fold's training split."""
    preds = np.full(len(df_cv), np.nan, dtype=np.float64)
    sp_all = pd.to_numeric(df_cv["cdaw_linear_speed_kms"], errors="coerce").fillna(450.0).to_numpy(dtype=np.float64)
    tt_all = pd.to_numeric(df_cv["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    prim_all = (df_cv["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(tt_all)
    folds = df_cv["cv5_fold"].astype(int).to_numpy()

    for f in sorted(np.unique(folds)):
        te_m = folds == f
        val_f = (int(f) + 1) % max(int(len(np.unique(folds))), 1)
        tr_m = (folds != f) & (folds != val_f) & prim_all
        if tr_m.sum() >= 5:
            sp_tr, tt_tr = sp_all[tr_m], tt_all[tr_m]

            def _obj(lg: float) -> float:
                t_hat = solve_dbm_hours_np(sp_tr, gamma_1e7=float(10.0**lg), w_sw=400.0)
                return float(np.mean(np.abs(t_hat - tt_tr)))

            opt = minimize_scalar(_obj, bounds=(-1.3, 1.3), method="bounded")
            g_best = float(10.0**opt.x)
        else:
            g_best = 0.20
        preds[te_m] = solve_dbm_hours_np(sp_all[te_m], gamma_1e7=g_best, w_sw=400.0)
    return preds
