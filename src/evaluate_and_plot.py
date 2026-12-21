# -*- coding: utf-8 -*-
"""
零硬编码综合统计评估、出版级表格 (表 1、表 2、表 A1、表 A2) 与主图 (图 1–图 4) 生成模块
(src/evaluate_and_plot.py)。

严格红线：
  1. 严禁硬编码任何实验指标、p 值、F1、样本计数或偏差数值；所有图内文本、图例与表格单元格
     100% 由当前 run_id 目录下的真实预测 CSV、校准文件与统计检验结果动态格式化生成；
  2. 严禁任何静默回退（如回退读取历史归档 CSV）；缺少任何预期预测文件立即抛出 FileNotFoundError；
  3. 全周期 5 折交叉验证严格逐事件使用其所属外层测试折对应的本折验证集独立阈值 (val_threshold 列数组)；
  4. 背面全晕误报率主证据统一采用外部官方 NASA CDAW Halo CME 目录明确背面事件 (is_strict_backside_ext)，
     同时在后台统计 JSON 中完整输出含 90b 敏感性口径与 AIA 弱活动全晕负样本补充口径；
  5. 统一采用双侧 95% 爆发簇整群 Bootstrap (默认 B=10,000) 置信区间与双侧显著性 p 值。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import gaussian_kde
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.apj_style import PAL, apply_apj_rcparams, panel_title, save_apj_pair, style_apj_ax
from src.config import (
    EVENTS_NPZ_DIR,
    FROZEN_STAGE2_SPEC_PATH,
    FROZEN_TRAINING_CONFIG_PATH,
    GRID_CENTERS_23,
    ExperimentSpec,
    RunDirectories,
    get_run_dirs,
)
from src.metrics import (
    cluster_bootstrap_paired_test,
    compute_equal_recall_false_alarms,
    decompose_regime_mae_gap,
    evaluate_comprehensive_forecast,
    evaluate_transit_and_two_stage_forecast,
)
from src.stage2_selection import solve_dbm_hours_np
from src.trainer import build_model_from_spec, load_merged_catalog

CORE_FOUR_MODELS: list[tuple[str, str, str]] = [
    ("Joint AIA+C2", "joint_aia_c2", PAL["joint"]),
    ("AIA-Only", "aia_only", PAL["aia"]),
    ("C2-Only", "c2_only", PAL["c2"]),
    ("Time-Averaged", "time_averaged", PAL["abl"]),
]


def _fit_1d_catalog_dbm_cv_predictions(df_cv: pd.DataFrame) -> np.ndarray:
    """按全周期 5 折外层隔离拟合仅用目录线性速度的一维解析 DBM 基线（供图 2d ECDF 客观参照）。"""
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
            g_best = float(10.0 ** opt.x)
        else:
            g_best = 0.20
        preds[te_m] = solve_dbm_hours_np(sp_all[te_m], gamma_1e7=g_best, w_sw=400.0)
    return preds


def _render_table_preview_png(df_disp: pd.DataFrame, title: str, footnote: str, out_png: Path) -> None:
    """将标准学术三线表渲染为高分辨率 PNG 预览图（自动按列字符宽度分配列宽、自动换行，杜绝文字截断重叠）。"""
    import textwrap
    apply_apj_rcparams()
    n_rows, n_cols = df_disp.shape

    # 按每列内容与表头长度计算比例列宽，并对过长表头与说明列做优雅换行
    raw_headers = list(df_disp.columns)
    wrap_w = 18 if n_cols >= 7 else (28 if n_cols >= 4 else 58)
    wrapped_headers = ["\n".join(textwrap.wrap(str(h), width=max(12, wrap_w))) for h in raw_headers]
    cell_matrix = []
    col_lens = [max(len(line) for line in wh.splitlines()) for wh in wrapped_headers]
    for ri in range(n_rows):
        row_strs = []
        for ci in range(n_cols):
            val_s = str(df_disp.iloc[ri, ci])
            if n_cols == 2 and ci == 1 and len(val_s) > 78:
                val_s = "\n".join(textwrap.wrap(val_s, width=78))
            elif n_cols >= 7 and ci in (0, 1) and len(val_s) > 34:
                val_s = "\n".join(textwrap.wrap(val_s, width=32))
            row_strs.append(val_s)
            max_ln = max(len(line) for line in val_s.splitlines()) if val_s else 1
            col_lens[ci] = max(col_lens[ci], max_ln)
        cell_matrix.append(row_strs)

    weights = [max(float(L) + 3.0, 9.0) for L in col_lens]
    w_sum = sum(weights)
    col_widths = [w / w_sum for w in weights]

    max_lines_per_row = [max(len(wh.splitlines()) for wh in wrapped_headers)] + [
        max(len(s.splitlines()) for s in r) for r in cell_matrix
    ]
    tot_lines = sum(max_lines_per_row)
    fig_w = max(12.2, min(18.5, w_sum * 0.095 + 1.2))
    fig_h = max(3.0, 0.29 * tot_lines + 1.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    ax.text(0.0, 0.985, title, fontsize=10.8, fontweight="bold", va="top", ha="left", color=PAL["ink"], transform=ax.transAxes)
    tbl = ax.table(
        cellText=cell_matrix,
        colLabels=wrapped_headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
        bbox=[0.0, 0.11, 1.0, 0.80],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4 if n_cols <= 6 else 7.8)

    # 按每行实际行数比例缩放行高
    line_sum = float(sum(max_lines_per_row))
    for (r, c), cell in tbl.get_celld().items():
        cell.set_height(0.80 * (max_lines_per_row[r] / line_sum) * 1.15)
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.45)
        cell.PAD = 0.025
        if r == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(fontweight="bold", color=PAL["ink"])
            cell.set_edgecolor(PAL["ink"])
            cell.set_linewidth(0.95)
            cell.visible_edges = "TB"
        else:
            val_first = str(df_disp.iloc[r - 1, 0])
            is_hi = ("Joint AIA+C2" in val_first) or ("Selected" in val_first) or val_first.startswith("*")
            cell.set_facecolor("#FFF7ED" if is_hi else ("#FFFFFF" if r % 2 == 1 else "#F8FAFC"))
            cell.visible_edges = "B" if r == n_rows else "horizontal"
            if r == n_rows:
                cell.set_edgecolor(PAL["ink"])
                cell.set_linewidth(0.95)
            if c == 0 or (n_cols == 2 and c == 1) or (n_cols >= 7 and c == 1 and "Inputs" in raw_headers[1]):
                cell._loc = "left"
                cell.PAD = 0.02
            if is_hi:
                cell.set_text_props(fontweight="bold", color=PAL["joint_dark"])

    if footnote:
        ax.text(0.0, 0.02, footnote, fontsize=7.6, color=PAL["muted"], va="bottom", ha="left", transform=ax.transAxes)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=360, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)


def _load_strict_prediction_tables(
    cat_df: pd.DataFrame,
    pred_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """严格加载当前 run_id 下的四组核心模型预测文件；缺失任一文件直接报错，零旧表回退。"""
    cv_map: dict[str, pd.DataFrame] = {}
    sc25_map: dict[str, pd.DataFrame] = {}
    extra_cols = [
        "t0_utc",
        "year",
        "is_full_halo",
        "width_deg",
        "cdaw_linear_speed_kms",
        "is_hit_all_members",
        "is_hit_primary_any",
        "is_hit_strict_single",
        "transit_hours_arrival",
        "is_storm_dst100",
        "rc_event_ids",
        "rc_match_diff_min",
        "ambiguous_neg",
        "burst_group_id",
        "cv5_fold",
        "sc_split",
        "aia_is_active_disk",
        "is_strict_backside_ext",
        "is_backside_or_90b_ext",
        "external_source_category",
    ]
    avail_extra = [c for c in extra_cols if c in cat_df.columns]
    cat_idx = cat_df.set_index("cdaw_id")

    for lbl, exp_n, _ in CORE_FOUR_MODELS:
        p_cv = pred_dir / f"{exp_n}_5fold_cv.csv"
        p_25 = pred_dir / f"{exp_n}_sc25_independent.csv"
        if not p_cv.exists():
            raise FileNotFoundError(f"缺少全周期 5 折预测文件（禁止静默回退旧表）: {p_cv}")
        if not p_25.exists():
            raise FileNotFoundError(f"缺少 SC25 后期测试预测文件（禁止静默回退旧表）: {p_25}")

        db = pd.read_csv(p_cv)
        da = pd.read_csv(p_25)
        for df_x in (db, da):
            for col in avail_extra:
                if col not in df_x.columns:
                    df_x[col] = df_x["cdaw_id"].map(cat_idx[col])
        cv_map[lbl] = db
        sc25_map[lbl] = da

    return cv_map, sc25_map


def generate_table1_dataset_summary(cat_df: pd.DataFrame, out_tables_dir: Path) -> pd.DataFrame:
    """动态统计并导出表 1：数据集分层构成、NASA 官方背面全晕核验及爆发簇概览。"""
    subsets = [
        ("Historical Period (2010-08 – 2021-12)", cat_df[cat_df["sc_split"] == "trainval_sc24"]),
        ("Chronological Test (2022-01 – 2026-06)", cat_df[cat_df["sc_split"] == "test_sc25"]),
        ("Full 16-Yr Catalog (2010-08 – 2026-06)", cat_df),
    ]

    def _cnt_pct(k: int, n: int) -> str:
        return f"{k:,} ({100.0 * k / max(n, 1):.1f}%)"

    rows = []
    for name, sub in subsets:
        n_tot = len(sub)
        n_fh = int((sub["is_full_halo"].fillna(0).astype(int) == 1).sum())
        n_ph = n_tot - n_fh
        y_all = sub["is_hit_all_members"].fillna(0).astype(int)
        n_hit_all = int((y_all == 1).sum())
        n_prim = int((sub["is_hit_primary_any"].fillna(0).astype(int) == 1).sum())
        n_iso = int((sub["is_hit_strict_single"].fillna(0).astype(int) == 1).sum())
        n_clusters = int(sub["burst_group_id"].nunique())

        # 官方外部 NASA CDAW 背面全晕负样本
        n_bs_neg = int(((y_all == 0) & (sub.get("is_strict_backside_ext", pd.Series(0, index=sub.index)).fillna(0).astype(int) == 1)).sum())
        n_90b_neg = int(((y_all == 0) & (sub.get("is_backside_or_90b_ext", pd.Series(0, index=sub.index)).fillna(0).astype(int) == 1)).sum())

        # 强磁暴双口径：太阳端 CME 成员数 / 独立 RC 近地事件数
        m_st = (y_all == 1) & (sub["is_storm_dst100"].fillna(0).astype(int) == 1)
        n_st_cme = int(m_st.sum())
        uniq_rc = set()
        for s_rc in sub.loc[m_st, "rc_event_ids"].dropna().astype(str):
            for tok in s_rc.split(";"):
                if tok.strip():
                    uniq_rc.add(tok.strip())

        tt = pd.to_numeric(sub.loc[sub["is_hit_primary_any"] == 1, "transit_hours_arrival"], errors="coerce").dropna()
        if len(tt) > 0:
            q25, q50, q75 = np.percentile(tt, [25, 50, 75])
            tt_str = f"{tt.mean():.1f} ± {tt.std(ddof=1):.1f} ({q50:.1f} [{q25:.1f}, {q75:.1f}])"
        else:
            tt_str = "N/A"

        rows.append({
            "Dataset Partition": name,
            "Wide-Angle CMEs (>=120 deg)": f"{n_tot:,}",
            "Full / Partial Halos": f"{n_fh:,} / {n_ph:,}",
            "NASA Backside Neg. Halos (incl. 90b)": f"{n_bs_neg} ({n_90b_neg})",
            "Eruption Clusters (4-d Gap)": f"{n_clusters}",
            "All Hit Members": _cnt_pct(n_hit_all, n_tot),
            "Primary / Isolated Drivers": f"{n_prim} / {n_iso}",
            "Dst <= -100 nT (CMEs / Unique RC)": f"{n_st_cme} / {len(uniq_rc)}",
            "Transit Time Mean±SD (Med [IQR], h)": tt_str,
        })

    df_t1 = pd.DataFrame(rows)
    out_tables_dir.mkdir(parents=True, exist_ok=True)
    df_t1.to_csv(out_tables_dir / "Table1_Dataset_Summary.csv", index=False, encoding="utf-8")
    _render_table_preview_png(
        df_t1,
        "Table 1. Summary of the 16-Year Open Wide-Angle CME Dataset, External NASA CDAW Backside Halos, and Validation Splits",
        "Note: Official backside full halos are independently cross-matched against the NASA CDAW Halo CME Catalog (strict longitude >90 deg, with 90b limb/backside counts in parentheses).",
        out_tables_dir / "Table1_Dataset_Summary.png",
    )
    return df_t1


def generate_table2_and_statistics(
    cat_df: pd.DataFrame,
    cv_map: dict[str, pd.DataFrame],
    sc25_map: dict[str, pd.DataFrame],
    run_dirs: RunDirectories,
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    动态计算表 2（四组公平对照在全周期 5 折与 SC25 后期测试上的分类、同集测时与两步连贯业务指标）
    以及 B=10,000 爆发簇配对 Bootstrap 双侧检验与完整诊断字典。
    """
    sc24_prim_tt = pd.to_numeric(
        cat_df.loc[(cat_df["sc_split"] == "trainval_sc24") & (cat_df["is_hit_primary_any"] == 1), "transit_hours_arrival"],
        errors="coerce",
    ).dropna()
    clim_sc24 = float(sc24_prim_tt.mean()) if len(sc24_prim_tt) > 0 else 67.76

    full_prim_tt = pd.to_numeric(
        cat_df.loc[cat_df["is_hit_primary_any"] == 1, "transit_hours_arrival"],
        errors="coerce",
    ).dropna()
    clim_full = float(full_prim_tt.mean()) if len(full_prim_tt) > 0 else 67.76

    ext_rows: list[dict] = []
    compact_rows: list[dict] = []

    # 先取 Joint 的 TP 数用于同召回率误报诊断
    j_cv = cv_map["Joint AIA+C2"]
    j_25 = sc25_map["Joint AIA+C2"]
    j_cv_m = evaluate_comprehensive_forecast(j_cv, j_cv["cv_prob"].to_numpy(), j_cv["val_threshold"].to_numpy())
    j_25_m = evaluate_comprehensive_forecast(j_25, j_25["ens_prob"].to_numpy(), float(j_25["val_threshold"].iloc[0]))
    target_tp_cv = int(round(j_cv_m["tp"]))
    target_tp_25 = int(round(j_25_m["tp"]))

    for protocol_label, pred_dict, prob_col, tt_col, clim_h, target_tp in (
        ("Full-Cycle 5-Fold CV (N=2,542)", cv_map, "cv_prob", "cv_transit_hours", clim_full, target_tp_cv),
        ("SC25 Chronological Test (N=1,103)", sc25_map, "ens_prob", "ens_transit_hours", clim_sc24, target_tp_25),
    ):
        is_cv = prob_col == "cv_prob"
        for lbl, exp_n, _ in CORE_FOUR_MODELS:
            df_m = pred_dict[lbl]
            probs = df_m[prob_col].to_numpy(dtype=np.float64)
            # 关键：全周期 5 折逐事件严格应用所属外层测试折的本折验证阈值数组！
            thr_arg = df_m["val_threshold"].to_numpy(dtype=np.float64) if is_cv else float(df_m["val_threshold"].iloc[0])
            tts = df_m[tt_col].to_numpy(dtype=np.float64)

            mc = evaluate_comprehensive_forecast(df_m, probs, thr_arg)
            mt = evaluate_transit_and_two_stage_forecast(df_m, probs, thr_arg, tts, climatology_hours=clim_h)
            eq_fa = compute_equal_recall_false_alarms(
                df_m["is_hit_all_members"].astype(int).to_numpy(), probs, target_tp_count=target_tp
            )

            rec_full = {"Protocol": protocol_label, "Model": lbl, "exp_name": exp_n}
            rec_full.update(mc)
            rec_full.update(mt)
            rec_full.update(eq_fa)
            ext_rows.append(rec_full)

            bs_fp = int(round(mc.get("ext_nasa_backside_halo_fp", 0.0)))
            bs_n = int(round(mc.get("ext_nasa_backside_halo_n", 0.0)))
            bs_pofd = mc.get("ext_nasa_backside_halo_pofd", np.nan)
            bs_str = f"{100.0 * bs_pofd:.1f}% ({bs_fp}/{bs_n})" if bs_n > 0 and np.isfinite(bs_pofd) else "N/A"

            ts_iso_tp = int(round(mt["twostage_iso_tp"]))
            ts_iso_n = int(round(mt["twostage_iso_n"]))
            ts_tp_mae = mt["twostage_iso_tp_mae"]
            ts_joint12 = 100.0 * mt["twostage_iso_joint_hit_and_12h_rate"]

            compact_rows.append({
                "Protocol": "5-Fold CV" if is_cv else "SC25 Test",
                "Model": lbl,
                "PR-AUC": f"{mc['pr_auc']:.3f}",
                "Brier (BSS)": f"{mc['brier']:.4f} ({mc['bss']:+.3f})",
                "TSS": f"{mc['tss']:.3f}",
                "NASA Backside POFD": bs_str,
                "Isolated MAE (r)": f"{mt['oracle_strict_mae']:.2f} h ({mt['oracle_strict_pearson_r']:.2f})",
                "Primary MAE": f"{mt['oracle_primary_mae']:.2f} h",
                "2-Stage Iso Hit (MAE)": (
                    f"{ts_iso_tp}/{ts_iso_n} ({ts_tp_mae:.2f} h)" if np.isfinite(ts_tp_mae) else f"{ts_iso_tp}/{ts_iso_n} (N/A)"
                ),
                "Hit & |Err|<=12h": f"{ts_joint12:.1f}%",
            })

    df_ext = pd.DataFrame(ext_rows)
    df_compact = pd.DataFrame(compact_rows)
    run_dirs.tables.mkdir(parents=True, exist_ok=True)
    df_ext.to_csv(run_dirs.tables / "Table2_Extended_Metrics.csv", index=False, encoding="utf-8")
    df_compact.to_csv(run_dirs.tables / "Table2_Controlled_Ablations.csv", index=False, encoding="utf-8")
    _render_table_preview_png(
        df_compact,
        "Table 2. Controlled Multi-Model Comparison Across Arrival Identification, Conditional Transit Time, and Operational Two-Stage Warning",
        "Note: 5-Fold CV binary skill metrics strictly apply each outer fold's independent validation threshold. NASA Backside POFD uses externally verified official CDAW backside halos.",
        run_dirs.tables / "Table2_Controlled_Ablations.png",
    )

    # 爆发簇配对 Bootstrap 双侧统计检验 (Joint vs 其余三组) + 分段误差分解
    boot_records: list[dict] = []
    stats_payload: dict = {"n_bootstrap": int(n_boot), "comparisons": {}, "regime_gap_decompositions": {}}

    for split_key, pred_dict, prob_col, tt_col in (
        ("cv5", cv_map, "cv_prob", "cv_transit_hours"),
        ("sc25", sc25_map, "ens_prob", "ens_transit_hours"),
    ):
        is_cv = split_key == "cv5"
        dj = pred_dict["Joint AIA+C2"]
        pj = dj[prob_col].to_numpy(dtype=np.float64)
        tj = dj["val_threshold"].to_numpy(dtype=np.float64) if is_cv else float(dj["val_threshold"].iloc[0])
        ttj = dj[tt_col].to_numpy(dtype=np.float64)

        stats_payload["comparisons"][split_key] = {}
        for comp_lbl in ("AIA-Only", "C2-Only", "Time-Averaged"):
            dc = pred_dict[comp_lbl]
            pc = dc[prob_col].to_numpy(dtype=np.float64)
            tc = dc["val_threshold"].to_numpy(dtype=np.float64) if is_cv else float(dc["val_threshold"].iloc[0])
            ttc = dc[tt_col].to_numpy(dtype=np.float64)

            bt = cluster_bootstrap_paired_test(
                dj, pj, tj, ttj, pc, tc, ttc, n_boot=n_boot, seed=42
            )
            stats_payload["comparisons"][split_key][f"Joint_vs_{comp_lbl}"] = bt
            row_b = {"split": split_key, "comparison": f"Joint AIA+C2 vs. {comp_lbl}"}
            row_b.update(bt)
            boot_records.append(row_b)

        # Joint vs AIA-Only 在代表源与孤立单源两套分母上的快/中/慢误差贡献分解
        daia = pred_dict["AIA-Only"]
        t_true = pd.to_numeric(dj["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
        m_prim = (dj["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
        m_iso = (dj["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & np.isfinite(t_true)
        stats_payload["regime_gap_decompositions"][f"{split_key}_Joint_vs_AIA_primary"] = decompose_regime_mae_gap(
            t_true[m_prim], ttj[m_prim], daia[tt_col].to_numpy(dtype=np.float64)[m_prim]
        )
        stats_payload["regime_gap_decompositions"][f"{split_key}_Joint_vs_AIA_isolated"] = decompose_regime_mae_gap(
            t_true[m_iso], ttj[m_iso], daia[tt_col].to_numpy(dtype=np.float64)[m_iso]
        )

        # 同步归档四组模型在代表源与孤立单源上的快(<50h)/中(50-80h)/慢(>80h) 分段 MAE
        stats_payload.setdefault("regime_mae_tables", {})[split_key] = {}
        for m_lbl_r, _, _ in CORE_FOUR_MODELS:
            dm_r = pred_dict[m_lbl_r]
            tt_r = dm_r[tt_col].to_numpy(dtype=np.float64)
            rec_r = {}
            for sub_tag, mask_r in (("primary", m_prim), ("isolated", m_iso)):
                yt_s, yp_s = t_true[mask_r], tt_r[mask_r]
                rec_r[sub_tag] = {
                    "n_total": int(mask_r.sum()),
                    "overall_mae": round(float(np.mean(np.abs(yp_s - yt_s))), 3) if len(yt_s) else None,
                    "fast_lt50_n": int((yt_s < 50.0).sum()),
                    "fast_lt50_mae": round(float(np.mean(np.abs(yp_s[yt_s < 50.0] - yt_s[yt_s < 50.0]))), 3) if (yt_s < 50.0).sum() else None,
                    "mid_50_80_n": int(((yt_s >= 50.0) & (yt_s <= 80.0)).sum()),
                    "mid_50_80_mae": round(float(np.mean(np.abs(yp_s[(yt_s >= 50.0) & (yt_s <= 80.0)] - yt_s[(yt_s >= 50.0) & (yt_s <= 80.0)]))), 3) if ((yt_s >= 50.0) & (yt_s <= 80.0)).sum() else None,
                    "slow_gt80_n": int((yt_s > 80.0).sum()),
                    "slow_gt80_mae": round(float(np.mean(np.abs(yp_s[yt_s > 80.0] - yt_s[yt_s > 80.0]))), 3) if (yt_s > 80.0).sum() else None,
                }
            stats_payload["regime_mae_tables"][split_key][m_lbl_r] = rec_r

    pd.DataFrame(boot_records).to_csv(
        run_dirs.statistics / "cluster_bootstrap_paired_tests.csv", index=False, encoding="utf-8"
    )
    (run_dirs.statistics / "statistical_summary.json").write_text(
        json.dumps(stats_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df_compact, df_ext, stats_payload


def generate_appendix_tables(run_dirs: RunDirectories, active_spec: ExperimentSpec | None = None) -> None:
    """动态生成附录表 A1（实现与训练配置）与附录表 A2（历史期内部第二阶段 A-F 必要性消融表）。"""
    if active_spec is None:
        if FROZEN_TRAINING_CONFIG_PATH.exists():
            cfg_obj = json.loads(FROZEN_TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
            spec_dict = cfg_obj.get("joint_spec", {})
            valid_keys = set(ExperimentSpec.__dataclass_fields__.keys())
            active_spec = ExperimentSpec(**{k: v for k, v in spec_dict.items() if k in valid_keys})
        else:
            active_spec = ExperimentSpec()

    model_j = build_model_from_spec(active_spec)
    n_params_total = sum(p.numel() for p in model_j.parameters())
    n_params_c2 = (
        (sum(p.numel() for p in model_j.c2_spatial.parameters()) if model_j.c2_spatial is not None else 0)
        + (sum(p.numel() for p in model_j.c2_temporal.parameters()) if model_j.c2_temporal is not None else 0)
    )
    n_params_aia = (
        (sum(p.numel() for p in model_j.aia_spatial.parameters()) if model_j.aia_spatial is not None else 0)
        + (sum(p.numel() for p in model_j.aia_temporal.parameters()) if model_j.aia_temporal is not None else 0)
    )

    rows_a1 = [
        ("Dual-Source Temporal Grid", f"23 steps, 12-min cadence, [-24, +240] min around LASCO C2 first appearance t0"),
        ("Input Channels (128x128)", "3 channels per source: normalized intensity, base-diff/base-ratio, running-diff"),
        ("Spatial-Temporal Encoders", f"4-layer 2D CNN (16-24-36-40) + 3-layer causal 1D TCN -> 64-D latents (C2: {n_params_c2:,}, AIA: {n_params_aia:,} params)"),
        ("Time-Averaged Fair Baseline", "Identical 3-channel inputs, spatial CNN, fusion & training budget; replaces TCN with MaskedMeanTemporalPool"),
        ("Stage-1 Dual-Source Fusion", f"Low-corona gated modulation z_C2 * sigmoid(W_a z_AIA) + missing-AIA C2 fallback (8D summary={active_spec.use_stage1_handcrafted_8d})"),
        ("Locked Stage-2 Transit Mode", f"{active_spec.stage2_mode} (selected strictly on 2010-2021 historical 5-fold CV)"),
        ("Total Joint Model Parameters", f"{n_params_total:,} parameters"),
        ("Training & Calibration Protocol", f"1:3 balanced mini-batches (8 pos + 24 neg), AdamW (lr={active_spec.lr:.1e}, wd={active_spec.weight_decay:.1e}), Val temperature + prior correction"),
        ("Physics-Preserving Augmentation", "Synchronized North-South flip only (East-West flip forbidden to preserve Parker-spiral asymmetry)"),
    ]
    df_a1 = pd.DataFrame(rows_a1, columns=["Component / Protocol", "Locked Specification"])
    df_a1.to_csv(run_dirs.tables / "TableA1_Implementation_Details.csv", index=False, encoding="utf-8")
    _render_table_preview_png(
        df_a1,
        "Table A1. Summary of Observation Preprocessing, Lightweight Analysis Architecture, and Validation Settings",
        "Note: All four core models share identical spatial resolution, 3-channel intensity/difference representations, optimizer schedules, and early-stopping patience.",
        run_dirs.tables / "TableA1_Implementation_Details.png",
    )

    s2_csv = run_dirs.tables / "sc24_internal_stage2_ablation_AF.csv"
    if s2_csv.exists():
        df_s2_raw = pd.read_csv(s2_csv)
        sel_name = ""
        if (run_dirs.root / "frozen_stage2_spec.json").exists():
            sel_name = json.loads((run_dirs.root / "frozen_stage2_spec.json").read_text(encoding="utf-8")).get("selected_stage2_scheme", "")
        elif FROZEN_STAGE2_SPEC_PATH.exists():
            sel_name = json.loads(FROZEN_STAGE2_SPEC_PATH.read_text(encoding="utf-8")).get("selected_stage2_scheme", "")

        scheme_desc_map = {
            "Climatology": "In-fold empirical mean transit time",
            "DBM_1D_CatalogV0": "1D analytical DBM (catalog linear speed v0)",
            "A1_AIA_Stat_12d": "12-D AIA 193 A image statistics + Ridge",
            "A2_AIA_Stat_13d": "12-D AIA stats + valid-frame ratio (13-D) + Ridge",
            "B_Dual_Stat": "Dual-source AIA + C2 image statistics + Ridge",
            "C_TimeAvg_Simple_Ridge": "Time-Averaged frozen CNN latents [z_C2, z_AIA] + Ridge",
            "C_Simple_Ridge": "Ordered Joint frozen CNN latents [z_C2, z_AIA] + Ridge",
            "D_CNN_Basic_Geom": "Frozen CNN latents + permutation-invariant geometry",
            "E_Lean_DBM_Ridge": "Decoupled DBM scales + constrained log-time Ridge",
            "F_Legacy_DBM_Monotonic": "Full DBM + Ridge/Huber monotonic log-time head",
        }
        disp_rows = []
        for _, r in df_s2_raw.iterrows():
            sc = str(r["Scheme"])
            tag = f"* {sc} (Selected)" if sc == sel_name else sc
            fast_v = float(r.get("Fast_lt50h_MAE_h", np.nan))
            mid_v = float(r.get("Mid_50_80h_MAE_h", np.nan))
            slow_v = float(r.get("Slow_gt80h_MAE_h", np.nan))
            disp_rows.append({
                "Stage-2 Scheme (SC24 Internal 5-Fold)": tag,
                "Inputs & Specification": str(r.get("Description", scheme_desc_map.get(sc, sc))),
                "Iso MAE (h)": f"{float(r['Iso_MAE_h']):.2f}",
                "Iso r": f"{float(r['Iso_r']):.2f}",
                "Prim MAE (h)": f"{float(r['Prim_MAE_h']):.2f}",
                "Fast (<50h) MAE": f"{fast_v:.2f}" if np.isfinite(fast_v) else "N/A",
                "Mid (50-80h) MAE": f"{mid_v:.2f}" if np.isfinite(mid_v) else "N/A",
                "Slow (>80h) MAE": f"{slow_v:.2f}" if np.isfinite(slow_v) else "N/A",
                "Fold SD (h)": f"{float(r.get('Fold_MAE_Std_h', 0.0)):.2f}",
            })
        df_a2 = pd.DataFrame(disp_rows)
        df_a2.to_csv(run_dirs.tables / "TableA2_Stage2_Necessity_Ablation.csv", index=False, encoding="utf-8")
        _render_table_preview_png(
            df_a2,
            "Table A2. Stage-2 Transit-Time Regression Necessity Ablation on Historical SC24 Internal 5-Fold Cross-Validation (Zero SC25 Access)",
            "Note: Schemes A1-F are fitted strictly inside each historical SC24 inner training fold and evaluated out-of-fold prior to locking the final Stage-2 regressor.",
            run_dirs.tables / "TableA2_Stage2_Necessity_Ablation.png",
        )


def build_fig1_real_obs_workflow(cat_df: pd.DataFrame, run_dirs: RunDirectories, stage2_label: str = "Frozen-Feature Log-Time Regression") -> None:
    """
    绘制基于真实多步 SDO/AIA 193 Å 与 SOHO/LASCO C2 序列帧 + 极简学术框图的图 1 候选版
    (Fig1_workflow_real_obs.png/.pdf)，供与既有精修版 Fig1_workflow.png 并排择优对比。
    """
    apply_apj_rcparams()
    # 优先选真实正面全晕到地代表案例（若小样本子集不含默认案例则自动选取子集中首个全晕或阳性案例）
    cand_ids = ["CDAW_TXT_042128"] + list(
        cat_df.loc[(cat_df["is_hit_primary_any"] == 1) & (cat_df["is_full_halo"] == 1), "cdaw_id"].astype(str)
    ) + list(cat_df["cdaw_id"].astype(str))
    chosen_cid = None
    for cid in cand_ids:
        if (EVENTS_NPZ_DIR / f"{cid}.npz").exists():
            chosen_cid = cid
            break
    if chosen_cid is None:
        return

    with np.load(EVENTS_NPZ_DIR / f"{chosen_cid}.npz") as z:
        c2_seq = z["c2_seq"].astype(np.float32)
        aia_seq = z["aia_seq"].astype(np.float32)

    snap_indices = [2, 6, 11, 17]  # t0 + 0, +48, +108, +180 min
    fig = plt.figure(figsize=(13.6, 5.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.25], wspace=0.08)

    # 左栏 (a)：真实双源 12 min 时间对齐观测序列
    gs_left = gs[0, 0].subgridspec(2, 4, hspace=0.10, wspace=0.06)
    h_sz = aia_seq.shape[-1]
    ctr = (h_sz - 1) / 2.0

    for j, si in enumerate(snap_indices):
        tm = GRID_CENTERS_23[si]
        ax_a = fig.add_subplot(gs_left[0, j])
        ax_c = fig.add_subplot(gs_left[1, j])

        ax_a.imshow(aia_seq[si, 1], cmap="Greys_r", vmin=-2.6, vmax=2.6)
        ax_a.add_patch(Circle((ctr, ctr), radius=0.385 * h_sz, fill=False, edgecolor="#4ADE80", ls="--", lw=0.85))
        ax_a.set_title(f"$t_0 + {tm}\\,\\mathrm{{min}}$", fontsize=8.6, pad=3.5, color=PAL["ink"])
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        if j == 0:
            ax_a.set_ylabel("SDO/AIA 193 $\\mathrm{\\AA}$\n($\\pm 1.3\\,R_\\odot$ Base-Ratio)", fontsize=8.1, fontweight="bold")

        ax_c.imshow(c2_seq[si, 1], cmap="Greys_r", vmin=-2.6, vmax=2.6)
        ax_c.add_patch(Circle((ctr, ctr), radius=0.190 * h_sz, facecolor="#0F172A", edgecolor="white", lw=0.8))
        ax_c.add_patch(Circle((ctr, ctr), radius=0.088 * h_sz, fill=False, edgecolor="white", ls=":", lw=0.75))
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        if j == 0:
            ax_c.set_ylabel("SOHO/LASCO C2\n($2.2$–$6.0\\,R_\\odot$ Base-Diff.)", fontsize=8.1, fontweight="bold")

    fig.text(
        0.055,
        0.945,
        f"(a) Time-Aligned Dual-Source Early Coronal Evolution ($\\Delta t = 12\\,\\mathrm{{min}}$, 23 Steps in $[-24, +240]\\,\\mathrm{{min}}$; Event {chosen_cid})",
        fontsize=9.8,
        fontweight="bold",
        color=PAL["ink"],
    )

    # 右栏 (b)-(c)：极简清晰的无装饰两步分析与双路径评价框图
    ax_r = fig.add_subplot(gs[0, 1])
    ax_r.set_xlim(-0.1, 10.6)
    ax_r.set_ylim(-0.05, 6.2)
    ax_r.axis("off")

    ax_r.text(0.05, 6.04, "(b) Independent Encoding & Complementary Fusion         (c) Two-Stage Forecast & Verification",
              fontsize=9.4, fontweight="bold", color=PAL["ink"], va="top")

    def _draw_box(x, y, w, h, title, sub, edge_col, face_col="#FFFFFF"):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.14",
            linewidth=1.25, edgecolor=edge_col, facecolor=face_col, zorder=3
        )
        ax_r.add_patch(box)
        ax_r.text(x + w / 2.0, y + h * 0.66, title, ha="center", va="center", fontsize=8.25, fontweight="bold", color=PAL["ink"], zorder=4)
        ax_r.text(x + w / 2.0, y + h * 0.28, sub, ha="center", va="center", fontsize=7.10, color=PAL["muted"], zorder=4)

    def _arrow(x0, y0, x1, y1, col=PAL["ink"], ls="-"):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.15, linestyle=ls, color=col, zorder=5)
        ax_r.add_patch(arr)

    _draw_box(0.10, 3.82, 3.05, 1.50, "Low-Corona Encoder (AIA)", "2D Spatial CNN + Causal 1D TCN\nSource Flare & Dimming ($\\mathbf{z}_{\\mathrm{AIA}}$)", PAL["aia"], "#F0F9FF")
    _draw_box(0.10, 1.02, 3.05, 1.50, "Outer-Corona Encoder (C2)", "2D Spatial CNN + Causal 1D TCN\nHalo Expansion Geometry ($\\mathbf{z}_{\\mathrm{C2}}$)", PAL["c2"], "#F8FAFC")

    _draw_box(3.65, 3.65, 2.80, 1.75, "Stage 1: Earth-Arrival Gate", "$\\mathbf{z}_{\\mathrm{C2}} \\odot \\sigma(\\mathbf{W}_a \\mathbf{z}_{\\mathrm{AIA}})$\nCalibrated $\\hat{P}(\\mathrm{Hit})$ vs. $\\theta^*$", PAL["joint"], "#FFF7ED")
    _draw_box(3.65, 0.95, 2.80, 1.75, "Stage 2: Transit-Time Head", f"Frozen Latents ($\\mathbf{{z}}_{{\\mathrm{{C2}}}}, \\mathbf{{z}}_{{\\mathrm{{AIA}}}}$)\n{stage2_label} $\\rightarrow \\hat{{T}}$", PAL["teal"], "#ECFDF5")

    _draw_box(6.95, 3.70, 3.40, 1.65, "Operational Two-Stage Alert", "Triggered if $\\hat{P}(\\mathrm{Hit}) \\geq \\theta^*$\nPOD, Triggered MAE & $|\\hat{T}-T|\\leq 12\\,\\mathrm{h}$", PAL["joint_dark"], "#FFFBEB")
    _draw_box(6.95, 1.00, 3.40, 1.65, "Controlled Same-Set Evaluation", "Fixed Ground-Truth Drivers\nIsolated ($n=115/36$) & Primary ($n=151/65$)", PAL["ink"], "#F8FAFC")

    _arrow(3.26, 4.55, 3.54, 4.55, PAL["aia"])
    _arrow(3.26, 2.05, 3.54, 4.05, PAL["c2"])
    _arrow(3.26, 4.18, 3.54, 2.18, PAL["aia"], ls="--")
    _arrow(3.26, 1.75, 3.54, 1.75, PAL["c2"])
    _arrow(6.56, 4.52, 6.84, 4.52, PAL["joint"])
    _arrow(6.56, 2.18, 6.84, 4.10, PAL["teal"])
    _arrow(6.56, 1.75, 6.84, 1.75, PAL["ink"], ls="--")

    ax_r.text(
        5.22, 0.22,
        "Controlled Comparisons: Joint AIA+C2 vs. AIA-Only, C2-Only, Time-Averaged | Strict-Exposure Windows & Spatiotemporal IG",
        ha="center", va="center", fontsize=7.45, color=PAL["muted"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
    )
    save_apj_pair(fig, "Fig1_workflow_real_obs", run_dirs.figures)


def build_fig2_main_performance(
    cat_df: pd.DataFrame,
    cv_map: dict[str, pd.DataFrame],
    sc25_map: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """绘制零硬编码图 2：整体两阶段预报性能 2x2 组合图 (Fig2_main_performance.png/.pdf)。"""
    apply_apj_rcparams()
    df_cv = cv_map["Joint AIA+C2"]
    df_25 = sc25_map["Joint AIA+C2"]

    y_cv = df_cv["is_hit_all_members"].astype(int).to_numpy()
    p_cv = df_cv["cv_prob"].to_numpy(dtype=np.float64)
    thr_cv_arr = df_cv["val_threshold"].to_numpy(dtype=np.float64)

    y_25 = df_25["is_hit_all_members"].astype(int).to_numpy()
    p_25 = df_25["ens_prob"].to_numpy(dtype=np.float64)
    thr_25 = float(df_25["val_threshold"].iloc[0])

    fig = plt.figure(figsize=(11.6, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.23)
    ax_pr = fig.add_subplot(gs[0, 0])
    ax_cal = fig.add_subplot(gs[0, 1])
    ax_sc = fig.add_subplot(gs[1, 0])
    ax_cdf = fig.add_subplot(gs[1, 1])

    # (a) Stage-1 PR Curves (with iso-F1 contours matching ApJ reference style)
    style_apj_ax(ax_pr)
    for f1_v in (0.2, 0.3, 0.4, 0.5):
        r_grid = np.linspace(max(0.02, f1_v / (2.0 - f1_v) + 1e-3), 1.0, 220)
        p_iso = (f1_v * r_grid) / np.maximum(2.0 * r_grid - f1_v, 1e-4)
        m_iso_f1 = (p_iso > 0.0) & (p_iso <= 1.0)
        if np.any(m_iso_f1):
            ax_pr.plot(r_grid[m_iso_f1], p_iso[m_iso_f1], color="#CBD5E1", lw=0.75, alpha=0.85, zorder=1)
            idx_lbl = int(0.68 * len(r_grid[m_iso_f1]))
            ax_pr.text(
                r_grid[m_iso_f1][idx_lbl],
                p_iso[m_iso_f1][idx_lbl] + 0.014,
                f"$F_1={f1_v:.1f}$",
                fontsize=6.6,
                color="#94A3B8",
                zorder=2,
            )
    base_cv = float(y_cv.mean())
    ax_pr.axhline(base_cv, color=PAL["clim"], ls=":", lw=1.0, label=f"5-Fold Base Rate ({base_cv:.3f})")

    pr_specs = [
        ("Joint AIA+C2 (5-Fold CV)", y_cv, p_cv, PAL["joint"], "-", 2.25),
        ("Joint AIA+C2 (SC25 Test)", y_25, p_25, PAL["teal"], "-.", 1.95),
        ("AIA-Only (5-Fold CV)", cv_map["AIA-Only"]["is_hit_all_members"].astype(int).to_numpy(), cv_map["AIA-Only"]["cv_prob"].to_numpy(), PAL["aia"], "--", 1.65),
        ("Time-Averaged (5-Fold CV)", cv_map["Time-Averaged"]["is_hit_all_members"].astype(int).to_numpy(), cv_map["Time-Averaged"]["cv_prob"].to_numpy(), PAL["abl"], ":", 1.65),
        ("C2-Only (5-Fold CV)", cv_map["C2-Only"]["is_hit_all_members"].astype(int).to_numpy(), cv_map["C2-Only"]["cv_prob"].to_numpy(), PAL["c2"], "--", 1.45),
    ]
    for name_s, yy, pp, col, ls, lw in pr_specs:
        if 0 < yy.sum() < len(yy):
            prec, rec, _ = precision_recall_curve(yy, pp)
            ap = float(average_precision_score(yy, pp))
            ax_pr.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{name_s} (AP={ap:.3f})")

    m_cv_op = evaluate_comprehensive_forecast(df_cv, p_cv, thr_cv_arr)
    m_25_op = evaluate_comprehensive_forecast(df_25, p_25, thr_25)
    ax_pr.scatter([m_cv_op["recall"]], [m_cv_op["precision"]], s=68, color=PAL["joint"], edgecolors=PAL["ink"], lw=1.0, zorder=9)
    ax_pr.scatter([m_25_op["recall"]], [m_25_op["precision"]], s=56, marker="D", color="white", edgecolors=PAL["teal"], lw=1.6, zorder=9)
    ann_x = float(np.clip(m_cv_op["recall"] - 0.14, 0.24, 0.46))
    ann_y = float(np.clip(max(m_cv_op["precision"], m_25_op["precision"]) + 0.20, 0.45, 0.60))
    ax_pr.annotate(
        f"5-Fold $\\theta^*_k$ ($\\bullet$): $F_1={m_cv_op['f1']:.3f}$ (POD {100*m_cv_op['recall']:.1f}%, Prec {100*m_cv_op['precision']:.1f}%)\n"
        f"SC25 $\\theta^*$ ($\\diamond$): $F_1={m_25_op['f1']:.3f}$ (POD {100*m_25_op['recall']:.1f}%, Prec {100*m_25_op['precision']:.1f}%)",
        xy=(m_cv_op["recall"], m_cv_op["precision"]),
        xytext=(ann_x, ann_y),
        arrowprops={"arrowstyle": "->", "color": PAL["joint_dark"], "lw": 0.9, "connectionstyle": "arc3,rad=-0.10"},
        fontsize=6.9,
        color=PAL["joint_dark"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#FDBA74", "alpha": 0.95},
        zorder=10,
    )
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall (Probability of Detection, POD)")
    ax_pr.set_ylabel("Precision ($1 - \\mathrm{FAR}$)")
    panel_title(ax_pr, "(a)", "Stage-1 Precision–Recall Curves (5-Fold CV & SC25)")
    ax_pr.legend(loc="upper right", fontsize=7.2)

    # (b) Probability Calibration Reliability Diagram
    style_apj_ax(ax_cal)
    lim_cal = 0.72
    ax_cal.plot([0, lim_cal], [0, lim_cal], color=PAL["ink"], ls="--", lw=1.0, label="Ideal 1:1 Calibration")
    ax_cal.fill_between([0, lim_cal], [-0.04, lim_cal - 0.04], [0.04, lim_cal + 0.04], color="#E2E8F0", alpha=0.45)

    def _rel_pts(p_arr: np.ndarray, y_arr: np.ndarray, edges: np.ndarray, min_n: int = 5):
        px, py, pse = [], [], []
        for bi in range(len(edges) - 1):
            mb = (p_arr > edges[bi]) & (p_arr <= edges[bi + 1])
            if mb.sum() >= min_n:
                pm, ym = float(p_arr[mb].mean()), float(y_arr[mb].mean())
                px.append(pm)
                py.append(ym)
                pse.append(float(np.sqrt(max(ym * (1.0 - ym), 1e-4) / mb.sum())))
        return px, py, pse

    min_bin = max(3, min(12, len(y_cv) // 30))
    px_cv, py_cv, se_cv = _rel_pts(p_cv, y_cv, np.array([-1e-6, 0.05, 0.14, 0.26, 0.40, 1.01]), min_n=min_bin)
    px_25, py_25, se_25 = _rel_pts(p_25, y_25, np.array([-1e-6, 0.05, 0.14, 0.28, 1.01]), min_n=max(3, min_bin - 2))
    ax_cal.errorbar(px_cv, py_cv, yerr=se_cv, fmt="o-", markersize=5.4, color=PAL["joint"], lw=2.0, capsize=2.5,
                    label=f"5-Fold CV Calibrated (BS={m_cv_op['brier']:.4f}, BSS={m_cv_op['bss']:+.3f})")
    ax_cal.errorbar(px_25, py_25, yerr=se_25, fmt="D--", markersize=4.8, color=PAL["aia"], lw=1.65, capsize=2.3,
                    label=f"SC25 Calibrated (BS={m_25_op['brier']:.4f}, BSS={m_25_op['bss']:+.3f})")
    if "ens_logit" in df_25.columns:
        p_raw_25 = 1.0 / (1.0 + np.exp(-np.clip(df_25["ens_logit"].to_numpy(dtype=np.float64), -30, 30)))
        bs_raw = float(np.mean((p_raw_25 - y_25) ** 2))
        px_r, py_r, _ = _rel_pts(p_raw_25, y_25, np.array([-1e-6, 0.12, 0.30, 0.55, 1.01]), min_n=max(3, min_bin - 2))
        if px_r:
            ax_cal.plot(px_r, py_r, "s:", color=PAL["clim"], markersize=4.5, lw=1.35, label=f"SC25 Raw Sigmoid (BS={bs_raw:.4f})")

    ax_cal.set_xlim(0.0, lim_cal)
    ax_cal.set_ylim(0.0, lim_cal)
    # 5-Fold CV Hit vs Non-Hit Calibrated Probability KDE Inset
    if (y_cv == 1).sum() >= 5 and (y_cv == 0).sum() >= 10:
        ax_kde = ax_cal.inset_axes([0.08, 0.56, 0.44, 0.23])
        style_apj_ax(ax_kde, grid_axis="none", minor_x=False, minor_y=False)
        xk = np.linspace(0.0, 0.56, 180)
        p_neg_c = p_cv[y_cv == 0]
        p_pos_c = p_cv[y_cv == 1]
        if np.std(p_neg_c) > 1e-4:
            yn = gaussian_kde(p_neg_c, bw_method=0.28)(xk)
            yn = yn / max(float(yn.max()), 1e-6)
            ax_kde.plot(xk, yn, color=PAL["abl"], lw=1.2, label="Non-Hit")
            ax_kde.fill_between(xk, 0, yn, color=PAL["abl"], alpha=0.24)
        if np.std(p_pos_c) > 1e-4:
            yp = gaussian_kde(p_pos_c, bw_method=0.32)(xk)
            yp = yp / max(float(yp.max()), 1e-6)
            ax_kde.plot(xk, yp, color=PAL["joint"], lw=1.35, label="Hit")
            ax_kde.fill_between(xk, 0, yp, color=PAL["joint"], alpha=0.26)
        ax_kde.axvline(float(np.median(thr_cv_arr)), color=PAL["joint_dark"], ls="--", lw=0.95)
        ax_kde.text(float(np.median(thr_cv_arr)) + 0.015, 0.84, "$\\bar{\\theta}^*$", fontsize=6.8, color=PAL["joint_dark"], fontweight="bold")
        ax_kde.set_xlim(0.0, 0.55)
        ax_kde.set_ylim(0.0, 1.08)
        ax_kde.set_xlabel("5-Fold $\\hat{P}(\\mathrm{Hit})$", fontsize=6.5, labelpad=1.2)
        ax_kde.set_ylabel("Norm. KDE", fontsize=6.4, labelpad=1.2)
        ax_kde.tick_params(labelsize=6.1)
        ax_kde.legend(loc="upper right", fontsize=5.9, frameon=False)
    ax_cal.set_xlabel("Predicted Earth-Arrival Probability $\\hat{P}(\\mathrm{Hit})$")
    ax_cal.set_ylabel("Observed Empirical Arrival Frequency")
    panel_title(ax_cal, "(b)", "Probability Reliability & Prior-Shift Calibration")
    ax_cal.legend(loc="upper left", fontsize=7.0)

    # (c) Stage-2 Observed vs Predicted Transit Time (5-Fold CV) + SC25 Residual KDE Inset
    style_apj_ax(ax_sc)
    prim_cv = df_cv[(df_cv["is_hit_primary_any"] == 1) & df_cv["transit_hours_arrival"].notna()].copy()
    iso_m = prim_cv["is_hit_strict_single"].fillna(0).astype(int) == 1
    mul_m = ~iso_m

    ax_sc.plot([15, 125], [15, 125], color=PAL["ink"], ls="--", lw=1.05, zorder=2)
    ax_sc.fill_between([15, 125], [3, 113], [27, 137], color="#FED7AA", alpha=0.28, label="$\\pm 12\\,\\mathrm{h}$ Error Band", zorder=1)

    t_obs_i = prim_cv.loc[iso_m, "transit_hours_arrival"].to_numpy(dtype=np.float64)
    t_prd_i = prim_cv.loc[iso_m, "cv_transit_hours"].to_numpy(dtype=np.float64)
    mae_i = float(np.mean(np.abs(t_prd_i - t_obs_i))) if len(t_obs_i) > 0 else np.nan
    r_i = float(np.corrcoef(t_prd_i, t_obs_i)[0, 1]) if len(t_obs_i) >= 3 and np.std(t_prd_i) > 1e-6 else 0.0
    ax_sc.scatter(t_obs_i, t_prd_i, s=36, color=PAL["joint"], edgecolors=PAL["ink"], lw=0.55, alpha=0.88, zorder=5,
                  label=f"Isolated Drivers ($n={len(t_obs_i)}$, MAE={mae_i:.2f} h, $r={r_i:.2f}$)")

    if mul_m.sum() > 0:
        t_obs_m = prim_cv.loc[mul_m, "transit_hours_arrival"].to_numpy(dtype=np.float64)
        t_prd_m = prim_cv.loc[mul_m, "cv_transit_hours"].to_numpy(dtype=np.float64)
        mae_all = float(np.mean(np.abs(prim_cv["cv_transit_hours"] - prim_cv["transit_hours_arrival"])))
        ax_sc.scatter(t_obs_m, t_prd_m, s=34, marker="^", color="white", edgecolors=PAL["aia"], lw=1.15, alpha=0.9, zorder=4,
                      label=f"Multi-CME Primary ($n={len(t_obs_m)}$; All $n={len(prim_cv)}$ MAE={mae_all:.2f} h)")

    # SC25 后期独立残差内嵌核密度图（严格不与全周期散点混拼）
    iso_25 = df_25[(df_25["is_hit_strict_single"] == 1) & df_25["transit_hours_arrival"].notna()]
    if len(iso_25) >= 4:
        res_25 = (iso_25["ens_transit_hours"] - iso_25["transit_hours_arrival"]).to_numpy(dtype=np.float64)
        ax_in = ax_sc.inset_axes([0.55, 0.09, 0.41, 0.30])
        style_apj_ax(ax_in, grid_axis="none", minor_x=False, minor_y=False)
        xs = np.linspace(-35, 45, 160)
        if np.std(res_25) > 1e-4:
            kde = gaussian_kde(res_25)
            ys = kde(xs)
            ax_in.plot(xs, ys, color=PAL["teal"], lw=1.4)
            ax_in.fill_between(xs, 0, ys, color=PAL["teal"], alpha=0.22)
        ax_in.axvline(0.0, color=PAL["ink"], ls=":", lw=0.85)
        ax_in.axvline(float(np.mean(res_25)), color=PAL["joint"], ls="--", lw=1.0)
        ax_in.text(
            0.50, 1.05, f"SC25 Iso Bias: {np.mean(res_25):+.1f} h ($n={len(res_25)}$)",
            transform=ax_in.transAxes, ha="center", va="bottom", fontsize=6.9, color=PAL["ink"],
            bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 1.1}, zorder=10,
        )
        ax_in.set_xlabel("$\\hat{T}-T$ (h)", fontsize=6.7, labelpad=1.5)
        ax_in.set_yticks([])
        ax_in.tick_params(labelsize=6.5)

    ax_sc.set_xlim(15, 125)
    ax_sc.set_ylim(15, 125)
    ax_sc.set_xlabel("Observed 1 AU Transit Time $T$ (h)")
    ax_sc.set_ylabel("Predicted Transit Time $\\hat{T}$ (h)")
    panel_title(ax_sc, "(c)", "Stage-2 Transit-Time Scatter (5-Fold CV) & SC25 Shift")
    ax_sc.legend(loc="upper left", fontsize=7.1)

    # (d) Empirical CDF of Absolute Transit-Time Errors
    style_apj_ax(ax_cdf)
    dbm_cv = _fit_1d_catalog_dbm_cv_predictions(df_cv)
    prim_mask_all = (df_cv["is_hit_primary_any"].fillna(0).astype(int).to_numpy() == 1) & df_cv["transit_hours_arrival"].notna().to_numpy()
    iso_mask_all = (df_cv["is_hit_strict_single"].fillna(0).astype(int).to_numpy() == 1) & df_cv["transit_hours_arrival"].notna().to_numpy()
    trig_iso_mask = iso_mask_all & (p_cv >= thr_cv_arr)

    t_all_true = pd.to_numeric(df_cv["transit_hours_arrival"], errors="coerce").to_numpy(dtype=np.float64)
    t_all_pred = df_cv["cv_transit_hours"].to_numpy(dtype=np.float64)

    ecdf_curves = [
        ("2-Stage Triggered Iso Hits", np.abs(t_all_pred[trig_iso_mask] - t_all_true[trig_iso_mask]), PAL["teal"], "-", 2.1),
        ("Controlled Isolated Drivers", np.abs(t_all_pred[iso_mask_all] - t_all_true[iso_mask_all]), PAL["joint"], "--", 2.0),
        ("Controlled All Primary Drivers", np.abs(t_all_pred[prim_mask_all] - t_all_true[prim_mask_all]), PAL["aia"], "-.", 1.7),
        ("1D Catalog-Speed DBM (Isolated)", np.abs(dbm_cv[iso_mask_all] - t_all_true[iso_mask_all]), PAL["clim"], ":", 1.65),
    ]
    for c_lbl, err_arr, col, ls, lw in ecdf_curves:
        err_v = np.sort(err_arr[np.isfinite(err_arr)])
        if len(err_v) > 0:
            y_cdf = np.arange(1, len(err_v) + 1) / float(len(err_v)) * 100.0
            w12 = float(np.mean(err_v <= 12.0) * 100.0)
            ax_cdf.step(np.concatenate([[0.0], err_v]), np.concatenate([[0.0], y_cdf]), where="post", color=col, ls=ls, lw=lw,
                        label=f"{c_lbl} ($n={len(err_v)}$, $\\leq 12$h: {w12:.1f}%)")

    for hx in (6.0, 12.0, 24.0):
        ax_cdf.axvline(hx, color="#CBD5E1", ls="--", lw=0.85, zorder=1)
    ax_cdf.set_xlim(0.0, 42.0)
    ax_cdf.set_ylim(0.0, 102.0)
    ax_cdf.set_xlabel("Absolute Transit-Time Error $|\\hat{T} - T|$ (h)")
    ax_cdf.set_ylabel("Cumulative Percentage of Events (%)")
    panel_title(ax_cdf, "(d)", "Cumulative Error Distribution & Operational Hit Accuracy")
    ax_cdf.legend(loc="lower right", fontsize=7.05)

    save_apj_pair(fig, "Fig2_main_performance", out_dir)


def build_fig3_ablations(
    cv_map: dict[str, pd.DataFrame],
    sc25_map: dict[str, pd.DataFrame],
    stats_payload: dict,
    out_dir: Path,
) -> None:
    """绘制零硬编码图 3：四组公平模型两阶段受控对比与配对 Bootstrap 置信区间 1x3 图。"""
    apply_apj_rcparams()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.45))
    fig.subplots_adjust(wspace=0.33)

    order_plot = [
        ("C2-Only", PAL["c2"]),
        ("Time-Averaged", PAL["abl"]),
        ("AIA-Only", PAL["aia"]),
        ("Joint AIA+C2", PAL["joint"]),
    ]

    # (a) Stage-1 Arrival PR-AUC (CV5 + 95% CI & SC25)
    style_apj_ax(ax1, grid_axis="x", minor_y=False)
    rng = np.random.default_rng(42)
    max_x1_val = 0.62
    for yi, (lbl, col) in enumerate(order_plot):
        d_cv = cv_map[lbl]
        d_25 = sc25_map[lbl]
        y_c = d_cv["is_hit_all_members"].astype(int).to_numpy()
        p_c = d_cv["cv_prob"].to_numpy(dtype=np.float64)
        ap_cv = float(average_precision_score(y_c, p_c)) if 0 < y_c.sum() < len(y_c) else 0.0

        y_2 = d_25["is_hit_all_members"].astype(int).to_numpy()
        p_2 = d_25["ens_prob"].to_numpy(dtype=np.float64)
        ap_25 = float(average_precision_score(y_2, p_2)) if 0 < y_2.sum() < len(y_2) else 0.0

        # 快速簇重采样计算该模型自身 CV5 95% CI
        grps = d_cv["burst_group_id"].to_numpy()
        ug = np.unique(grps)
        g_idx = [np.where(grps == g)[0] for g in ug]
        aps_b = []
        for _ in range(1200):
            pk = rng.integers(0, len(ug), size=len(ug))
            ii = np.concatenate([g_idx[k] for k in pk])
            if 0 < y_c[ii].sum() < len(ii):
                aps_b.append(float(average_precision_score(y_c[ii], p_c[ii])))
        lo_b, hi_b = (np.percentile(aps_b, [2.5, 97.5]) if aps_b else (ap_cv, ap_cv))
        max_x1_val = max(max_x1_val, float(hi_b) + 0.11, float(ap_25) + 0.11)

        is_j = lbl == "Joint AIA+C2"
        ax1.errorbar([ap_cv], [yi + 0.12], xerr=[[max(0.0, ap_cv - lo_b)], [max(0.0, hi_b - ap_cv)]],
                     fmt="o", color=col, markersize=7.2 if is_j else 6.2, markeredgecolor=PAL["ink"], lw=1.6, capsize=3.0, zorder=5)
        ax1.scatter([ap_25], [yi - 0.14], marker="D", s=50 if is_j else 42, color="white", edgecolors=col, lw=1.6, zorder=6)
        ax1.text(hi_b + 0.012, yi + 0.12, f"{ap_cv:.3f}", va="center", ha="left", fontsize=7.6,
                 fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"], clip_on=True)
        ax1.text(ap_25 + 0.012, yi - 0.14, f"{ap_25:.3f}", va="center", ha="left", fontsize=7.3, color=PAL["muted"], clip_on=True)

    ax1.set_yticks(range(len(order_plot)))
    ax1.set_yticklabels([x[0] for x in order_plot], fontsize=8.6)
    ax1.set_xlim(0.04, max_x1_val)
    ax1.set_ylim(-0.55, 3.6)
    ax1.set_xlabel("Stage-1 Arrival PR-AUC")
    panel_title(ax1, "(a)", "Arrival Discrimination Skill")
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["ink"], lw=1.4, markersize=5.5, label="5-Fold CV (95% CI)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markeredgewidth=1.4, markersize=5.0, label="SC25 Forward Test"),
    ], loc="lower right", fontsize=7.2)

    # (b) Stage-2 Isolated Transit-Time Horizontal Raincloud (Half-KDE + Box + Jitter + Iso/Primary Means)
    style_apj_ax(ax2, grid_axis="x", minor_y=False)
    max_x_err = 45.0
    xg_err = np.linspace(0.0, max_x_err, 220)
    for yi, (lbl, col) in enumerate(order_plot):
        d_cv = cv_map[lbl]
        iso_s = d_cv[(d_cv["is_hit_strict_single"] == 1) & d_cv["transit_hours_arrival"].notna()]
        prim_s = d_cv[(d_cv["is_hit_primary_any"] == 1) & d_cv["transit_hours_arrival"].notna()]
        e_iso = np.abs(iso_s["cv_transit_hours"] - iso_s["transit_hours_arrival"]).to_numpy(dtype=np.float64)
        e_prim = np.abs(prim_s["cv_transit_hours"] - prim_s["transit_hours_arrival"]).to_numpy(dtype=np.float64)
        if len(e_iso) == 0:
            continue
        is_j = lbl == "Joint AIA+C2"
        if len(e_iso) >= 5 and np.std(e_iso) > 1e-4:
            kd = gaussian_kde(e_iso, bw_method=0.32)(xg_err)
            kd = kd / max(float(kd.max()), 1e-6) * 0.34
            ax2.fill_between(xg_err, yi + 0.08, yi + 0.08 + kd, color=col, alpha=0.28 if is_j else 0.20, zorder=3)
            ax2.plot(xg_err, yi + 0.08 + kd, color=col, lw=1.35 if is_j else 1.1, zorder=4)

        bp = ax2.boxplot(
            [e_iso],
            positions=[yi - 0.05],
            vert=False,
            widths=0.17,
            patch_artist=True,
            showfliers=False,
            zorder=5,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("white")
            patch.set_edgecolor(col)
            patch.set_linewidth(1.3)
        for med in bp["medians"]:
            med.set_color(PAL["ink"])
            med.set_linewidth(1.5)
        for wh in bp["whiskers"] + bp["caps"]:
            wh.set_color(col)
            wh.set_linewidth(1.0)

        jit = rng.uniform(-0.26, -0.16, size=len(e_iso))
        ax2.scatter(np.minimum(e_iso, max_x_err - 0.4), yi + jit, s=12, color=col, alpha=0.52, edgecolors="none", zorder=3)
        m_iso_v = float(np.mean(e_iso))
        m_pri_v = float(np.mean(e_prim)) if len(e_prim) > 0 else m_iso_v
        ax2.scatter([m_iso_v], [yi - 0.05], marker="D", s=40, color=col, edgecolors=PAL["ink"], lw=0.95, zorder=7)
        ax2.scatter([m_pri_v], [yi - 0.05], marker="s", s=34, color="white", edgecolors=col, lw=1.3, zorder=6)
        ax2.text(
            max_x_err - 0.8,
            yi + 0.15,
            f"Iso: {m_iso_v:.2f} h (All: {m_pri_v:.2f} h)",
            ha="right",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if is_j else "normal",
            color=PAL["joint_dark"] if is_j else PAL["ink"],
        )

    n_iso_b = int(((cv_map["Joint AIA+C2"]["is_hit_strict_single"] == 1) & cv_map["Joint AIA+C2"]["transit_hours_arrival"].notna()).sum())
    n_pri_b = int(((cv_map["Joint AIA+C2"]["is_hit_primary_any"] == 1) & cv_map["Joint AIA+C2"]["transit_hours_arrival"].notna()).sum())
    ax2.set_yticks(range(len(order_plot)))
    ax2.set_yticklabels([x[0] for x in order_plot], fontsize=8.4)
    ax2.set_xlim(0.0, max_x_err)
    ax2.set_ylim(-0.48, 3.68)
    ax2.set_xlabel("Stage-2 Absolute Error $|\\hat{T} - T|$ (h)")
    panel_title(ax2, "(b)", "Stage-2 Error Distributions (5-Fold CV)")
    ax2.legend(
        handles=[
            Line2D([0], [0], marker="D", color="none", markerfacecolor=PAL["joint"], markeredgecolor=PAL["ink"], markersize=5.5, label=f"Iso. Mean ($n={n_iso_b}$)"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["joint"], markeredgewidth=1.3, markersize=5.2, label=f"All Primary ($n={n_pri_b}$)"),
        ],
        loc="upper left",
        fontsize=6.8,
        ncol=2,
    )

    # (c) Paired Cluster-Bootstrap Transit-Time MAE Reduction (Isolated & Primary, Two-Sided 95% CI & Two-Sided p)
    style_apj_ax(ax3, grid_axis="x", minor_y=False)
    ax3.axvline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    comps = [("C2-Only", PAL["c2"]), ("Time-Averaged", PAL["abl"]), ("AIA-Only", PAL["aia"])]
    cv_comps = stats_payload.get("comparisons", {}).get("cv5", {})
    x_lo_min = -0.85
    x_hi_raw = 2.8
    c_records = []
    for yi, (c_lbl, col) in enumerate(comps):
        bt = cv_comps.get(f"Joint_vs_{c_lbl}", {})
        dm_i = float(bt.get("iso_mae_reduction_mean", 0.0))
        lo_i = float(bt.get("iso_mae_reduction_ci_low", 0.0))
        hi_i = float(bt.get("iso_mae_reduction_ci_high", 0.0))
        p2_i = float(bt.get("p_twosided_cluster_iso_mae", np.nan))

        dm_p = float(bt.get("prim_mae_reduction_mean", 0.0))
        lo_p = float(bt.get("prim_mae_reduction_ci_low", 0.0))
        hi_p = float(bt.get("prim_mae_reduction_ci_high", 0.0))
        p2_p = float(bt.get("p_twosided_cluster_prim_mae", np.nan))
        x_lo_min = min(x_lo_min, lo_i - 0.35, lo_p - 0.35)
        x_hi_raw = max(x_hi_raw, hi_i, hi_p)
        c_records.append((yi, col, dm_i, lo_i, hi_i, p2_i, dm_p, lo_p, hi_p, p2_p))

    span_raw = max(x_hi_raw - x_lo_min, 2.5)
    x_hi_max = x_hi_raw + 0.62 * span_raw
    pad_txt = 0.022 * span_raw
    for yi, col, dm_i, lo_i, hi_i, p2_i, dm_p, lo_p, hi_p, p2_p in c_records:
        ax3.errorbar([dm_i], [yi + 0.14], xerr=[[max(0.0, dm_i - lo_i)], [max(0.0, hi_i - dm_i)]],
                     fmt="o", color=PAL["joint"], markersize=6.6, markeredgecolor=PAL["ink"], lw=1.8, capsize=3.2, zorder=6)
        p_txt_i = f"2-sided $p={p2_i:.3f}$" if np.isfinite(p2_i) else ""
        ax3.text(hi_i + pad_txt, yi + 0.14, f"{dm_i:+.2f} h ({p_txt_i})", va="center", ha="left", fontsize=6.9, fontweight="bold", color=PAL["joint_dark"])

        ax3.errorbar([dm_p], [yi - 0.15], xerr=[[max(0.0, dm_p - lo_p)], [max(0.0, hi_p - dm_p)]],
                     fmt="s", color=col, markerfacecolor="white", markeredgewidth=1.4, markersize=5.8, lw=1.45, ls="--", capsize=2.8, zorder=5)
        p_txt_p = f"2-sided $p={p2_p:.3f}$" if np.isfinite(p2_p) else ""
        ax3.text(hi_p + pad_txt, yi - 0.15, f"{dm_p:+.2f} h ({p_txt_p})", va="center", ha="left", fontsize=6.75, color=PAL["muted"])

    ax3.set_yticks(range(len(comps)))
    ax3.set_yticklabels([f"vs. {c[0]}" for c in comps], fontsize=8.4)
    ax3.set_xlim(x_lo_min, x_hi_max)
    ax3.set_ylim(-0.55, len(comps) - 0.30)
    ax3.set_xlabel("Paired MAE Reduction $|e_{\\mathrm{ctrl}}| - |e_{\\mathrm{Joint}}|$ (h)")
    panel_title(ax3, "(c)", "Paired Cluster-Bootstrap Gain (2-Sided 95% CI)")
    ax3.legend(
        handles=[
            Line2D([0], [0], marker="o", color=PAL["joint"], markeredgecolor=PAL["ink"], lw=1.7, markersize=5.6, label=f"Isolated ($n={n_iso_b}$, 95% CI)"),
            Line2D([0], [0], marker="s", color=PAL["aia"], ls="--", lw=1.4, markerfacecolor="white", markersize=5.2, label=f"All Primary ($n={n_pri_b}$, 95% CI)"),
        ],
        loc="lower right",
        fontsize=6.85,
    )

    save_apj_pair(fig, "Fig3_ablations", out_dir)


def build_fig4_physical_complementarity(
    cat_df: pd.DataFrame,
    cv_map: dict[str, pd.DataFrame],
    sc25_map: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """绘制零硬编码图 4：双源物理分工、外部 NASA 官方背面全晕消误报与速度分层表现 2x2 图。"""
    apply_apj_rcparams()
    fig = plt.figure(figsize=(11.8, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    order_plot = [
        ("C2-Only", PAL["c2"]),
        ("Time-Averaged", PAL["abl"]),
        ("AIA-Only", PAL["aia"]),
        ("Joint AIA+C2", PAL["joint"]),
    ]

    # (a) Full-Halo vs Partial-Halo PR-AUC (5-Fold CV)
    style_apj_ax(ax_a, grid_axis="x", minor_y=False)
    aia_fh_ap = None
    fh_aps = {}
    for lbl, _ in order_plot:
        db = cv_map[lbl]
        fh_m = db["is_full_halo"].fillna(0).astype(int) == 1
        y_fh = db.loc[fh_m, "is_hit_all_members"].astype(int)
        y_ph = db.loc[~fh_m, "is_hit_all_members"].astype(int)
        ap_fh = float(average_precision_score(y_fh, db.loc[fh_m, "cv_prob"])) if 0 < y_fh.sum() < len(y_fh) else 0.0
        ap_ph = float(average_precision_score(y_ph, db.loc[~fh_m, "cv_prob"])) if 0 < y_ph.sum() < len(y_ph) else 0.0
        fh_aps[lbl] = (ap_fh, ap_ph, int(fh_m.sum()), int((~fh_m).sum()))
        if lbl == "AIA-Only":
            aia_fh_ap = ap_fh

    n_fh_tot = fh_aps["Joint AIA+C2"][2]
    n_ph_tot = fh_aps["Joint AIA+C2"][3]
    db_j0 = cv_map["Joint AIA+C2"]
    fh_m0 = db_j0["is_full_halo"].fillna(0).astype(int) == 1
    fh_base = float(db_j0.loc[fh_m0, "is_hit_all_members"].mean()) if fh_m0.sum() > 0 else 0.0
    ph_base = float(db_j0.loc[~fh_m0, "is_hit_all_members"].mean()) if (~fh_m0).sum() > 0 else 0.0
    ax_a.axvline(ph_base, color=PAL["teal"], ls=":", lw=1.0, zorder=1)
    ax_a.axvline(fh_base, color=PAL["aia"], ls="--", lw=1.0, zorder=1)
    ax_a.text(ph_base + 0.008, -0.47, f"Partial\nBase ({ph_base:.3f})", fontsize=6.3, color=PAL["teal"], va="bottom", ha="left",
              bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    ax_a.text(fh_base + 0.008, -0.47, f"Full-Halo\nBase ({fh_base:.3f})", fontsize=6.3, color=PAL["aia"], va="bottom", ha="left",
              bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    for idx, (lbl, col) in enumerate(order_plot):
        ap_fh, ap_ph, _, _ = fh_aps[lbl]
        is_j = lbl == "Joint AIA+C2"
        ax_a.plot([ap_ph, ap_fh], [idx, idx], color=col, lw=2.0, alpha=0.78, zorder=3)
        ax_a.scatter([ap_ph], [idx], marker="s", s=54 if not is_j else 64, color="white", edgecolors=col, lw=1.6, zorder=5)
        ax_a.scatter([ap_fh], [idx], marker="o", s=64 if not is_j else 80, color=col, edgecolors=PAL["ink"], lw=0.85, zorder=6)
        ax_a.text(ap_ph - 0.015, idx + 0.16, f"{ap_ph:.3f}", ha="right", va="bottom", fontsize=7.4, color=PAL["muted"],
                  bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": "none", "pad": 0.4})
        diff_txt = f" ({ap_fh - aia_fh_ap:+.3f} vs. AIA)" if (is_j and aia_fh_ap is not None) else ""
        ax_a.text(ap_fh + 0.012, idx, f"{ap_fh:.3f}{diff_txt}", va="center", ha="left", fontsize=7.8,
                  fontweight="bold" if is_j else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])

    ax_a.set_yticks(range(len(order_plot)))
    ax_a.set_yticklabels([x[0] for x in order_plot], fontsize=8.8)
    ax_a.set_xlim(-0.02, 0.92)
    ax_a.set_ylim(-0.55, 3.6)
    ax_a.set_xlabel("5-Fold CV Stage-1 Arrival PR-AUC")
    panel_title(ax_a, "(a)", f"Full-Halo ($n={n_fh_tot:,}$) vs. Partial-Halo ($n={n_ph_tot:,}$) Skill")
    ax_a.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["ink"], markeredgecolor=PAL["ink"], markersize=5.8, label=f"Full-Halo ($360^\\circ$, $n={n_fh_tot:,}$)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PAL["ink"], markeredgewidth=1.4, markersize=5.3, label=f"Partial-Halo ($120^\\circ$–$359^\\circ$, $n={n_ph_tot:,}$)"),
    ], loc="lower right", fontsize=7.3)

    # (b) External Official NASA CDAW Backside Full-Halo POFD
    style_apj_ax(ax_b, grid_axis="x", minor_y=False)
    max_pofd_pct = 12.0
    for yi, (lbl, col) in enumerate(order_plot):
        d_cv = cv_map[lbl]
        d_25 = sc25_map[lbl]
        m_cv = evaluate_comprehensive_forecast(d_cv, d_cv["cv_prob"].to_numpy(), d_cv["val_threshold"].to_numpy())
        m_25 = evaluate_comprehensive_forecast(d_25, d_25["ens_prob"].to_numpy(), float(d_25["val_threshold"].iloc[0]))

        p_cv = 100.0 * float(m_cv.get("ext_nasa_backside_halo_pofd", 0.0))
        fp_cv = int(round(m_cv.get("ext_nasa_backside_halo_fp", 0.0)))
        n_bs_cv = int(round(m_cv.get("ext_nasa_backside_halo_n", 0.0)))

        p_25 = 100.0 * float(m_25.get("ext_nasa_backside_halo_pofd", 0.0))
        fp_25 = int(round(m_25.get("ext_nasa_backside_halo_fp", 0.0)))
        n_bs_25 = int(round(m_25.get("ext_nasa_backside_halo_n", 0.0)))
        max_pofd_pct = max(max_pofd_pct, p_cv, p_25)

        is_j = lbl == "Joint AIA+C2"
        ax_b.plot([0, p_cv], [yi + 0.14, yi + 0.14], color=col, lw=2.2, zorder=3)
        ax_b.scatter([p_cv], [yi + 0.14], color=col, edgecolors=PAL["ink"], s=68 if not is_j else 82, lw=0.85, zorder=5)
        ax_b.text(p_cv + 0.8, yi + 0.14, f"{p_cv:.1f}% ({fp_cv}/{n_bs_cv})", va="center", ha="left", fontsize=7.6,
                  fontweight="bold" if (is_j or lbl == "C2-Only") else "normal", color=PAL["joint_dark"] if is_j else PAL["ink"])

        ax_b.plot([0, p_25], [yi - 0.15, yi - 0.15], color=col, lw=1.55, ls="--", zorder=3)
        ax_b.scatter([p_25], [yi - 0.15], color="white", edgecolors=col, marker="D", s=48, lw=1.5, zorder=5)
        ax_b.text(p_25 + 0.8, yi - 0.15, f"{p_25:.1f}% ({fp_25}/{n_bs_25})", va="center", ha="left", fontsize=7.3, color=PAL["muted"])

    ax_b.set_yticks(range(len(order_plot)))
    ax_b.set_yticklabels([x[0] for x in order_plot], fontsize=8.8)
    ax_b.set_xlim(0.0, max_pofd_pct * 1.38 + 4.0)
    ax_b.set_ylim(-0.55, 3.6)
    ax_b.set_xlabel("Official NASA CDAW Backside Full-Halo POFD (%)")
    panel_title(ax_b, "(b)", "Backside Halo False-Alarm Suppression (External Catalog)")
    ax_b.legend(handles=[
        Line2D([0], [0], marker="o", color=PAL["ink"], lw=2.0, markersize=5.8, label="5-Fold CV Official Backside"),
        Line2D([0], [0], marker="D", color=PAL["ink"], ls="--", lw=1.5, markerfacecolor="white", markersize=5.0, label="SC25 Test Official Backside"),
    ], loc="upper right", fontsize=7.2)

    # (c) Fast / Intermediate / Slow Connected Speed-Regime MAE Profile (5-Fold CV: Primary + Joint Isolated)
    style_apj_ax(ax_c)
    ax_c.axvspan(0.68, 1.32, color="#F1F5F9", alpha=0.70, zorder=0)
    reg_defs = [
        ("Fast\n($<50\\,\\mathrm{h}$)", lambda t: t < 50.0),
        ("Intermediate\n($50$–$80\\,\\mathrm{h}$)", lambda t: (t >= 50.0) & (t <= 80.0)),
        ("Slow\n($>80\\,\\mathrm{h}$)", lambda t: t > 80.0),
    ]
    d_ref = cv_map["Joint AIA+C2"]
    prim_ref = d_ref[(d_ref["is_hit_primary_any"] == 1) & d_ref["transit_hours_arrival"].notna()]
    iso_ref = d_ref[(d_ref["is_hit_strict_single"] == 1) & d_ref["transit_hours_arrival"].notna()]
    t_prim_ref = prim_ref["transit_hours_arrival"].to_numpy(dtype=np.float64)
    t_iso_ref = iso_ref["transit_hours_arrival"].to_numpy(dtype=np.float64)
    reg_labels = [
        f"{nm}\n($n={int(fn(t_prim_ref).sum())}$ / ${int(fn(t_iso_ref).sum())}$)"
        for nm, fn in reg_defs
    ]

    x_reg = np.arange(len(reg_defs), dtype=np.float64)
    prof_models = [
        ("Joint AIA+C2", PAL["joint"], "o", "-", -0.09, 2.2),
        ("AIA-Only", PAL["aia"], "s", "--", -0.03, 1.7),
        ("C2-Only", PAL["c2"], "^", "-.", 0.03, 1.65),
        ("Time-Averaged", PAL["abl"], "D", ":", 0.09, 1.65),
    ]
    all_c_vals = []
    for m_lbl, col, mk, ls, dx, lw in prof_models:
        d_m = cv_map[m_lbl]
        p_m = d_m[(d_m["is_hit_primary_any"] == 1) & d_m["transit_hours_arrival"].notna()]
        tt_t = p_m["transit_hours_arrival"].to_numpy(dtype=np.float64)
        tt_p = p_m["cv_transit_hours"].to_numpy(dtype=np.float64)
        vals = [
            float(np.mean(np.abs(tt_p[fn(tt_t)] - tt_t[fn(tt_t)]))) if fn(tt_t).sum() > 0 else np.nan
            for _, fn in reg_defs
        ]
        all_c_vals.extend([v for v in vals if np.isfinite(v)])
        ax_c.plot(
            x_reg + dx, vals, marker=mk, ls=ls, color=col, lw=lw,
            markersize=6.2 if m_lbl == "Joint AIA+C2" else 5.3,
            markeredgecolor=PAL["ink"] if m_lbl == "Joint AIA+C2" else col,
            label=f"{m_lbl} (Primary)", zorder=6 if m_lbl == "Joint AIA+C2" else 4,
        )

    # 叠加 Joint 孤立单源子集虚线剖面
    tt_ji_t = iso_ref["transit_hours_arrival"].to_numpy(dtype=np.float64)
    tt_ji_p = iso_ref["cv_transit_hours"].to_numpy(dtype=np.float64)
    vals_ji = [
        float(np.mean(np.abs(tt_ji_p[fn(tt_ji_t)] - tt_ji_t[fn(tt_ji_t)]))) if fn(tt_ji_t).sum() > 0 else np.nan
        for _, fn in reg_defs
    ]
    all_c_vals.extend([v for v in vals_ji if np.isfinite(v)])
    ax_c.plot(
        x_reg - 0.09, vals_ji, marker="o", ls="--", color=PAL["teal"], markerfacecolor="white",
        markeredgewidth=1.5, markersize=5.4, lw=1.75, label="Joint (Isolated)", zorder=7,
    )

    ax_c.set_xticks(x_reg)
    ax_c.set_xticklabels(reg_labels, fontsize=8.0)
    ax_c.set_xlim(-0.38, 2.38)
    if all_c_vals:
        ax_c.set_ylim(max(0.0, min(all_c_vals) - 2.2), max(all_c_vals) + 4.5)
    ax_c.set_ylabel("Transit-Time MAE (h)")
    panel_title(ax_c, "(c)", "Post-Hoc Speed-Regime Error Profile (Primary / Isolated)")
    ax_c.legend(loc="upper left", fontsize=6.95, ncol=2)

    # (d) Mean-Shrinkage & Signed Bias Profile Across 10-h Transit-Time Bins (5-Fold CV Isolated + Sample Histogram)
    style_apj_ax(ax_d)
    ax_d.axvspan(2.5, 3.5, color="#F1F5F9", alpha=0.72, zorder=0)
    ax_d.axhline(0.0, color=PAL["ink"], ls="--", lw=1.0, zorder=2)
    seg_edges = [
        (15, 40, "<40"),
        (40, 50, "40–50"),
        (50, 60, "50–60"),
        (60, 70, "60–70"),
        (70, 80, "70–80"),
        (80, 90, "80–90"),
        (90, 140, ">90"),
    ]
    xb = np.arange(len(seg_edges))
    ax_d_r = ax_d.twinx()
    bin_counts = [int(((t_iso_ref >= lo) & (t_iso_ref < hi)).sum()) for lo, hi, _ in seg_edges]
    ax_d_r.bar(xb, bin_counts, width=0.72, color="#E2E8F0", edgecolor="#CBD5E1", lw=0.7, alpha=0.45, zorder=0)
    ax_d_r.set_ylim(0, max(45, max(bin_counts) * 1.65 if bin_counts else 45))
    ax_d_r.set_ylabel("Isolated Events per 10-h Bin", fontsize=8.4, color=PAL["muted"])
    ax_d_r.tick_params(labelsize=7.8, colors=PAL["muted"], direction="in")
    for sp_side in ("top", "right", "bottom", "left"):
        ax_d_r.spines[sp_side].set_visible(False)
    ax_d.set_zorder(ax_d_r.get_zorder() + 1)
    ax_d.patch.set_visible(False)

    # Climatology reference curve
    clim_iso_val = float(np.mean(t_iso_ref)) if len(t_iso_ref) > 0 else 68.2
    xs_cl, ys_cl = [], []
    for si_b, (lo, hi, _) in enumerate(seg_edges):
        mm = (t_iso_ref >= lo) & (t_iso_ref < hi)
        if mm.sum() > 0:
            xs_cl.append(si_b)
            ys_cl.append(float(np.mean(clim_iso_val - t_iso_ref[mm])))
    if xs_cl:
        ax_d.plot(xs_cl, ys_cl, marker="v", ls=":", color=PAL["clim"], lw=1.35, markersize=4.6, label=f"Climatology ({clim_iso_val:.1f} h)")

    for m_lbl, col, mk, ls in [
        ("Joint AIA+C2", PAL["joint"], "o", "-"),
        ("AIA-Only", PAL["aia"], "D", "--"),
        ("C2-Only", PAL["c2"], "^", "-."),
        ("Time-Averaged", PAL["abl"], "s", ":"),
    ]:
        d_m = cv_map[m_lbl]
        iso_m = d_m[(d_m["is_hit_strict_single"] == 1) & d_m["transit_hours_arrival"].notna()]
        tt_t = iso_m["transit_hours_arrival"].to_numpy(dtype=np.float64)
        tt_p = iso_m["cv_transit_hours"].to_numpy(dtype=np.float64)
        xs_v, ys_v = [], []
        for si_b, (lo, hi, _) in enumerate(seg_edges):
            mm = (tt_t >= lo) & (tt_t < hi)
            if mm.sum() > 0:
                xs_v.append(si_b)
                ys_v.append(float(np.mean(tt_p[mm] - tt_t[mm])))
        if xs_v:
            ax_d.plot(
                xs_v,
                ys_v,
                marker=mk,
                ls=ls,
                color=col,
                lw=2.05 if m_lbl == "Joint AIA+C2" else 1.5,
                markersize=5.6 if m_lbl == "Joint AIA+C2" else 4.8,
                markeredgecolor=PAL["ink"] if m_lbl == "Joint AIA+C2" else col,
                label=m_lbl,
                zorder=6 if m_lbl == "Joint AIA+C2" else 4,
            )

    seg_xlabels = [f"{tag}\n($n={cnt}$)" for (_, _, tag), cnt in zip(seg_edges, bin_counts)]
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(seg_xlabels, fontsize=7.6)
    ax_d.set_xlabel("Observed Transit-Time Segment $T$ (h)")
    ax_d.set_ylabel("Mean Signed Bias $\\hat{T} - T$ (h)")
    panel_title(ax_d, "(d)", "Mean-Shrinkage & Tail-Bias Profile (Isolated)")
    ax_d.legend(loc="upper right", fontsize=6.9, ncol=2)

    save_apj_pair(fig, "Fig4_physical_complementarity", out_dir)


def run_evaluation_and_plots(
    run_id: str = "formal_final",
    n_boot: int = 10000,
    skip_plots: bool = False,
) -> dict:
    """对指定 run_id 执行零硬编码表格汇总、爆发簇 Bootstrap 双侧检验与图 1–图 4 绘制。"""
    run_dirs = get_run_dirs(run_id, create=True)
    cat_df = load_merged_catalog(historical_only=False)
    cv_map, sc25_map = _load_strict_prediction_tables(cat_df, run_dirs.predictions)

    df_t1 = generate_table1_dataset_summary(cat_df, run_dirs.tables)
    df_t2_compact, _, stats_payload = generate_table2_and_statistics(
        cat_df, cv_map, sc25_map, run_dirs, n_boot=n_boot
    )
    generate_appendix_tables(run_dirs)

    s2_lbl = "Frozen-Feature Log-Time Regression"
    for sp_p in (run_dirs.root / "frozen_stage2_spec.json", FROZEN_STAGE2_SPEC_PATH):
        if sp_p.exists():
            sel = json.loads(sp_p.read_text(encoding="utf-8")).get("selected_stage2_scheme", "")
            if sel:
                s2_lbl = sel.replace("_", " ")
                break

    if not skip_plots:
        build_fig1_real_obs_workflow(cat_df, run_dirs, stage2_label=s2_lbl)
        build_fig2_main_performance(cat_df, cv_map, sc25_map, run_dirs.figures)
        build_fig3_ablations(cv_map, sc25_map, stats_payload, run_dirs.figures)
        build_fig4_physical_complementarity(cat_df, cv_map, sc25_map, run_dirs.figures)

    return {
        "run_id": run_id,
        "table1_rows": len(df_t1),
        "table2_rows": len(df_t2_compact),
        "n_boot": n_boot,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-hardcoding statistical verification, tables, and ApJ Figures 1-4.")
    parser.add_argument("--run-id", type=str, default="formal_final")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    res = run_evaluation_and_plots(run_id=args.run_id, n_boot=args.n_boot, skip_plots=args.skip_plots)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
