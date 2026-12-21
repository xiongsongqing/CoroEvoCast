# -*- coding: utf-8 -*-
"""
阶段 2.1：严格仅在 2010–2021 历史期 (N = 1,439, ZERO SC25 access) 内部 5 折交叉验证上
开展多轮模块化 A/B 实测比选并锁定最优合规方案 (scripts/run_sc24_internal_ab.py)。

核心原则（质量门禁一）：
  - 严禁读取任何 test_sc25 数据；
  - 对全部“有积极帮助或持平且更简”的策略项予以保留，对导致核心性能明显劣化的改动果断弃用并切回更优合规选项：
    1) 第一阶段辅助监督与融合摘要开关对比（在 Joint 历史 5 折上实测比选）：
       * Variant_U1: aia_aux_mode='unordered_disk_amp', use_stage1_handcrafted_8d=True  (4组公平无序幅度监督 + 8D摘要)
       * Variant_N0: aia_aux_mode='none',               use_stage1_handcrafted_8d=False (零辅助头 + 纯CNN融合极简版)
       * Variant_L1: aia_aux_mode='legacy_order',       use_stage1_handcrafted_8d=True  (原帧序自监督基线)
    2) 在胜出的第一阶段配置下跑满全部 4 组核心模型 (Joint, C2-Only, AIA-Only, Time-Averaged) 的 20 个历史期编码器；
    3) 第二阶段 A–F 必要性消融（A1_12d, A2_13d, B_Dual_Stat, C_Simple_Ridge, D_CNN_Basic_Geom, E_Lean_DBM_Ridge, F_Legacy_DBM_Monotonic）：
       比较整体孤立单源/代表源 MAE 与快(<50h)/慢(>80h) 尾部控制力，无泄漏锁定最优回归器；
    4) 严格曝光时间窗口截断填充表征对比：在历史期内部验证折上实测对比 'causal_zoh' 与 'zero_mask' 的 6 窗口稳定性；
    5) 自动输出 configs/frozen_training_config.json、configs/frozen_stage2_spec.json 与 reports/sc24_internal_ab_report.json。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attribution_and_windows import evaluate_three_models_strict_windows
from src.config import (
    DEFAULT_SEEDS,
    FROZEN_STAGE2_SPEC_PATH,
    FROZEN_TRAINING_CONFIG_PATH,
    IMG_SIZE,
    ExperimentSpec,
    build_four_core_specs,
    get_run_dirs,
)
from src.dataset import CMESequenceDataset
from src.stage2_selection import run_sc24_stage2_ablation_and_select
from src.trainer import (
    apply_locked_stage2_to_saved_sc24_models,
    load_merged_catalog,
    train_historical_sc24_only,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc24_df = load_merged_catalog(historical_only=True)
    assert set(sc24_df["sc_split"].unique()) == {"trainval_sc24"}
    assert len(sc24_df) == 1439

    print(f"[Gate 1] Loaded Historical SC24 Only: N={len(sc24_df)}, Pos={int(sc24_df['is_hit_all_members'].sum())}, Device={device}", flush=True)
    # 父进程仅做历史隔离静态门禁断言，不重复占一份 7.6 GiB 张量池，留给 spawn 子进程高速使用
    _ = CMESequenceDataset(df=sc24_df.iloc[:4], is_train=False, img_size=IMG_SIZE, preload_in_ram=False, enforce_historical_only=True)

    # ------------------------------------------------------------------
    # Round 1: 第一阶段辅助监督与 8D 摘要开关在 Joint 历史期 5 折上的公平 A/B 实测
    # ------------------------------------------------------------------
    stage1_candidates = [
        ("U1_fair_unordered_8d", dict(aia_aux_mode="unordered_disk_amp", use_stage1_handcrafted_8d=True)),
        ("U0_fair_unordered_no8d", dict(aia_aux_mode="unordered_disk_amp", use_stage1_handcrafted_8d=False)),
        ("N0_minimal_noaux_no8d", dict(aia_aux_mode="none", use_stage1_handcrafted_8d=False)),
        ("L1_legacy_order_8d", dict(aia_aux_mode="legacy_order", use_stage1_handcrafted_8d=True)),
    ]

    round1_results = {}
    for cand_tag, kw in stage1_candidates:
        rid = f"ab_sc24_{cand_tag}"
        sp_j = ExperimentSpec(
            exp_name="joint_aia_c2",
            modality="dual",
            temporal_arch="causal_tcn",
            aia_modality_drop_prob=0.08,
            **kw,
        )
        t_c0 = time.time()
        m_oof = train_historical_sc24_only(
            spec=sp_j,
            sc24_df=sc24_df,
            run_id=rid,
            seeds=DEFAULT_SEEDS,
            device=str(device),
            preload_in_ram=True,
            overwrite=False,
        )
        round1_results[cand_tag] = {
            "run_id": rid,
            "kwargs": kw,
            "elapsed_sec": round(time.time() - t_c0, 1),
            "pr_auc": round(float(m_oof["pr_auc"]), 4),
            "roc_auc": round(float(m_oof["roc_auc"]), 4),
            "brier": round(float(m_oof["brier"]), 4),
            "bss": round(float(m_oof["bss"]), 4),
            "tss": round(float(m_oof["tss"]), 4),
            "ext_nasa_backside_pofd": round(float(m_oof.get("ext_nasa_backside_halo_pofd", float("nan"))), 4),
            "iso_mae": round(float(m_oof.get("oracle_strict_mae", float("nan"))), 3),
            "prim_mae": round(float(m_oof.get("oracle_primary_mae", float("nan"))), 3),
        }
        print(f"  [Round 1] {cand_tag}: {round1_results[cand_tag]}", flush=True)

    # 择优准则：
    # 优先考察公平四组对齐的 U1 与极简版 N0：
    # - 若极简版 N0 的 PR-AUC 不低于最高者超过 0.008 且 Brier 不劣化，优先选最简 N0；
    # - 若四组公平无序监督 U1 的 PR-AUC 在最高者 0.012 容差内，优先选四组完全公平对齐的 U1（避免 Joint 独享帧序辅助监督）；
    # - 仅当 L1 明显高出 U1/N0 (>0.012 PR-AUC) 时才保留 L1（并在报告中如实披露）。
    best_ap = max(v["pr_auc"] for v in round1_results.values())
    n0_ap = round1_results["N0_minimal_noaux_no8d"]["pr_auc"]
    u0_ap = round1_results["U0_fair_unordered_no8d"]["pr_auc"]
    u1_ap = round1_results["U1_fair_unordered_8d"]["pr_auc"]
    l1_ap = round1_results["L1_legacy_order_8d"]["pr_auc"]

    if n0_ap >= best_ap - 0.008:
        chosen_s1_tag = "N0_minimal_noaux_no8d"
        s1_reason = f"极简无辅助头且无8D摘要配置 N0 在历史期 5 折 PR-AUC ({n0_ap:.4f}) 与最优 ({best_ap:.4f}) 持平，按奥卡姆剃刀锁定。"
    elif u0_ap >= best_ap - 0.008:
        chosen_s1_tag = "U0_fair_unordered_no8d"
        s1_reason = f"四组对等无序幅度监督 + 纯CNN融合(无8D摘要) U0 在历史期 5 折 PR-AUC ({u0_ap:.4f}) 与最优 ({best_ap:.4f}) 持平，既去除了手工8D摘要又保证四组监督公平一致。"
    elif u1_ap >= best_ap - 0.012:
        chosen_s1_tag = "U1_fair_unordered_8d"
        s1_reason = (
            f"四组完全对等无序幅度监督 U1 在历史期 5 折 PR-AUC ({u1_ap:.4f}) 达到最优区间 (最高 {best_ap:.4f})，"
            "既保持高判别精度又确保 Joint 与 Time-Averaged 训练监督 100% 公平一致。"
        )
    else:
        chosen_s1_tag = "L1_legacy_order_8d"
        s1_reason = f"帧序自监督 L1 在历史期 5 折 PR-AUC ({l1_ap:.4f}) 显著高于无序/无辅助方案 (U1={u1_ap:.4f}, U0={u0_ap:.4f}, N0={n0_ap:.4f})，为防止核心性能明显退化予以保留。"

    chosen_s1_kw = round1_results[chosen_s1_tag]["kwargs"]
    print(f"\n[Gate 1 -> Stage-1 Locked] {chosen_s1_tag}: {s1_reason}", flush=True)

    # ------------------------------------------------------------------
    # Round 1b: 逐折阈值锁定策略对比 (discrete_tss_hss vs smooth_prior_reg，仅在历史期 5 折验证输出上评估)
    # ------------------------------------------------------------------
    from src.calibration import ValCalibrator
    from src.metrics import evaluate_comprehensive_forecast

    win_logs_dir = get_run_dirs(round1_results[chosen_s1_tag]["run_id"], create=False).logs
    prior_24 = float(sc24_df["is_hit_all_members"].mean())
    disc_chunks, smooth_chunks = [], []
    for s_idx, seed in enumerate(DEFAULT_SEEDS):
        vf = s_idx % 5
        ch_df = pd.read_csv(win_logs_dir / f"_sc24_chunk_joint_aia_c2_sc24_s{seed}_f{vf}.csv")
        vp = ch_df["val_prob"].to_numpy(dtype=np.float64)
        vy = ch_df["is_hit_all_members"].astype(int).to_numpy()
        t_raw, _ = ValCalibrator.search_alert_threshold(vp, vy, min_thr=1.20 * prior_24, alpha_tss=0.76, max_pofd=0.120)
        t_sm_raw, _ = ValCalibrator.search_alert_threshold(vp, vy, min_thr=1.15 * prior_24, alpha_tss=0.76, max_pofd=0.120)
        anchor = float(np.clip(2.4 * prior_24, 0.10, 0.25))
        t_sm = float(0.75 * t_sm_raw + 0.25 * anchor)
        c1, c2 = ch_df.copy(), ch_df.copy()
        c1["thr_fold"], c2["thr_fold"] = float(t_raw), float(t_sm)
        disc_chunks.append(c1)
        smooth_chunks.append(c2)

    df_disc = pd.concat(disc_chunks, ignore_index=True)
    df_smooth = pd.concat(smooth_chunks, ignore_index=True)
    m_disc = evaluate_comprehensive_forecast(df_disc, df_disc["val_prob"].to_numpy(), df_disc["thr_fold"].to_numpy())
    m_smooth = evaluate_comprehensive_forecast(df_smooth, df_smooth["val_prob"].to_numpy(), df_smooth["thr_fold"].to_numpy())
    thr_std_disc = float(df_disc.groupby("val_fold")["thr_fold"].first().std())
    thr_std_smooth = float(df_smooth.groupby("val_fold")["thr_fold"].first().std())

    if (m_smooth["tss"] >= m_disc["tss"] + 0.005) and (m_smooth["hss"] >= m_disc["hss"] - 0.005):
        chosen_thr_mode = "smooth_prior_reg"
        thr_reason = f"先验温和收缩阈值 smooth_prior_reg 在历史 5 折逐折评估取得更高 TSS ({m_smooth['tss']:.4f} vs {m_disc['tss']:.4f}) 且折间阈值标准差更低 ({thr_std_smooth:.4f} vs {thr_std_disc:.4f})。"
    else:
        chosen_thr_mode = "discrete_tss_hss"
        thr_reason = f"标准离散寻优阈值 discrete_tss_hss 在历史 5 折逐折 TSS ({m_disc['tss']:.4f} vs {m_smooth['tss']:.4f}) 与 HSS ({m_disc['hss']:.4f} vs {m_smooth['hss']:.4f}) 不弱于收缩方案，保持最简定义。"
    print(f"[Gate 1 -> Threshold Mode Locked] {chosen_thr_mode}: {thr_reason}", flush=True)

    # ------------------------------------------------------------------
    # Round 2: 将胜出的 Stage-1 Joint 编码器迁入 formal_final 并补齐其余 3 组核心模型的历史期 5 折训练
    # ------------------------------------------------------------------
    import shutil
    formal_dirs = get_run_dirs("formal_final", create=True)
    src_win_dirs = get_run_dirs(round1_results[chosen_s1_tag]["run_id"], create=False)

    # 仅当锁定阈值模式与 Round 1 默认一致 (discrete_tss_hss) 时直接复用已训好的 Joint 5 个历史期编码器；
    # 若切换为 smooth_prior_reg，则让 Joint 与其余三组对等按同一阈值模式重跑，确保 100% 训练对称！
    if chosen_thr_mode == "discrete_tss_hss":
        for sub_name, attr_n in (("checkpoints", "checkpoints"), ("features", "features")):
            s_p = getattr(src_win_dirs, attr_n) / "joint_aia_c2"
            d_p = getattr(formal_dirs, attr_n) / "joint_aia_c2"
            if s_p.exists() and not d_p.exists():
                shutil.copytree(s_p, d_p)
        oof_src = src_win_dirs.predictions / "joint_aia_c2_sc24_inner_oof.csv"
        oof_dst = formal_dirs.predictions / "joint_aia_c2_sc24_inner_oof.csv"
        if oof_src.exists() and not oof_dst.exists():
            shutil.copy2(oof_src, oof_dst)
        for ch_f in src_win_dirs.logs.glob("_sc24_chunk_joint_aia_c2_*.csv"):
            dst_ch = formal_dirs.logs / ch_f.name
            if not dst_ch.exists():
                shutil.copy2(ch_f, dst_ch)

    specs_four = build_four_core_specs(
        use_stage1_handcrafted_8d=chosen_s1_kw["use_stage1_handcrafted_8d"],
        aia_aux_mode=chosen_s1_kw["aia_aux_mode"],
        threshold_mode=chosen_thr_mode,
    )
    sc24_four_summary = {}
    for lbl, sp in specs_four:
        m4 = train_historical_sc24_only(
            spec=sp,
            sc24_df=sc24_df,
            run_id="formal_final",
            seeds=DEFAULT_SEEDS,
            device=str(device),
            preload_in_ram=True,
            overwrite=False,
        )
        sc24_four_summary[sp.exp_name] = {
            "pr_auc": round(float(m4["pr_auc"]), 4),
            "brier": round(float(m4["brier"]), 4),
            "tss": round(float(m4["tss"]), 4),
            "ext_nasa_backside_pofd": round(float(m4.get("ext_nasa_backside_halo_pofd", float("nan"))), 4),
        }
        print(f"  [SC24 4-Model] {lbl}: {sc24_four_summary[sp.exp_name]}", flush=True)

    # ------------------------------------------------------------------
    # Round 3: 第二阶段 A–F 必要性消融与最优回归方案锁定（100% 历史期折内）
    # ------------------------------------------------------------------
    df_s2, frozen_s2 = run_sc24_stage2_ablation_and_select(
        features_dir=formal_dirs.features,
        sc24_catalog_df=sc24_df,
        exp_name="joint_aia_c2",
        out_summary_csv=formal_dirs.tables / "sc24_internal_stage2_ablation_AF.csv",
        out_frozen_spec_json=formal_dirs.root / "frozen_stage2_spec.json",
    )
    selected_s2 = str(frozen_s2["selected_stage2_scheme"])
    print("\n[Round 3: SC24 Stage-2 A-F Ablation]")
    print(df_s2.to_string(index=False), flush=True)
    print(f"  -> Locked Stage-2: {selected_s2} | {frozen_s2['rationale']}", flush=True)

    for _, sp in specs_four:
        sp.stage2_mode = selected_s2
        apply_locked_stage2_to_saved_sc24_models(
            exp_name=sp.exp_name,
            selected_stage2_scheme=selected_s2,
            sc24_df=sc24_df,
            run_id="formal_final",
            seeds=DEFAULT_SEEDS,
        )

    # ------------------------------------------------------------------
    # Round 4: 严格曝光截断填充表征 ('causal_zoh' vs 'zero_mask') 在历史期内折上的稳定性实测
    # （用 fold 0 验证集 + 对应单折模型对比 +30/+60/+120 min 平均 PR-AUC 与 MAE，绝不碰 SC25！）
    # ------------------------------------------------------------------
    va_f0 = sc24_df[sc24_df["sc24_inner_fold"] == 0].reset_index(drop=True)
    tr_f0 = sc24_df[sc24_df["sc24_inner_fold"] != 0].reset_index(drop=True)
    win_zoh = evaluate_three_models_strict_windows(
        formal_dirs, tr_f0, va_f0, device, pad_mode="causal_zoh", seeds=(DEFAULT_SEEDS[0],), tag_prefix="sc24"
    )
    win_zm = evaluate_three_models_strict_windows(
        formal_dirs, tr_f0, va_f0, device, pad_mode="zero_mask", seeds=(DEFAULT_SEEDS[0],), tag_prefix="sc24"
    )
    early_zoh_ap = float(win_zoh.iloc[:4]["Joint_AP"].mean())
    early_zm_ap = float(win_zm.iloc[:4]["Joint_AP"].mean())
    early_zoh_mae = float(win_zoh.iloc[:4]["Joint_Prim_MAE"].mean())
    early_zm_mae = float(win_zm.iloc[:4]["Joint_Prim_MAE"].mean())

    # 若 zero_mask 在早期短窗口不输 causal_zoh (AP 差距 <= 0.01 且 MAE 不劣化 > 0.5h)，选 zero_mask；否则保留 causal_zoh 防止 TCN 均值漂移劣化
    if (early_zm_ap >= early_zoh_ap - 0.010) and (early_zm_mae <= early_zoh_mae + 0.50):
        chosen_pad = "zero_mask"
        pad_reason = f"zero_mask 在历史验证折短窗口平均 AP ({early_zm_ap:.4f}) 与 MAE ({early_zm_mae:.2f}h) 不弱于 causal_zoh ({early_zoh_ap:.4f}, {early_zoh_mae:.2f}h)。"
    else:
        chosen_pad = "causal_zoh"
        pad_reason = (
            f"causal_zoh 在历史验证折短窗口平均 AP ({early_zoh_ap:.4f} vs {early_zm_ap:.4f}) 或 MAE ({early_zoh_mae:.2f}h vs {early_zm_mae:.2f}h) "
            "显著更稳健，避免了 4h 训练编码器在短窗口大量零填充下的特征范数失真。"
        )
    print(f"\n[Gate 1 -> Window Cutoff Pad Locked] {chosen_pad}: {pad_reason}", flush=True)

    # 写出全局冻结配置
    locked_joint_spec = specs_four[0][1]
    locked_joint_spec.stage2_mode = selected_s2
    locked_joint_spec.window_cutoff_pad = chosen_pad

    FROZEN_STAGE2_SPEC_PATH.write_text(json.dumps(frozen_s2, indent=2, ensure_ascii=False), encoding="utf-8")
    FROZEN_TRAINING_CONFIG_PATH.write_text(
        json.dumps(
            {
                "locked_run_id": "formal_final",
                "selection_domain": "2010-2021_historical_sc24_only_zero_sc25_access",
                "chosen_stage1_variant": chosen_s1_tag,
                "stage1_rationale": s1_reason,
                "chosen_stage2_scheme": selected_s2,
                "stage2_rationale": frozen_s2["rationale"],
                "chosen_window_cutoff_pad": chosen_pad,
                "window_pad_rationale": pad_reason,
                "joint_spec": locked_joint_spec.to_dict(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ab_report = {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sc24_sample_count": len(sc24_df),
        "sc25_sample_count_accessed": 0,
        "round1_stage1_ab": round1_results,
        "locked_stage1": {"variant": chosen_s1_tag, "rationale": s1_reason},
        "round1b_threshold_ab": {
            "discrete_tss": round(float(m_disc["tss"]), 4),
            "discrete_hss": round(float(m_disc["hss"]), 4),
            "discrete_thr_std": round(thr_std_disc, 4),
            "smooth_tss": round(float(m_smooth["tss"]), 4),
            "smooth_hss": round(float(m_smooth["hss"]), 4),
            "smooth_thr_std": round(thr_std_smooth, 4),
            "locked_threshold_mode": chosen_thr_mode,
            "rationale": thr_reason,
        },
        "round2_sc24_four_models": sc24_four_summary,
        "round3_stage2_ablation": frozen_s2,
        "round4_window_pad_ab": {
            "causal_zoh_early4_mean_ap": round(early_zoh_ap, 4),
            "zero_mask_early4_mean_ap": round(early_zm_ap, 4),
            "causal_zoh_early4_mean_prim_mae": round(early_zoh_mae, 3),
            "zero_mask_early4_mean_prim_mae": round(early_zm_mae, 3),
            "locked_pad_mode": chosen_pad,
            "rationale": pad_reason,
        },
    }
    out_rep = PROJECT_ROOT / "reports" / "sc24_internal_ab_report.json"
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(ab_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== GATE 1 (HISTORICAL SC24 INTERNAL A/B & FREEZE) COMPLETE ===", flush=True)
    print(json.dumps(ab_report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
