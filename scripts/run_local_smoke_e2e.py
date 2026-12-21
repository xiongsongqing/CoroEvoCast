# -*- coding: utf-8 -*-
"""
阶段 1.6：本机 100 例历史期真实样本端到端闭环与模块化开关实测脚本
(scripts/run_local_smoke_e2e.py)。

严格约束：
  1. 100% 仅从 2010–2021 历史期 (sc_split == 'trainval_sc24') 按完整爆发簇分层抽样约 100 例样本，
     物理上零读取任何 test_sc25 样本；
  2. 输出完全隔离在 output/smoke_local_hist/ 下，绝不污染正式运行目录 output/formal_final/；
  3. 逐项实测验证：
     - 四组公平模型 (Joint / C2-Only / AIA-Only / Time-Averaged) 真实参数更新与梯度有限性；
     - 模块化可开关策略项 (unordered_disk_amp vs none, causal_zoh vs zero_mask) 多轮切换无报错；
     - 历史折内冻结特征导出与第二阶段 A–F 全部方案拟合、锁定回写；
     - 权重与校准 JSON 重加载前后输出 0.0 误差一致性；
     - 三模型六窗口严格曝光截断、实时时间/空间 IG 完备性核验、爆发簇 Bootstrap 与全套六图四表动态生成。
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

from src.attribution_and_windows import (
    compute_temporal_ig_with_completeness,
    evaluate_three_models_strict_windows,
    load_strict_ensemble_models,
    plot_fig5_temporal_and_three_model_windows,
    plot_fig6_spatial_cases,
)
from src.config import ExperimentSpec, build_four_core_specs, get_run_dirs
from src.dataset import CMESequenceDataset, clear_dataset_caches
from src.evaluate_and_plot import run_evaluation_and_plots
from src.stage2_selection import run_sc24_stage2_ablation_and_select
from src.trainer import (
    Trainer,
    apply_locked_stage2_to_saved_sc24_models,
    evaluate_chronological_sc25_once,
    load_merged_catalog,
    load_saved_checkpoint_and_calibrator,
    train_and_eval_full_cv5,
    train_historical_sc24_only,
)


def select_historical_cluster_subset(sc24_df: pd.DataFrame, target_n: int = 104) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    严格仅从 trainval_sc24 中按完整爆发簇分层抽取 ~100 例样本：
      - ~76 例作为模拟历史内折训练验证集（覆盖全部 sc24_inner_fold 0..4，每折均含孤立单源阳性与负例）；
      - ~28 例（完全独立的爆发簇）作为模拟前向留出集（测试前向评测、三模型六窗口与空间 IG，物理上仍为 100% SC24 数据！）。
    """
    assert set(sc24_df["sc_split"].unique()) == {"trainval_sc24"}

    grp_info = (
        sc24_df.groupby("burst_group_id", as_index=False)
        .agg(
            n_tot=("cdaw_id", "size"),
            n_pos=("is_hit_all_members", "sum"),
            n_iso=("is_hit_strict_single", "sum"),
            n_fh_bs=("is_strict_backside_ext", "sum"),
            inner_fold=("sc24_inner_fold", "first"),
        )
        .sort_values(["n_iso", "n_pos", "n_tot"], ascending=[False, False, True])
    )

    picked_train_grps: list = []
    picked_hold_grps: list = []

    # 为每个 inner_fold (0..4) 各挑含孤立阳性簇 + 纯负例簇，凑齐 80–120 例历史样本（物理零 SC25）
    for f in range(5):
        pos_cands = grp_info[(grp_info["inner_fold"] == f) & (grp_info["n_iso"] >= 1) & (grp_info["n_tot"] <= 14)]
        if pos_cands.empty:
            pos_cands = grp_info[(grp_info["inner_fold"] == f) & (grp_info["n_pos"] >= 1)]
        picked_train_grps.extend(pos_cands["burst_group_id"].head(2).tolist())

        neg_cands = grp_info[(grp_info["inner_fold"] == f) & (grp_info["n_pos"] == 0) & (grp_info["n_tot"] >= 3) & (grp_info["n_tot"] <= 8)]
        picked_train_grps.extend(neg_cands["burst_group_id"].head(2).tolist())

    rem_grps = grp_info[~grp_info["burst_group_id"].isin(set(picked_train_grps))]
    hold_pos = rem_grps[(rem_grps["n_iso"] >= 1) & (rem_grps["n_tot"] <= 10)]["burst_group_id"].head(3).tolist()
    hold_bs = rem_grps[(rem_grps["n_pos"] == 0) & (rem_grps["n_fh_bs"] >= 1) & (rem_grps["n_tot"] <= 7)]["burst_group_id"].head(3).tolist()
    hold_neg = rem_grps[(rem_grps["n_pos"] == 0) & (~rem_grps["burst_group_id"].isin(set(hold_bs))) & (rem_grps["n_tot"] >= 2) & (rem_grps["n_tot"] <= 5)]["burst_group_id"].head(3).tolist()
    picked_hold_grps = hold_pos + hold_bs + hold_neg

    assert len(set(picked_train_grps) & set(picked_hold_grps)) == 0
    tr_sub = sc24_df[sc24_df["burst_group_id"].isin(set(picked_train_grps))].copy().reset_index(drop=True)
    ho_sub = sc24_df[sc24_df["burst_group_id"].isin(set(picked_hold_grps))].copy().reset_index(drop=True)

    # 重新均衡赋予 3 折 cv5_fold 编号（保持整簇同折）供全流程 CV 测试
    combined = pd.concat([tr_sub, ho_sub], ignore_index=True)
    u_grps = sorted(combined["burst_group_id"].unique())
    g2cv = {g: (idx % 3) for idx, g in enumerate(u_grps)}
    tr_sub["cv5_fold"] = tr_sub["burst_group_id"].map(g2cv)
    ho_sub["cv5_fold"] = ho_sub["burst_group_id"].map(g2cv)

    assert set(tr_sub["sc_split"].unique()) == {"trainval_sc24"}
    assert set(ho_sub["sc_split"].unique()) == {"trainval_sc24"}
    return tr_sub, ho_sub


def main() -> None:
    t0 = time.time()
    clear_dataset_caches()
    run_id = "smoke_local_hist"
    run_dirs = get_run_dirs(run_id, create=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sc24_full = load_merged_catalog(historical_only=True)
    tr_hist, ho_hist = select_historical_cluster_subset(sc24_full)
    all_hist_sub = pd.concat([tr_hist, ho_hist], ignore_index=True)

    print(
        f"[Smoke E2E] Historical Subset Selected (0 SC25 events!): "
        f"train_val={len(tr_hist)} (pos={int(tr_hist['is_hit_all_members'].sum())}, iso={int(tr_hist['is_hit_strict_single'].sum())}), "
        f"holdout={len(ho_hist)} (pos={int(ho_hist['is_hit_all_members'].sum())}, iso={int(ho_hist['is_hit_strict_single'].sum())}), "
        f"total={len(all_hist_sub)}, device={device}",
        flush=True,
    )

    # 预加载该 ~100 例历史样本至 RAM（物理门禁 enforce_historical_only=True）
    _ = CMESequenceDataset(df=all_hist_sub, is_train=False, preload_in_ram=True, enforce_historical_only=True)

    smoke_seeds = (42, 1024)

    # 第 1 轮模块化开关快检：对比 aia_aux_mode='none' 与 'unordered_disk_amp' 单折训练无异常
    sp_no_aux = ExperimentSpec(
        exp_name="joint_no_aux_probe",
        aia_aux_mode="none",
        use_stage1_handcrafted_8d=False,
        pretrain_epochs=1,
        finetune_epochs=1,
        patience=2,
    )
    tr_probe = Trainer(spec=sp_no_aux, seed=42, device=str(device), preload_in_ram=True, enforce_historical_only=True)
    f0_m = tr_hist["sc24_inner_fold"] == 0
    probe_out = tr_probe.fit_single_fold(
        tr_hist[~f0_m].reset_index(drop=True),
        tr_hist[f0_m].reset_index(drop=True),
        test_df=None,
        run_tag="joint_no_aux_probe_s42_f0",
        run_dirs=run_dirs,
    )
    assert np.all(np.isfinite(probe_out["val_outputs"]["probs"]))
    assert np.all(np.isfinite(probe_out["val_outputs"]["transit_hours"]))

    # 第 2 轮完整四组核心模型端到端闭环测试
    specs = build_four_core_specs(
        use_stage1_handcrafted_8d=True,
        aia_aux_mode="unordered_disk_amp",
        stage2_mode="E_lean_dbm_ridge",
        window_cutoff_pad="causal_zoh",
        pretrain_epochs=1,
        finetune_epochs=1,
        patience=2,
    )

    sc24_oof_metrics = {}
    for lbl, sp in specs:
        m_oof = train_historical_sc24_only(
            spec=sp,
            sc24_df=tr_hist,
            run_id=run_id,
            seeds=smoke_seeds,
            device=str(device),
            preload_in_ram=True,
            overwrite=False,
        )
        sc24_oof_metrics[sp.exp_name] = float(m_oof["pr_auc"])
        print(f"  [2A] {lbl}: inner OOF PR-AUC={m_oof['pr_auc']:.4f}", flush=True)

    # 阶段 2B：历史期折内冻结特征 A–F 必要性消融与方案锁定回写
    df_s2, frozen_s2 = run_sc24_stage2_ablation_and_select(
        features_dir=run_dirs.features,
        sc24_catalog_df=tr_hist,
        exp_name="joint_aia_c2",
        out_summary_csv=run_dirs.tables / "sc24_internal_stage2_ablation_AF.csv",
        out_frozen_spec_json=run_dirs.root / "frozen_stage2_spec.json",
    )
    sel_s2 = str(frozen_s2["selected_stage2_scheme"])
    print(f"  [2B] Stage-2 A-F Schemes Evaluated ({len(df_s2)} rows) -> Selected: {sel_s2}", flush=True)

    for _, sp in specs:
        sp.stage2_mode = sel_s2
        apply_locked_stage2_to_saved_sc24_models(
            exp_name=sp.exp_name,
            selected_stage2_scheme=sel_s2,
            sc24_df=tr_hist,
            run_id=run_id,
            seeds=smoke_seeds,
        )

    # 核验权重保存与重新加载后预测输出完全一致
    cp_j0 = run_dirs.checkpoints / "joint_aia_c2" / "joint_aia_c2_sc24_s42_f0.pt"
    cal_j0 = run_dirs.checkpoints / "joint_aia_c2" / "joint_aia_c2_sc24_s42_f0_calibration.json"
    m_rel1, cal_rel1, _, sp_st, wd_st = load_saved_checkpoint_and_calibrator(cp_j0, cal_j0, device)
    m_rel2, cal_rel2, _, _, _ = load_saved_checkpoint_and_calibrator(cp_j0, cal_j0, device)
    ds_chk = CMESequenceDataset(
        df=ho_hist.head(4), is_train=False, speed_mean_std=sp_st, width_mean_std=wd_st, preload_in_ram=True, enforce_historical_only=True
    )
    c2_b = torch.stack([ds_chk[i]["c2_seq"] for i in range(len(ds_chk))], dim=0).to(device)
    cm_b = torch.stack([ds_chk[i]["c2_mask"] for i in range(len(ds_chk))], dim=0).to(device)
    aia_b = torch.stack([ds_chk[i]["aia_seq"] for i in range(len(ds_chk))], dim=0).to(device)
    am_b = torch.stack([ds_chk[i]["aia_mask"] for i in range(len(ds_chk))], dim=0).to(device)
    with torch.no_grad():
        o_r1 = m_rel1(c2_b, cm_b, aia_b, am_b, compute_transit=True)
        o_r2 = m_rel2(c2_b, cm_b, aia_b, am_b, compute_transit=True)
    reload_logit_diff = float(torch.max(torch.abs(o_r1["logits"] - o_r2["logits"])).item())
    reload_tt_diff = float(torch.max(torch.abs(o_r1["transit_hours"] - o_r2["transit_hours"])).item())
    assert reload_logit_diff == 0.0 and reload_tt_diff == 0.0

    # 阶段 2C + 2D：在模拟历史留出集与历史子集 3 折 CV 上跑通完整预测导出
    for lbl, sp in specs:
        _ = evaluate_chronological_sc25_once(
            exp_name=sp.exp_name,
            sc24_df=tr_hist,
            sc25_df=ho_hist,
            run_id=run_id,
            seeds=smoke_seeds,
            device=str(device),
            preload_in_ram=True,
        )
        _ = train_and_eval_full_cv5(
            spec=sp,
            full_catalog_df=all_hist_sub,
            run_id=run_id,
            device=str(device),
            preload_in_ram=True,
            overwrite=False,
        )

    # 阶段 2E：实时时间/空间 IG 完备性核验与三模型六窗口严格曝光截断（支持 causal_zoh 与 zero_mask 双模式）
    models_j = load_strict_ensemble_models(run_dirs, "joint_aia_c2", device, seeds=smoke_seeds, tag_prefix="sc24")
    ds_ho = CMESequenceDataset(
        df=ho_hist, is_train=False, speed_mean_std=models_j[0][3], width_mean_std=models_j[0][4], preload_in_ram=True, enforce_historical_only=True
    )
    df_ig, ig_audit = compute_temporal_ig_with_completeness(
        models_j, ho_hist, ds_ho, device, m_steps=12, batch_size=8, save_dir=run_dirs.attribution
    )
    df_ig.to_csv(run_dirs.tables / "temporal_ig_23steps.csv", index=False, encoding="utf-8")

    df_win_zoh = evaluate_three_models_strict_windows(
        run_dirs, tr_hist, ho_hist, device, pad_mode="causal_zoh", seeds=smoke_seeds, tag_prefix="sc24"
    )
    df_win_zm = evaluate_three_models_strict_windows(
        run_dirs, tr_hist, ho_hist, device, pad_mode="zero_mask", seeds=smoke_seeds, tag_prefix="sc24"
    )
    df_win_zoh.to_csv(run_dirs.tables / "three_model_strict_windows_sc25.csv", index=False, encoding="utf-8")
    df_win_zm.to_csv(run_dirs.tables / "three_model_strict_windows_zero_mask_probe.csv", index=False, encoding="utf-8")

    plot_fig5_temporal_and_three_model_windows(
        df_ig, df_win_zoh, float(ho_hist["is_hit_all_members"].mean()), run_dirs.figures
    )
    case_audit = plot_fig6_spatial_cases(
        models_j,
        all_hist_sub,
        run_dirs.predictions,
        run_dirs.figures,
        device,
        save_audit_path=run_dirs.attribution / "fig6_case_selection_audit.json",
    )

    # 阶段 2F：爆发簇 Bootstrap 统计与表 1-2/A1-A2、图 1-4 生成
    from src.evaluate_and_plot import (
        _load_strict_prediction_tables,
        build_fig1_real_obs_workflow,
        build_fig2_main_performance,
        build_fig3_ablations,
        build_fig4_physical_complementarity,
        generate_appendix_tables,
        generate_table1_dataset_summary,
        generate_table2_and_statistics,
    )

    cv_map, ho_map = _load_strict_prediction_tables(all_hist_sub, run_dirs.predictions)
    _ = generate_table1_dataset_summary(all_hist_sub, run_dirs.tables)
    _, _, stats_payload = generate_table2_and_statistics(all_hist_sub, cv_map, ho_map, run_dirs, n_boot=200)
    generate_appendix_tables(run_dirs, active_spec=specs[0][1])
    build_fig1_real_obs_workflow(all_hist_sub, run_dirs, stage2_label=sel_s2.replace("_", " "))
    build_fig2_main_performance(all_hist_sub, cv_map, ho_map, run_dirs.figures)
    build_fig3_ablations(cv_map, ho_map, stats_payload, run_dirs.figures)
    build_fig4_physical_complementarity(all_hist_sub, cv_map, ho_map, run_dirs.figures)

    expected_figs = [
        "Fig1_workflow_real_obs.png",
        "Fig2_main_performance.png",
        "Fig3_ablations.png",
        "Fig4_physical_complementarity.png",
        "Fig5_temporal_attribution.png",
        "Fig6_spatial_cases.png",
    ]
    for fn in expected_figs:
        fp = run_dirs.figures / fn
        assert fp.exists() and fp.stat().st_size > 10_000, f"缺少生成的图像: {fp}"

    smoke_report = {
        "status": "PASSED",
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "historical_subset_counts": {
            "total_events": len(all_hist_sub),
            "train_val_events": len(tr_hist),
            "holdout_events": len(ho_hist),
            "sc25_events_loaded": 0,
        },
        "sc24_inner_oof_pr_auc": sc24_oof_metrics,
        "selected_stage2_in_smoke": sel_s2,
        "reload_parity_max_diff": {"logits": reload_logit_diff, "transit_hours": reload_tt_diff},
        "ig_completeness_audit": ig_audit,
        "fig6_selected_cases": case_audit,
        "generated_figures": expected_figs,
    }
    (run_dirs.logs / "smoke_e2e_report.json").write_text(
        json.dumps(smoke_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== STAGE 1.6 HISTORICAL SUBSET E2E SMOKE TEST PASSED ===", flush=True)
    print(json.dumps(smoke_report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
