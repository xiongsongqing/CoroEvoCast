# -*- coding: utf-8 -*-
"""
统一分阶段实验调度入口 (src/run_experiments.py)。

严格支持两道质量门禁与测试集物理隔离：
  - train_sc24       : 阶段 2A，仅加载 2010–2021 历史期 (N=1,439)，训练内折编码器并导出折内冻结特征（物理隔离 SC25）；
  - select_stage2    : 阶段 2B，仅在历史期折内特征上执行第二阶段 A–F 必要性消融，锁定最优回归方案并无泄漏回写历史期权重；
  - eval_sc25        : 阶段 2C，配置冻结后加载 20 个历史期权重，对 SC25 (N=1,103) 执行唯一前向评测；
  - train_cv5        : 阶段 2D，使用锁定配置训练全周期 296 爆发簇 5 折交叉验证（另 20 个模型，逐折独立阈值）；
  - attr_and_windows : 阶段 2E，实时计算 5 种子时间/空间 IG（带完备性核验）与三模型六窗口严格曝光截断增量表，绘制图 5、图 6；
  - eval_and_plot    : 阶段 2F，运行 B=10,000 爆发簇配对 Bootstrap 双侧检验，生成表 1、表 2、表 A1、表 A2 与图 1–图 4；
  - full_locked      : 按锁定配置依次执行阶段 2C -> 2D -> 2E -> 2F（假定阶段 2A/2B 已在历史期完成选型，或从头顺序跑完 2A->2F）。
"""

from __future__ import annotations

import argparse
import json
import time

from src.attribution_and_windows import run_live_attribution_and_windows
from src.config import (
    DEFAULT_SEEDS,
    FROZEN_STAGE2_SPEC_PATH,
    FROZEN_TRAINING_CONFIG_PATH,
    ExperimentSpec,
    build_four_core_specs,
    get_run_dirs,
)
from src.evaluate_and_plot import run_evaluation_and_plots
from src.stage2_selection import run_sc24_stage2_ablation_and_select
from src.trainer import (
    apply_locked_stage2_to_saved_sc24_models,
    evaluate_chronological_sc25_once,
    load_merged_catalog,
    train_and_eval_full_cv5,
    train_historical_sc24_only,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoroEvoCast vFinal isolated phased experiment runner.")
    p.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=[
            "train_sc24",
            "select_stage2",
            "eval_sc25",
            "train_cv5",
            "attr_and_windows",
            "eval_and_plot",
            "full_locked",
        ],
    )
    p.add_argument("--run-id", type=str, default="formal_final")
    p.add_argument(
        "--models",
        type=str,
        default="joint_aia_c2,c2_only,aia_only,time_averaged",
        help="Comma-separated list of model exp_names to run.",
    )
    p.add_argument("--aia-aux-mode", type=str, default="unordered_disk_amp", choices=["none", "unordered_disk_amp", "legacy_order"])
    p.add_argument("--stage2-mode", type=str, default="E_lean_dbm_ridge")
    p.add_argument("--no-stage1-8d", action="store_true", help="Disable 8-D permutation-invariant summary in Stage-1 head.")
    p.add_argument("--threshold-mode", type=str, default="discrete_tss_hss", choices=["discrete_tss_hss", "smooth_prior_reg"])
    p.add_argument("--window-cutoff-pad", type=str, default="causal_zoh", choices=["causal_zoh", "zero_mask"])
    p.add_argument("--pretrain-epochs", type=int, default=8)
    p.add_argument("--finetune-epochs", type=int, default=26)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--m-steps-ig", type=int, default=16)
    p.add_argument("--preload-ram", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--use-frozen-config", action="store_true", help="Load locked switches from configs/frozen_training_config.json.")
    return p.parse_args()


def _resolve_specs(args: argparse.Namespace) -> list[tuple[str, ExperimentSpec]]:
    use_8d = not args.no_stage1_8d
    aia_aux = args.aia_aux_mode
    thr_mode = args.threshold_mode
    s2_mode = args.stage2_mode
    pad_mode = args.window_cutoff_pad
    pre_ep = args.pretrain_epochs
    ft_ep = args.finetune_epochs
    pat = args.patience

    if args.use_frozen_config and FROZEN_TRAINING_CONFIG_PATH.exists():
        f_cfg = json.loads(FROZEN_TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
        js = f_cfg.get("joint_spec", {})
        use_8d = bool(js.get("use_stage1_handcrafted_8d", use_8d))
        aia_aux = str(js.get("aia_aux_mode", aia_aux))
        thr_mode = str(js.get("threshold_mode", thr_mode))
        s2_mode = str(js.get("stage2_mode", s2_mode))
        pad_mode = str(js.get("window_cutoff_pad", pad_mode))
        pre_ep = int(js.get("pretrain_epochs", pre_ep))
        ft_ep = int(js.get("finetune_epochs", ft_ep))
        pat = int(js.get("patience", pat))

    all_four = build_four_core_specs(
        use_stage1_handcrafted_8d=use_8d,
        aia_aux_mode=aia_aux,
        threshold_mode=thr_mode,
        stage2_mode=s2_mode,
        window_cutoff_pad=pad_mode,
        pretrain_epochs=pre_ep,
        finetune_epochs=ft_ep,
        patience=pat,
    )
    wanted = {m.strip() for m in args.models.split(",") if m.strip()}
    return [(lbl, sp) for lbl, sp in all_four if sp.exp_name in wanted]


def main() -> None:
    args = parse_args()
    t_start = time.time()
    run_dirs = get_run_dirs(args.run_id, create=True)
    specs = _resolve_specs(args)

    if args.phase in ("train_sc24", "full_locked"):
        print(f"=== [Phase 2A] Historical SC24 Training Only (run_id={args.run_id}, ZERO SC25 access) ===", flush=True)
        sc24_only_df = load_merged_catalog(historical_only=True)
        sc24_res = {}
        for lbl, sp in specs:
            print(f"\n--- [2A] {lbl} ({sp.exp_name}) | aux={sp.aia_aux_mode} | s1_8d={sp.use_stage1_handcrafted_8d} ---", flush=True)
            m = train_historical_sc24_only(
                spec=sp,
                sc24_df=sc24_only_df,
                run_id=args.run_id,
                seeds=DEFAULT_SEEDS,
                preload_in_ram=args.preload_ram,
                overwrite=args.overwrite,
            )
            sc24_res[sp.exp_name] = {
                "pr_auc": round(float(m["pr_auc"]), 4),
                "brier": round(float(m["brier"]), 4),
                "tss": round(float(m["tss"]), 4),
                "iso_mae": round(float(m.get("oracle_strict_mae", float("nan"))), 3),
                "prim_mae": round(float(m.get("oracle_primary_mae", float("nan"))), 3),
            }
            print(f"  -> SC24 OOF Summary: {sc24_res[sp.exp_name]}", flush=True)
        (run_dirs.logs / "phase2a_sc24_summary.json").write_text(json.dumps(sc24_res, indent=2), encoding="utf-8")

    if args.phase in ("select_stage2", "full_locked"):
        print(f"\n=== [Phase 2B] SC24 Internal Stage-2 A-F Ablation & Locking (run_id={args.run_id}) ===", flush=True)
        sc24_only_df = load_merged_catalog(historical_only=True)
        df_s2, frozen_s2 = run_sc24_stage2_ablation_and_select(
            features_dir=run_dirs.features,
            sc24_catalog_df=sc24_only_df,
            exp_name="joint_aia_c2",
            out_summary_csv=run_dirs.tables / "sc24_internal_stage2_ablation_AF.csv",
            out_frozen_spec_json=run_dirs.root / "frozen_stage2_spec.json",
        )
        print(df_s2.to_string(index=False), flush=True)
        selected_s2 = str(frozen_s2["selected_stage2_scheme"])
        print(f"  -> Selected Stage-2 Scheme: {selected_s2} | {frozen_s2['rationale']}", flush=True)

        # 将锁定第二阶段方案同步回写已保存的历史期模型缓冲区，并写入正式锁定配置
        for _, sp in specs:
            sp.stage2_mode = selected_s2
            if (run_dirs.checkpoints / sp.exp_name).exists():
                apply_locked_stage2_to_saved_sc24_models(
                    exp_name=sp.exp_name,
                    selected_stage2_scheme=selected_s2,
                    sc24_df=sc24_only_df,
                    run_id=args.run_id,
                    seeds=DEFAULT_SEEDS,
                )

        if args.run_id == "formal_final":
            FROZEN_STAGE2_SPEC_PATH.write_text(json.dumps(frozen_s2, indent=2, ensure_ascii=False), encoding="utf-8")
            joint_sp = next((sp for _, sp in specs if sp.exp_name == "joint_aia_c2"), specs[0][1])
            FROZEN_TRAINING_CONFIG_PATH.write_text(
                json.dumps({"locked_run_id": args.run_id, "joint_spec": joint_sp.to_dict()}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    if args.phase in ("eval_sc25", "full_locked"):
        print(f"\n=== [Phase 2C] Single Forward Evaluation on Independent SC25 (run_id={args.run_id}) ===", flush=True)
        full_cat = load_merged_catalog(historical_only=False)
        sc24_df = full_cat[full_cat["sc_split"] == "trainval_sc24"].reset_index(drop=True)
        sc25_df = full_cat[full_cat["sc_split"] == "test_sc25"].reset_index(drop=True)
        sc25_res = {}
        for lbl, sp in specs:
            m25 = evaluate_chronological_sc25_once(
                exp_name=sp.exp_name,
                sc24_df=sc24_df,
                sc25_df=sc25_df,
                run_id=args.run_id,
                seeds=DEFAULT_SEEDS,
                preload_in_ram=args.preload_ram,
            )
            sc25_res[sp.exp_name] = {
                "pr_auc": round(float(m25["pr_auc"]), 4),
                "brier": round(float(m25["brier"]), 4),
                "tss": round(float(m25["tss"]), 4),
                "backside_pofd": round(float(m25.get("ext_nasa_backside_halo_pofd", float("nan"))), 4),
                "iso_mae": round(float(m25.get("oracle_strict_mae", float("nan"))), 3),
                "prim_mae": round(float(m25.get("oracle_primary_mae", float("nan"))), 3),
            }
            print(f"  -> [{lbl}] SC25 Forward: {sc25_res[sp.exp_name]}", flush=True)
        (run_dirs.logs / "phase2c_sc25_summary.json").write_text(json.dumps(sc25_res, indent=2), encoding="utf-8")

    if args.phase in ("train_cv5", "full_locked"):
        print(f"\n=== [Phase 2D] Full-Cycle 296-Cluster 5-Fold Cross-Validation (run_id={args.run_id}) ===", flush=True)
        # 若存在同 run_id 锁定的第二阶段方案，自动同步给全周期 5 折
        locked_s2_path = run_dirs.root / "frozen_stage2_spec.json"
        if locked_s2_path.exists():
            sel_s2 = str(json.loads(locked_s2_path.read_text(encoding="utf-8"))["selected_stage2_scheme"])
            for _, sp in specs:
                sp.stage2_mode = sel_s2
        full_cat = load_merged_catalog(historical_only=False)
        cv5_res = {}
        for lbl, sp in specs:
            print(f"\n--- [2D] {lbl} ({sp.exp_name}) | stage2={sp.stage2_mode} ---", flush=True)
            mcv = train_and_eval_full_cv5(
                spec=sp,
                full_catalog_df=full_cat,
                run_id=args.run_id,
                preload_in_ram=args.preload_ram,
                overwrite=args.overwrite,
            )
            cv5_res[sp.exp_name] = {
                "pr_auc": round(float(mcv["pr_auc"]), 4),
                "brier": round(float(mcv["brier"]), 4),
                "tss": round(float(mcv["tss"]), 4),
                "backside_pofd": round(float(mcv.get("ext_nasa_backside_halo_pofd", float("nan"))), 4),
                "iso_mae": round(float(mcv.get("oracle_strict_mae", float("nan"))), 3),
                "prim_mae": round(float(mcv.get("oracle_primary_mae", float("nan"))), 3),
            }
            print(f"  -> [{lbl}] CV5 Strict Per-Fold Summary: {cv5_res[sp.exp_name]}", flush=True)
        (run_dirs.logs / "phase2d_cv5_summary.json").write_text(json.dumps(cv5_res, indent=2), encoding="utf-8")

    if args.phase in ("attr_and_windows", "full_locked"):
        print(f"\n=== [Phase 2E] Live 5-Seed Spatiotemporal IG & 3-Model Strict Windows (run_id={args.run_id}) ===", flush=True)
        pad_m = specs[0][1].window_cutoff_pad if specs else args.window_cutoff_pad
        aw_res = run_live_attribution_and_windows(
            run_id=args.run_id,
            pad_mode=pad_m,
            seeds=DEFAULT_SEEDS,
            tag_prefix="sc24",
            m_steps_temporal=args.m_steps_ig,
        )
        print(json.dumps(aw_res, indent=2, ensure_ascii=False), flush=True)

    if args.phase in ("eval_and_plot", "full_locked"):
        print(f"\n=== [Phase 2F] Cluster-Bootstrap Statistics, Tables 1-2/A1-A2 & Figures 1-4 (run_id={args.run_id}) ===", flush=True)
        ep_res = run_evaluation_and_plots(run_id=args.run_id, n_boot=args.n_boot, skip_plots=False)
        print(json.dumps(ep_res, indent=2, ensure_ascii=False), flush=True)

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[Done] Phase '{args.phase}' (run_id='{args.run_id}') completed in {elapsed:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
