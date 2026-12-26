# -*- coding: utf-8 -*-
"""
统一五折交叉验证实验调度入口 (src/run_experiments.py)。

对应定稿论文完整流程：
  - train_cv5             : 使用锁定配置训练 4 组消融模型 × 5 折交叉验证（20 个正式权重 + 20 个验证校准，逐折独立阈值）；
  - cv5_attr_and_windows  : 计算全部 186 例折外阳性的 20 步时间 IG、外冕重心运动学相关性、0.5-4.0 h 严格曝光时间窗口与 10,000 次配对簇 Bootstrap；
  - cv5_figures           : 复现全部 450-DPI 论文配图；
  - full_cv5              : 依次执行 train_cv5 -> cv5_attr_and_windows -> cv5_figures。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from src.config import (
    FROZEN_TRAINING_CONFIG_PATH,
    PROJECT_ROOT,
    ExperimentSpec,
    build_four_core_specs,
    get_run_dirs,
)
from src.trainer import load_merged_catalog, train_and_eval_full_cv5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-fold cross-validation experiment runner for CoroEvoCast.")
    p.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=["train_cv5", "cv5_attr_and_windows", "cv5_figures", "full_cv5"],
    )
    p.add_argument("--run-id", type=str, default="formal_final")
    p.add_argument(
        "--models",
        type=str,
        default="joint_aia_c2,c2_only,aia_only,time_averaged",
        help="Comma-separated list of model exp_names to train.",
    )
    p.add_argument("--aia-aux-mode", type=str, default="legacy_order", choices=["none", "unordered_disk_amp", "legacy_order"])
    p.add_argument("--stage2-mode", type=str, default="E_Lean_DBM_Ridge")
    p.add_argument("--no-stage1-8d", action="store_true")
    p.add_argument("--threshold-mode", type=str, default="discrete_tss_hss", choices=["discrete_tss_hss", "smooth_prior_reg"])
    p.add_argument("--window-cutoff-pad", type=str, default="zero_mask", choices=["causal_zoh", "zero_mask"])
    p.add_argument("--pretrain-epochs", type=int, default=14)
    p.add_argument("--finetune-epochs", type=int, default=28)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--m-steps-ig", type=int, default=20)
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

    if args.phase in ("train_cv5", "full_cv5"):
        print(f"=== [train_cv5] 5-Fold Cross-Validation on 2,542 Wide-Angle CMEs (run_id={args.run_id}) ===", flush=True)
        locked_s2_path = run_dirs.root / "frozen_stage2_spec.json"
        if locked_s2_path.exists():
            sel_s2 = str(json.loads(locked_s2_path.read_text(encoding="utf-8"))["selected_stage2_scheme"])
            for _, sp in specs:
                sp.stage2_mode = sel_s2
        full_cat = load_merged_catalog(historical_only=False)
        cv5_res = {}
        for lbl, sp in specs:
            print(f"\n--- [{lbl}] ({sp.exp_name}) | transit={sp.stage2_mode} ---", flush=True)
            mcv = train_and_eval_full_cv5(
                spec=sp,
                full_catalog_df=full_cat,
                run_id=args.run_id,
                preload_in_ram=args.preload_ram,
                overwrite=args.overwrite,
            )
            cv5_res[sp.exp_name] = {
                "roc_auc": round(float(mcv["roc_auc"]), 4),
                "pr_auc": round(float(mcv["pr_auc"]), 4),
                "bss": round(float(mcv["bss"]), 4),
                "backside_fa_rate": round(float(mcv.get("ext_nasa_backside_halo_pofd", float("nan"))), 4),
                "iso_mae": round(float(mcv.get("oracle_strict_mae", float("nan"))), 3),
                "prim_mae": round(float(mcv.get("oracle_primary_mae", float("nan"))), 3),
            }
            print(f"  -> [{lbl}] CV5 Summary: {cv5_res[sp.exp_name]}", flush=True)
        (run_dirs.logs / "cv5_training_summary.json").write_text(json.dumps(cv5_res, indent=2), encoding="utf-8")

    if args.phase in ("cv5_attr_and_windows", "full_cv5"):
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "compute_cv5_attribution_and_windows.py"),
            "--run-id", args.run_id,
            "--mode", "full",
            "--m-steps-ig", str(args.m_steps_ig),
            "--n-boot", str(args.n_boot),
        ]
        subprocess.check_call(cmd, cwd=str(PROJECT_ROOT))

    if args.phase in ("cv5_figures", "full_cv5"):
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "reproduce_paper_figures.py"),
            "--run-id", args.run_id,
            "--with-fig6",
        ]
        subprocess.check_call(cmd, cwd=str(PROJECT_ROOT))

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[Done] Phase '{args.phase}' (run_id='{args.run_id}') completed in {elapsed:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
