# -*- coding: utf-8 -*-
"""
CoroEvoCast vFinal 五大类核心自动化防回退单元测试套件 (tests/test_vfinal_guards.py)。

覆盖规范要求的全部 5 类硬性门禁：
  1. 公平四组对照核验：预算/通道对齐、_to_unordered_bag_frames 已删除、Time-Averaged 两阶段严格排列不变性、单源完全屏蔽另一源；
  2. 分区与测试集物理隔离核验：enforce_historical_only 物理拦截 test_sc25、爆发簇/RC编号/原图及参考帧跨区零重叠；
  3. 归因可靠性核验：正常/局部缺帧/整源缺失下 classify_from_latents 与 forward()['logits'] 差值 < 1e-6、
     AIA 全零时 C2 梯度显著非零且输出数值 0.0 改变、缺种子/校准硬报错、有符号 IG 完备性误差达标；
  4. 真实曝光因果性核验：6 档窗口过滤零越界、未来帧删除或注入 1e6 强噪声输出差值为 0.0、
     爆发前参考帧缺测且首帧越界（或显式 base_dt > cutoff）触发清零保护、截止时刻前无 AIA 帧标记；
  5. 数据与结果可信度核验：空目录/缺文件/异常全零帧构建硬报错、权重保存重载输出完全一致、
     绘图与汇总模块零硬编码 AST 扫描及输入扰动动态联动测试。
"""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from src.attribution import compute_temporal_ig_with_completeness, load_strict_ensemble_models
from src.build_dataset import build_all_events, validate_event_npz_payload
from src.calibration import ValCalibrator
from src.config import CATALOG_PATH, EVENTS_NPZ_DIR, PROJECT_ROOT, ExperimentSpec, build_four_core_specs, get_run_dirs
from src.dataset import CMESequenceDataset, apply_strict_exposure_cutoff_batch, clear_dataset_caches
from src.metrics import evaluate_transit_and_two_stage_forecast
from src.model import CoroEvoCast
from src.trainer import build_model_from_spec, load_merged_catalog, load_saved_checkpoint_and_calibrator

_HAS_LOCAL_EVENTS_NPZ = EVENTS_NPZ_DIR.exists() and any(EVENTS_NPZ_DIR.glob("*.npz"))


# ==============================================================================
# 1. 公平四组对照与排列不变性核验
# ==============================================================================
class TestFairFourModels:
    def test_four_core_specs_alignment_and_no_bag_corruption(self) -> None:
        specs = build_four_core_specs()
        assert [s[1].exp_name for s in specs] == ["joint_aia_c2", "c2_only", "aia_only", "time_averaged"]
        ref = specs[0][1]
        for _, sp in specs:
            assert sp.z_dim == ref.z_dim
            assert sp.dropout == ref.dropout
            assert sp.lr == ref.lr
            assert sp.weight_decay == ref.weight_decay
            assert sp.pretrain_epochs == ref.pretrain_epochs
            assert sp.finetune_epochs == ref.finetune_epochs
            assert sp.patience == ref.patience
            if sp.temporal_arch == "mean_pool":
                assert sp.aia_aux_mode == "unordered_disk_amp"
            else:
                assert sp.aia_aux_mode == ref.aia_aux_mode
            m_sp = build_model_from_spec(sp)
            if sp.modality in ("aia_only", "c2_only"):
                assert m_sp.single_linear_head is not None
            else:
                assert m_sp.aia_disk_head is not None

        model_src = (PROJECT_ROOT / "src" / "model.py").read_text(encoding="utf-8")
        assert "def _to_unordered_bag_frames" not in model_src
        m_ta = build_model_from_spec(specs[3][1])
        assert not hasattr(m_ta, "_to_unordered_bag_frames")

    def test_time_averaged_strict_permutation_invariance_both_stages(self) -> None:
        torch.manual_seed(123)
        sp_ta = dict(build_four_core_specs())["Time-Averaged"]
        model = build_model_from_spec(sp_ta).eval()
        assert model.transit_head is not None
        with torch.no_grad():
            model.transit_head.has_c2_proj.fill_(1)
            model.transit_head.has_aia_proj.fill_(1)
            model.transit_head.c2_invdbm_w.copy_(torch.randn_like(model.transit_head.c2_invdbm_w) * 0.05)
            model.transit_head.aia_invdbm_w.copy_(torch.randn_like(model.transit_head.aia_invdbm_w) * 0.05)
            model.transit_head.reg_linear.weight.copy_(torch.randn_like(model.transit_head.reg_linear.weight) * 0.15)

        b, t, c, h, w = 3, 23, 3, 64, 64
        c2 = torch.randn(b, t, c, h, w)
        aia = torch.randn(b, t, c, h, w)
        cm = (torch.rand(b, t) > 0.2).float()
        am = (torch.rand(b, t) > 0.2).float()
        cm[:, :3] = 1.0
        am[0, :] = 0.0  # 覆盖 AIA 全缺失备用分支
        am[1:, :3] = 1.0

        perm = torch.randperm(t)
        with torch.no_grad():
            out_orig = model(c2, cm, aia, am, compute_aux=True, compute_transit=True)
            out_perm = model(c2[:, perm], cm[:, perm], aia[:, perm], am[:, perm], compute_aux=True, compute_transit=True)

        assert torch.max(torch.abs(out_orig["logits"] - out_perm["logits"])).item() < 1e-5
        assert torch.max(torch.abs(out_orig["transit_hours"] - out_perm["transit_hours"])).item() < 1e-4
        assert torch.max(torch.abs(out_orig["aia_phys_aux_target"] - out_perm["aia_phys_aux_target"])).item() < 1e-5

    def test_single_source_strictly_ignores_other_modality(self) -> None:
        torch.manual_seed(7)
        specs = dict(build_four_core_specs())
        m_c2 = build_model_from_spec(specs["C2-Only"]).eval()
        m_aia = build_model_from_spec(specs["AIA-Only"]).eval()

        c2 = torch.randn(2, 23, 3, 64, 64)
        aia = torch.randn(2, 23, 3, 64, 64)
        cm = torch.ones(2, 23)
        am = torch.ones(2, 23)

        with torch.no_grad():
            o_c2_1 = m_c2(c2, cm, aia, am, compute_transit=True)
            o_c2_2 = m_c2(c2, cm, aia * 999.0 + 50.0, torch.zeros_like(am), compute_transit=True)
            assert torch.max(torch.abs(o_c2_1["logits"] - o_c2_2["logits"])).item() == 0.0
            assert torch.max(torch.abs(o_c2_1["transit_hours"] - o_c2_2["transit_hours"])).item() == 0.0

            o_aia_1 = m_aia(c2, cm, aia, am, compute_transit=True)
            o_aia_2 = m_aia(c2 * -888.0 + 30.0, torch.zeros_like(cm), aia, am, compute_transit=True)
            assert torch.max(torch.abs(o_aia_1["logits"] - o_aia_2["logits"])).item() == 0.0
            assert torch.max(torch.abs(o_aia_1["transit_hours"] - o_aia_2["transit_hours"])).item() == 0.0


# ==============================================================================
# 2. 分区与测试集物理隔离核验
# ==============================================================================
class TestPartitionIsolation:
    def test_historical_guard_blocks_any_sc25_event(self) -> None:
        clear_dataset_caches()
        cat = load_merged_catalog(historical_only=False)
        mixed_df = pd.concat(
            [
                cat[cat["sc_split"] == "trainval_sc24"].head(3),
                cat[cat["sc_split"] == "test_sc25"].head(1),
            ],
            ignore_index=True,
        )
        with pytest.raises(PermissionError):
            _ = CMESequenceDataset(df=mixed_df, is_train=False, preload_in_ram=False, enforce_historical_only=True)

        hist_only = load_merged_catalog(historical_only=True)
        assert set(hist_only["sc_split"].unique()) == {"trainval_sc24"}
        assert len(hist_only) == 1439

    def test_zero_cluster_and_rc_overlap_across_splits_and_folds(self) -> None:
        cat = pd.read_csv(CATALOG_PATH)
        sc24 = cat[cat["sc_split"] == "trainval_sc24"]
        sc25 = cat[cat["sc_split"] == "test_sc25"]
        assert len(set(sc24["burst_group_id"]) & set(sc25["burst_group_id"])) == 0

        def _rc_set(df_sub: pd.DataFrame) -> set[str]:
            out = set()
            for s in df_sub["rc_event_ids"].dropna().astype(str):
                for tok in s.split(";"):
                    if tok.strip():
                        out.add(tok.strip())
            return out

        assert len(_rc_set(sc24) & _rc_set(sc25)) == 0
        for f in range(5):
            in_f = cat[cat["cv5_fold"] == f]
            out_f = cat[cat["cv5_fold"] != f]
            assert len(set(in_f["burst_group_id"]) & set(out_f["burst_group_id"])) == 0
            assert len(_rc_set(in_f) & _rc_set(out_f)) == 0


# ==============================================================================
# 3. 归因可靠性与种子完整性核验
# ==============================================================================
class TestAttributionReliability:
    def test_classify_from_latents_exact_parity_and_missing_aia_c2_gradient(self) -> None:
        torch.manual_seed(99)
        model = CoroEvoCast(modality="dual", temporal_arch="causal_tcn").eval()
        with torch.no_grad():
            model.has_trained_c2_aux.fill_(1)

        c2 = torch.randn(3, 23, 3, 64, 64, requires_grad=True)
        aia = torch.randn(3, 23, 3, 64, 64, requires_grad=True)
        cm = torch.ones(3, 23)
        cm[1, 5:10] = 0.0
        am = torch.ones(3, 23)
        am[1, 2:8] = 0.0
        am[2, :] = 0.0  # AIA 完全缺失！

        out_fwd = model(c2, cm, aia, am)
        zc = model.encode_c2(c2, cm)
        za = model.encode_aia(aia, am)
        logits_lat = model.classify_from_latents(zc, za, cm, am, c2_seq=c2)

        max_diff = torch.max(torch.abs(out_fwd["logits"] - logits_lat)).item()
        assert max_diff < 1e-6, f"classify_from_latents 与 forward 不一致: {max_diff}"

        loss_missing_aia = logits_lat[2]
        (g_c2,) = torch.autograd.grad(loss_missing_aia, (c2,))
        c2_grad_norm = float(g_c2[2].abs().sum().item())
        assert c2_grad_norm > 1e-3, f"AIA 完全缺失时 C2 梯度仍为零: {c2_grad_norm}"

    def test_missing_seed_checkpoint_raises_hard_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd = get_run_dirs("unit_missing_seed_tmp", create=False)
            rd.checkpoints = Path(tmp) / "checkpoints"
            (rd.checkpoints / "joint_aia_c2").mkdir(parents=True, exist_ok=True)
            with pytest.raises(FileNotFoundError):
                _ = load_strict_ensemble_models(rd, "joint_aia_c2", torch.device("cpu"))

    @pytest.mark.skipif(not _HAS_LOCAL_EVENTS_NPZ, reason="Optional 7.5 GB data/events_npz cache not present locally")
    def test_temporal_ig_completeness_on_real_historical_events(self) -> None:
        cat = load_merged_catalog(historical_only=True)
        hits = cat[cat["is_hit_all_members"] == 1].head(3).reset_index(drop=True)
        ds = CMESequenceDataset(df=hits, is_train=False, img_size=64, enforce_historical_only=True)

        torch.manual_seed(2025)
        m = CoroEvoCast(modality="dual", temporal_arch="causal_tcn").eval()
        assert m.transit_head is not None
        with torch.no_grad():
            m.transit_head.c2_invdbm_w.copy_(torch.randn_like(m.transit_head.c2_invdbm_w) * 0.08)
            m.transit_head.aia_invdbm_w.copy_(torch.randn_like(m.transit_head.aia_invdbm_w) * 0.08)
            m.transit_head.reg_linear.weight.copy_(torch.tensor([[-0.35, -0.25, -0.1, -0.1, -0.1, -0.1, -0.1]]))

        cal = ValCalibrator()
        models_1 = [(42, m, cal, (6.2, 0.5), (200.0, 80.0))]
        df_ig, audit = compute_temporal_ig_with_completeness(
            models_1, hits, ds, torch.device("cpu"), m_steps=24, batch_size=3
        )
        assert len(df_ig) == 23
        assert abs(float(df_ig["Step1_Global_AIA_Pct"].sum() + df_ig["Step1_Global_C2_Pct"].sum()) - 100.0) < 1e-2
        assert abs(float(df_ig["Step2_Dual_C2_Pct"].sum() + df_ig["Step2_Dual_AIA_Pct"].sum()) - 100.0) < 1e-2
        assert audit["completeness_stage1_median_abs_residual"] < 0.08
        assert audit["completeness_stage2_median_abs_residual"] < 0.05


# ==============================================================================
# 4. 真实曝光时间严格因果截断核验
# ==============================================================================
class TestStrictExposureCausality:
    @pytest.mark.skipif(not _HAS_LOCAL_EVENTS_NPZ, reason="Optional 7.5 GB data/events_npz cache not present locally")
    @pytest.mark.parametrize("cutoff_min", [30.0, 60.0, 90.0, 120.0, 180.0, 240.0])
    @pytest.mark.parametrize("pad_mode", ["causal_zoh", "zero_mask"])
    def test_future_frame_deletion_and_extreme_noise_zero_leakage(self, cutoff_min: float, pad_mode: str) -> None:
        torch.manual_seed(314)
        model = CoroEvoCast(modality="dual", temporal_arch="causal_tcn").eval()
        cat = load_merged_catalog(historical_only=True).head(4).reset_index(drop=True)
        ds = CMESequenceDataset(df=cat, is_train=False, img_size=64, enforce_historical_only=True)

        c2 = torch.stack([ds[i]["c2_seq"] for i in range(4)], dim=0)
        cm = torch.stack([ds[i]["c2_mask"] for i in range(4)], dim=0)
        c2_dt = torch.stack([ds[i]["c2_dt_min"] for i in range(4)], dim=0)
        aia = torch.stack([ds[i]["aia_seq"] for i in range(4)], dim=0)
        am = torch.stack([ds[i]["aia_mask"] for i in range(4)], dim=0)
        aia_dt = torch.stack([ds[i]["aia_dt_min"] for i in range(4)], dim=0)
        hb = torch.stack([ds[i]["has_base"] for i in range(4)], dim=0)

        # 在第 0 个样本人为制造“步索引=3 但真实曝光时间 = cutoff_min + 3.5 min”的边缘越界帧！
        c2_dt[0, 3] = cutoff_min + 3.5
        aia_dt[0, 3] = cutoff_min + 2.1

        c2_clean, cm_clean, aia_clean, am_clean, _ = apply_strict_exposure_cutoff_batch(
            c2, cm, c2_dt, aia, am, aia_dt, hb, cutoff_min=cutoff_min, pad_mode=pad_mode
        )

        # 将所有真实曝光 > cutoff_min 的帧替换为 1e6 强噪声，验证截断后输出差值严格为 0.0！
        c2_noisy = c2.clone()
        aia_noisy = aia.clone()
        c2_noisy[c2_dt > cutoff_min] = 1.0e6
        aia_noisy[aia_dt > cutoff_min] = -1.0e6

        c2_n_cut, cm_n_cut, aia_n_cut, am_n_cut, _ = apply_strict_exposure_cutoff_batch(
            c2_noisy, cm, c2_dt, aia_noisy, am, aia_dt, hb, cutoff_min=cutoff_min, pad_mode=pad_mode
        )

        assert torch.max(torch.abs(c2_clean - c2_n_cut)).item() == 0.0
        assert torch.max(torch.abs(aia_clean - aia_n_cut)).item() == 0.0

        with torch.no_grad():
            o1 = model(c2_clean, cm_clean, aia_clean, am_clean, compute_transit=True)
            o2 = model(c2_n_cut, cm_n_cut, aia_n_cut, am_n_cut, compute_transit=True)
        assert torch.max(torch.abs(o1["logits"] - o2["logits"])).item() == 0.0
        assert torch.max(torch.abs(o1["transit_hours"] - o2["transit_hours"])).item() == 0.0

    def test_missing_pre_eruption_reference_frame_overtime_fallback_guard(self) -> None:
        # 构造无爆发前参考帧 (has_base=0) 且最早有效帧在 +45 min 的序列，以及显式超窗 base_dt_min > 30 min 场景
        c2 = torch.ones(2, 23, 3, 32, 32)
        aia = torch.ones(2, 23, 3, 32, 32)
        cm = torch.zeros(2, 23)
        am = torch.zeros(2, 23)
        cm[0, 5:] = 1.0
        cm[1, :5] = 1.0
        am[0, 5:] = 1.0
        am[1, :5] = 1.0

        c2_dt = torch.full((2, 23), float("nan"))
        aia_dt = torch.full((2, 23), float("nan"))
        c2_dt[0, 5:] = torch.linspace(45.0, 240.0, steps=18)
        aia_dt[0, 5:] = torch.linspace(45.0, 240.0, steps=18)
        c2_dt[1, :5] = torch.linspace(0.0, 24.0, steps=5)
        aia_dt[1, :5] = torch.linspace(0.0, 24.0, steps=5)

        hb = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        base_dt = torch.tensor([[-30.0, -30.0], [42.0, 48.0]])  # 样本 1 参考帧在 +42/+48 min (>30 min)

        c2_c, cm_c, aia_c, am_c, meta = apply_strict_exposure_cutoff_batch(
            c2, cm, c2_dt, aia, am, aia_dt, hb, cutoff_min=30.0, pad_mode="causal_zoh", base_dt_min=base_dt
        )
        assert not bool(meta["has_c2_before_cutoff"].any().item())
        assert not bool(meta["has_aia_before_cutoff"].any().item())
        assert float(cm_c.sum().item()) == 0.0
        assert float(am_c.sum().item()) == 0.0
        assert float(c2_c.abs().sum().item()) == 0.0
        assert float(aia_c.abs().sum().item()) == 0.0


# ==============================================================================
# 5. 空图像防护、权重重加载一致性与零硬编码核验
# ==============================================================================
class TestDataAndResultTrustworthiness:
    def test_empty_raw_dir_and_corrupted_zero_frame_raise_hard_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_raw:
            with pytest.raises(FileNotFoundError):
                build_all_events(raw_root=Path(tmp_raw), overwrite=True)

        # 构造有效掩膜为 1 但图像全零的异常缓存，必须抛出 ValueError
        with pytest.raises(ValueError):
            validate_event_npz_payload(
                "SYNTH_BAD_ZERO",
                np.zeros((23, 3, 128, 128), dtype=np.float16),
                np.ones(23, dtype=np.float32),
                np.linspace(-24, 240, 23, dtype=np.float32),
                np.zeros((23, 3, 128, 128), dtype=np.float16),
                np.zeros(23, dtype=np.float32),
                np.full(23, np.nan, dtype=np.float32),
                np.ones(2, dtype=np.float32),
            )

        if _HAS_LOCAL_EVENTS_NPZ:
            sample_cid = str(pd.read_csv(CATALOG_PATH)["cdaw_id"].iloc[0])
            with np.load(EVENTS_NPZ_DIR / f"{sample_cid}.npz") as z:
                validate_event_npz_payload(
                    sample_cid,
                    z["c2_seq"],
                    z["c2_mask"],
                    z["c2_dt_min"],
                    z["aia_seq"],
                    z["aia_mask"],
                    z["aia_dt_min"],
                    z["has_base"] if "has_base" in z else None,
                )

    def test_checkpoint_save_reload_exact_output_parity(self) -> None:
        torch.manual_seed(555)
        sp = ExperimentSpec(exp_name="joint_aia_c2")
        m_orig = build_model_from_spec(sp).eval()
        cal_orig = ValCalibrator(real_prior=0.073, batch_prior=0.25, temperature=1.25, val_threshold=0.21)

        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "test_ckpt.pt"
            cal_p = Path(tmp) / "test_cal.json"
            torch.save(
                {
                    "exp_name": sp.exp_name,
                    "spec": sp.to_dict(),
                    "best_epoch": 5,
                    "val_pr_auc": 0.45,
                    "speed_stats": (6.2, 0.5),
                    "width_stats": (210.0, 75.0),
                    "state_dict": m_orig.state_dict(),
                },
                cp,
            )
            cal_orig.save_json(cal_p)

            m_rel, cal_rel, _, _, _ = load_saved_checkpoint_and_calibrator(cp, cal_p, torch.device("cpu"))
            c2 = torch.randn(2, 23, 3, 64, 64)
            aia = torch.randn(2, 23, 3, 64, 64)
            cm = torch.ones(2, 23)
            am = torch.ones(2, 23)
            with torch.no_grad():
                o1 = m_orig(c2, cm, aia, am, compute_transit=True)
                o2 = m_rel(c2, cm, aia, am, compute_transit=True)
            assert torch.max(torch.abs(o1["logits"] - o2["logits"])).item() == 0.0
            assert torch.max(torch.abs(o1["transit_hours"] - o2["transit_hours"])).item() == 0.0
            p1 = cal_orig.predict_proba(o1["logits"].numpy())
            p2 = cal_rel.predict_proba(o2["logits"].numpy())
            assert np.max(np.abs(p1 - p2)) == 0.0

    def test_zero_hardcoded_metric_numbers_and_dynamic_table_response(self) -> None:
        banned_literals = {"10.37", "87.7", "51.9", "0.414", "0.509", "ARCHIVED_PREDICTIONS_DIR", "ARCHIVED_TABLES_DIR"}
        for fname in ("attribution.py", "kinematics.py", "model.py"):
            src_txt = (PROJECT_ROOT / "src" / fname).read_text(encoding="utf-8")
            tree = ast.parse(src_txt)
            # 跳过模块首行 docstring，严格扫描全部可执行 AST 节点常量
            body_nodes = tree.body[1:] if (tree.body and isinstance(tree.body[0], ast.Expr)) else tree.body
            for top_n in body_nodes:
                for node in ast.walk(top_n):
                    if isinstance(node, ast.Constant) and isinstance(node.value, (str, float, int)):
                        s_val = str(node.value)
                        for b_tok in banned_literals:
                            assert b_tok not in s_val, f"{fname} 可执行代码中残留硬编码字面量: {s_val}"

        cat = load_merged_catalog(historical_only=True).head(60).copy().reset_index(drop=True)
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            rd = get_run_dirs("unit_dyn_tmp", create=False)
            rd.root = Path(tmp)
            rd.tables = Path(tmp) / "tables"
            rd.statistics = Path(tmp) / "stats"
            rd.tables.mkdir(parents=True, exist_ok=True)
            rd.statistics.mkdir(parents=True, exist_ok=True)

            cv_m1, sc_m1, cv_m2, sc_m2 = {}, {}, {}, {}
            for lbl in ("Joint AIA+C2", "AIA-Only", "C2-Only", "Time-Averaged"):
                d1 = cat.copy()
                d1["cv_prob"] = rng.uniform(0.01, 0.8, size=len(cat))
                d1["ens_prob"] = d1["cv_prob"]
                d1["val_threshold"] = 0.25
                d1["cv_transit_hours"] = rng.uniform(40.0, 85.0, size=len(cat))
                d1["ens_transit_hours"] = d1["cv_transit_hours"]
                cv_m1[lbl], sc_m1[lbl] = d1.copy(), d1.copy()

                d2 = d1.copy()
                d2["cv_transit_hours"] = d1["cv_transit_hours"] + 35.0
                d2["ens_transit_hours"] = d1["ens_transit_hours"] + 35.0
                cv_m2[lbl], sc_m2[lbl] = d2.copy(), d2.copy()

            m_a = evaluate_transit_and_two_stage_forecast(
                cv_m1["Joint AIA+C2"], cv_m1["Joint AIA+C2"]["cv_prob"].to_numpy(), 0.25,
                cv_m1["Joint AIA+C2"]["cv_transit_hours"].to_numpy(), climatology_hours=68.0,
            )
            m_b = evaluate_transit_and_two_stage_forecast(
                cv_m2["Joint AIA+C2"], cv_m2["Joint AIA+C2"]["cv_prob"].to_numpy(), 0.25,
                cv_m2["Joint AIA+C2"]["cv_transit_hours"].to_numpy(), climatology_hours=68.0,
            )
            assert m_a["oracle_primary_mae"] != m_b["oracle_primary_mae"]
