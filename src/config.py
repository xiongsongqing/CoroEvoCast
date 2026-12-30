# -*- coding: utf-8 -*-
"""
Global paths, 23-step 12-minute temporal grid, and controlled ablation configuration (src/config.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
CONFIGS_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_ROOT = PROJECT_ROOT / "output"

CATALOG_PATH = DATA_DIR / "catalog.csv"
HISTORICAL_SC24_CATALOG = SPLITS_DIR / "catalog_historical_sc24.csv"
CHRONO_SC25_CATALOG = SPLITS_DIR / "catalog_chronological_sc25.csv"
ALIGNMENT_PATH = DATA_DIR / "alignment_23step.csv.gz"
FEATURES_PATH = DATA_DIR / "image_features.csv"
RC_AUDIT_PATH = DATA_DIR / "rc_matching_audit.csv"
EXT_HALO_PATH = DATA_DIR / "cdaw_halo_external_sources.csv"

FROZEN_TRAINING_CONFIG_PATH = CONFIGS_DIR / "frozen_training_config.json"


def resolve_events_npz_dir() -> Path:
    """Resolve the local 2,542-event tensor cache directory via CORO_EVENTS_NPZ_DIR or data/events_npz."""
    env_p = os.environ.get("CORO_EVENTS_NPZ_DIR", "").strip()
    if env_p:
        return Path(env_p)
    return DATA_DIR / "events_npz"


EVENTS_NPZ_DIR = resolve_events_npz_dir()

# 23 步 12 分钟统一时间轴（相对于 LASCO C2 首现时刻 t0，单位：分钟，[-24, +240]）
GRID_CENTERS_23: list[int] = [-24 + 12 * k for k in range(23)]
NUM_TIME_STEPS: int = 23
IMG_SIZE: int = 128

# 六档严格真实曝光观测窗口（单位：分钟 / 小时）
STRICT_WINDOW_MINUTES: list[float] = [30.0, 60.0, 90.0, 120.0, 180.0, 240.0]
STRICT_WINDOW_HOURS: list[float] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

# 固定 5 组随机种子（对应历史期 5 折内部验证与后期集成）
DEFAULT_SEEDS: tuple[int, ...] = (42, 1024, 2025, 3407, 7777)

# 1:3 类别平衡小批量采样参数（8 正例 + 24 负例 = 32）
BATCH_POS: int = 8
BATCH_NEG: int = 24
BATCH_SIZE_EVAL: int = 64

CORE_FOUR_MODELS: list[tuple[str, str]] = [
    ("Joint AIA+C2", "joint_aia_c2"),
    ("AIA-Only", "aia_only"),
    ("C2-Only", "c2_only"),
    ("Time-Averaged", "time_averaged"),
]


@dataclass
class RunDirectories:
    """单次运行（按 run_id 隔离）的标准输出目录集合。"""

    run_id: str
    root: Path
    checkpoints: Path
    features: Path
    predictions: Path
    statistics: Path
    attribution: Path
    figures: Path
    tables: Path
    logs: Path


def get_run_dirs(run_id: str = "formal_final", create: bool = True) -> RunDirectories:
    """获取并按需创建指定 run_id 的隔离输出目录。"""
    r_root = OUTPUT_ROOT / run_id
    rd = RunDirectories(
        run_id=run_id,
        root=r_root,
        checkpoints=r_root / "checkpoints",
        features=r_root / "features",
        predictions=r_root / "predictions",
        statistics=r_root / "statistics",
        attribution=r_root / "attribution",
        figures=r_root / "figures",
        tables=r_root / "tables",
        logs=r_root / "logs",
    )
    if create:
        for p in (
            rd.root,
            rd.checkpoints,
            rd.features,
            rd.predictions,
            rd.statistics,
            rd.attribution,
            rd.figures,
            rd.tables,
            rd.logs,
            CONFIGS_DIR,
        ):
            p.mkdir(parents=True, exist_ok=True)
    return rd


@dataclass
class ExperimentSpec:
    """
    Controlled ablation configuration across the four model variants:
      - joint_aia_c2  : modality='dual',     temporal_arch='causal_tcn'
      - c2_only       : modality='c2_only',  temporal_arch='causal_tcn'
      - aia_only      : modality='aia_only', temporal_arch='causal_tcn'
      - time_averaged : modality='dual',     temporal_arch='mean_pool'
    """

    exp_name: str = "joint_aia_c2"
    modality: str = "dual"
    temporal_arch: str = "causal_tcn"
    z_dim: int = 64
    tcn_layers: int = 3
    dropout: float = 0.25
    aia_modality_drop_prob: float = 0.08
    aug_mode: str = "ns_flip"
    frame_drop_min: float = 0.10
    frame_drop_max: float = 0.20

    # Model & validation options
    use_c2_fallback_summary: bool = True
    c2_aux_enabled: bool = True
    aia_aux_mode: str = "temporal_order"
    threshold_mode: str = "discrete_tss_hss"
    stage2_mode: str = "drag_constrained_ridge"
    window_cutoff_pad: str = "zero_mask"

    # 训练预算（4组严格一致）
    pretrain_epochs: int = 14
    finetune_epochs: int = 28
    patience: int = 8
    lr: float = 8.0e-4
    weight_decay: float = 2.0e-4

    def to_dict(self) -> dict:
        return asdict(self)


def build_four_core_specs(
    use_c2_fallback_summary: bool = True,
    aia_aux_mode: str = "temporal_order",
    threshold_mode: str = "discrete_tss_hss",
    stage2_mode: str = "drag_constrained_ridge",
    window_cutoff_pad: str = "zero_mask",
    pretrain_epochs: int = 14,
    finetune_epochs: int = 28,
    patience: int = 8,
    dropout: float = 0.25,
    lr: float = 8.0e-4,
    weight_decay: float = 2.0e-4,
    frame_drop_min: float = 0.10,
    frame_drop_max: float = 0.20,
) -> list[tuple[str, ExperimentSpec]]:
    """生成训练预算、输入定义与辅助监督完全公平对齐的四组核心模型配置。"""
    common = dict(
        use_c2_fallback_summary=use_c2_fallback_summary,
        threshold_mode=threshold_mode,
        stage2_mode=stage2_mode,
        window_cutoff_pad=window_cutoff_pad,
        pretrain_epochs=pretrain_epochs,
        finetune_epochs=finetune_epochs,
        patience=patience,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        frame_drop_min=frame_drop_min,
        frame_drop_max=frame_drop_max,
    )
    ta_aux = "none" if aia_aux_mode == "none" else "unordered_disk_amp"
    return [
        (
            "Joint AIA+C2",
            ExperimentSpec(
                exp_name="joint_aia_c2",
                modality="dual",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.08,
                aia_aux_mode=aia_aux_mode,
                **common,
            ),
        ),
        (
            "C2-Only",
            ExperimentSpec(
                exp_name="c2_only",
                modality="c2_only",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.0,
                aia_aux_mode=aia_aux_mode,
                **common,
            ),
        ),
        (
            "AIA-Only",
            ExperimentSpec(
                exp_name="aia_only",
                modality="aia_only",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.0,
                aia_aux_mode=aia_aux_mode,
                **common,
            ),
        ),
        (
            "Time-Averaged",
            ExperimentSpec(
                exp_name="time_averaged",
                modality="dual",
                temporal_arch="mean_pool",
                aia_modality_drop_prob=0.08,
                aia_aux_mode=ta_aux,
                **common,
            ),
        ),
    ]
