# -*- coding: utf-8 -*-
"""
Configuration and controlled experiment specification (config.py).
Defines directory paths, the 12-min (23-step) dual-source time grid,
and hyperparameters matching Section 3 and Appendix Table A1 of the manuscript.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Core directories
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
ARCHIVED_PREDICTIONS_DIR: Path = RESULTS_DIR / "predictions"
ARCHIVED_TABLES_DIR: Path = RESULTS_DIR / "tables"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

# Data files
CATALOG_PATH: Path = DATA_DIR / "catalog.csv"
ALIGNMENT_PATH: Path = DATA_DIR / "alignment_23step.csv.gz"
FEATURES_PATH: Path = DATA_DIR / "image_features.csv"
EVENTS_NPZ_DIR: Path = DATA_DIR / "events_npz"

# Runtime output subdirectories (gitignored)
QC_IMAGES_DIR: Path = OUTPUT_DIR / "qc_images"
CHECKPOINTS_DIR: Path = OUTPUT_DIR / "checkpoints"
LOGS_DIR: Path = OUTPUT_DIR / "logs"
PREDICTIONS_DIR: Path = OUTPUT_DIR / "predictions"
TABLES_DIR: Path = OUTPUT_DIR / "tables"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"

# Optional local source root for build_dataset.py (unused during training/evaluation)
RAW_SOURCE_ROOT: Path = PROJECT_ROOT.parent / "raw_solar_frames"

# Dual-source 12-min time grid: [t0 - 24 min, t0 + 240 min] -> 23 steps
GRID_CENTERS_23: list[int] = list(range(-24, 241, 12))
NUM_STEPS_23: int = 23

# Three-stage temporal slices (early: [-24,+48m], mid: [+60,+144m], late: [+156,+240m])
STAGE_SLICES_23: tuple[slice, slice, slice] = (slice(0, 7), slice(7, 15), slice(15, 23))

# Fixed random seeds for the SC24 -> SC25 independent test (Appendix Table A1)
DEFAULT_SEEDS: list[int] = [42, 1024, 2025, 3407, 7777]

# Balanced 1:3 mini-batch sampling (8 positives + 24 negatives per batch)
BATCH_POS: int = 8
BATCH_NEG: int = 24
BATCH_SIZE: int = BATCH_POS + BATCH_NEG  # 32
BATCH_PRIOR: float = BATCH_POS / float(BATCH_SIZE)  # 0.25


@dataclass
class ExperimentSpec:
    """Configuration for a controlled dual-source or single-source experiment."""

    exp_name: str = "joint_aia_c2"
    modality: str = "dual"                      # "dual" | "c2_only" | "aia_only"
    temporal_arch: str = "causal_tcn"           # "causal_tcn" | "mean_pool" (Time-Averaged control)

    # Spatial and temporal encoder settings (Appendix Table A1)
    img_size: int = 128
    embed_dim: int = 40
    dropout: float = 0.25

    # In-fold training and fine-tuning settings (Appendix Table A1)
    pretrain_epochs: int = 14
    finetune_epochs: int = 28
    patience: int = 8
    lr: float = 8e-4
    weight_decay: float = 2e-4
    aux_c2_weight: float = 0.35
    aux_aia_weight: float = 0.20
    enable_transit_forecast: bool = True

    # Physics-preserving augmentation (N-S flip only; optional E-W flip control from Section 4.2)
    aug_mode: str = "physics_valid"             # "physics_valid" | "ew_flip_control" | "none"
    frame_drop_range: tuple[float, float] = (0.10, 0.20)
    aia_modality_drop_prob: float = 0.08


def ensure_output_dirs() -> None:
    """Ensure standard output subdirectories exist."""
    for d in (DATA_DIR, OUTPUT_DIR, QC_IMAGES_DIR, CHECKPOINTS_DIR, LOGS_DIR, PREDICTIONS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
