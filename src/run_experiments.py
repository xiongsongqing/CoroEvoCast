# -*- coding: utf-8 -*-
"""
Run the controlled experiments reported in the manuscript (run_experiments.py).

Trains and evaluates ONLY the four controlled configurations analyzed in Table 2:
  1. Joint AIA+C2  (joint_aia_c2)  : Dual-source 12-min causal sequences
  2. C2-Only       (c2_only)       : Outer-corona SOHO/LASCO C2 only
  3. AIA-Only      (aia_only)      : Low-corona SDO/AIA 193 A only
  4. Time-Averaged (time_averaged) : Dual-source unordered frame-mean control

Optionally includes the Parker-spiral East-West flip control (--include-ew-flip)
reported in Section 4.2. Requires local 23-step image tensors in data/events_npz/.
"""

from __future__ import annotations

import argparse
import time

from src.config import DEFAULT_SEEDS, EVENTS_NPZ_DIR, ExperimentSpec, ensure_output_dirs
from src.dataset import CMESequenceDataset
from src.trainer import load_merged_catalog, run_deep_experiment


def get_controlled_specs(include_ew_flip: bool = False) -> list[tuple[str, ExperimentSpec]]:
    """Return the controlled physical experiment specifications reported in Table 2."""
    specs: list[tuple[str, ExperimentSpec]] = [
        (
            "Joint AIA+C2",
            ExperimentSpec(
                exp_name="joint_aia_c2",
                modality="dual",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.08,
            ),
        ),
        (
            "C2-Only",
            ExperimentSpec(
                exp_name="c2_only",
                modality="c2_only",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.0,
            ),
        ),
        (
            "AIA-Only",
            ExperimentSpec(
                exp_name="aia_only",
                modality="aia_only",
                temporal_arch="causal_tcn",
                aia_modality_drop_prob=0.0,
            ),
        ),
        (
            "Time-Averaged",
            ExperimentSpec(
                exp_name="time_averaged",
                modality="dual",
                temporal_arch="mean_pool",
                aia_modality_drop_prob=0.08,
            ),
        ),
    ]
    if include_ew_flip:
        specs.append(
            (
                "Joint AIA+C2 (w/ E-W Flip)",
                ExperimentSpec(
                    exp_name="ew_flip_control",
                    modality="dual",
                    temporal_arch="causal_tcn",
                    aug_mode="ew_flip_control",
                    aia_modality_drop_prob=0.08,
                ),
            )
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the four controlled dual-/single-source CME forecasting models."
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated subset of exp_names to run, or 'all' (default).",
    )
    parser.add_argument(
        "--schemes",
        type=str,
        default="cv5,sc25",
        help="Evaluation schemes: cv5 (full 296-cluster 5-fold CV) and/or sc25 (SC24->SC25 independent test).",
    )
    parser.add_argument("--include-ew-flip", action="store_true", help="Also run the E-W horizontal flip control.")
    parser.add_argument("--preload-ram", action="store_true", help="Preload all 2,542 float16 sequences into RAM/VRAM.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions in output/predictions/.")
    args = parser.parse_args()

    ensure_output_dirs()
    n_npz = len(list(EVENTS_NPZ_DIR.glob("*.npz"))) if EVENTS_NPZ_DIR.exists() else 0
    if n_npz < 2542:
        raise FileNotFoundError(
            f"Expected 2,542 event tensors in {EVENTS_NPZ_DIR}, found {n_npz}. "
            "Build data/events_npz/ with `python -m src.build_dataset` first, or verify metrics directly "
            "from archived predictions using `python -m src.evaluate_and_plot`."
        )

    cat_df = load_merged_catalog()
    schemes = tuple(s.strip().lower() for s in args.schemes.split(",") if s.strip())
    all_specs = get_controlled_specs(include_ew_flip=args.include_ew_flip)
    if args.models.strip().lower() != "all":
        want = {x.strip() for x in args.models.split(",") if x.strip()}
        all_specs = [(lbl, sp) for lbl, sp in all_specs if sp.exp_name in want or lbl in want]

    t0 = time.time()
    print("=" * 88, flush=True)
    print(f"Dual-Source CME Forecasting | N={len(cat_df):,} events | Schemes={schemes}", flush=True)
    print("=" * 88, flush=True)

    if args.preload_ram:
        _ = CMESequenceDataset(df=cat_df, is_train=False, img_size=128, preload_in_ram=True)

    for lbl, sp in all_specs:
        print(f"\n>>> Running [{lbl}] ({sp.exp_name}) ...", flush=True)
        run_deep_experiment(
            spec=sp,
            catalog_df=cat_df,
            schemes=schemes,
            seeds=DEFAULT_SEEDS,
            preload_in_ram=args.preload_ram,
            overwrite=args.overwrite,
        )

    print(f"\nAll selected experiments completed in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
