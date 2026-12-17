# Predicting Coronal Mass Ejection Arrival and Transit Time from Joint SDO/AIA and SOHO/LASCO Observations

Companion code, curated wide-angle CME catalog (2010–2026), and archived evaluation outputs for **"Predicting Coronal Mass Ejection Arrival and Transit Time from Joint SDO/AIA and SOHO/LASCO Observations"**.

---

## Overview

This repository provides a clean, minimal, self-contained implementation matching the exact experimental design, model architecture, physical attribution, and observation-window analyses reported in the paper:

- **Dataset:** All **2,542 wide-angle CMEs** (angular width $\ge 120^\circ$; 186 Earth-arriving events, 151 primary ICME drivers, 115 isolated single-source drivers) from August 2010 to June 2026, grouped into **296 eruption clusters** ($\ge 4$-day separation) and chronologically partitioned into an SC24-dominated training/validation epoch (2010 Aug–2021 Dec, including minimum and early SC25 rise after the official 2019 Dec onset; 1,439 events) and an SC25 active/maximum independent test epoch (2022 Jan–2026 Jun; 1,103 events).
- **12-Minute Dual-Source Alignment:** SDO/AIA 193 Å (differential-rotation corrected) and SOHO/LASCO C2 (radial-detrended white-light BDI/RDI) aligned onto a uniform 23-step grid over $[t_0 - 24\text{ min},\, t_0 + 240\text{ min}]$.
- **Two-Stage Forecasting Pipeline:**
  1. **Stage 1 (Earth-Arrival Identification):** Lightweight dual-source 2D CNN + 3-layer causal dilated 1D TCN + low-corona gated modulation (Eq. 2; 152,133 inference parameters) with validation-only prior-shift correction and temperature scaling.
  2. **Stage 2 (Transit-Time Estimation):** Frozen image encoders with in-fold 1D DBM (Eq. 3) LOO ridge calibration and equal-weight non-positive convex regression in $\ln T$ space (Eq. 4).
- **Controlled Verification & Attribution:** Four controlled configurations (`Joint AIA+C2`, `AIA-Only`, `C2-Only`, `Time-Averaged`), optional East–West horizontal flip control (Section 3.4), symmetric Stage-1 & Stage-2 dual-source Integrated Gradients spatiotemporal attribution (Eq. 5; Figures 5a–b & 6), and frozen-weight 0.5–4.0 h observation-window convergence analysis (Figures 5c–d).

---

## Repository Layout

```text
CoroEvoCast/
├── data/
│   ├── catalog.csv                   # 2,542 wide-angle CMEs (labels, sc_split, sc24_inner_fold, cv5_fold)
│   ├── alignment_23step.csv.gz       # 23-step (12-min cadence) dual-source frame pairing audit table
│   └── image_features.csv            # Automated zero-leakage solar image summary statistics & active-disk flags
├── results/
│   ├── predictions/                  # Archived 5-fold CV & SC25 independent predictions for the 4 controlled models
│   └── tables/                       # Table 2 ablations, subgroup/window summaries, 23-step temporal IG curve
├── src/
│   ├── config.py                     # Paths, 23-step time grid, and hyperparameters (Appendix Table A1)
│   ├── preprocess.py                 # LASCO C2 radial-detrended BDI/RDI, Snodgrass (1983) AIA derotation
│   ├── build_dataset.py              # Builds 128x128 float16 23-step tensors from locally cached solar images
│   ├── dataset.py                    # Sequence loader, physics-valid augmentation (N-S flip only), 1:3 sampler
│   ├── model.py                      # Lightweight dual-source causal TCN, gated fusion, log-time transit head
│   ├── calibration.py                # Validation-only prior-shift, temperature scaling, and TSS/HSS threshold
│   ├── metrics.py                    # PR-AUC, ROC-AUC, Brier/BSS, TSS, backside halo POFD, transit MAE/r, bootstrap
│   ├── trainer.py                    # In-fold pretraining, fine-tuning, Stage-2 regression, and evaluation engine
│   ├── run_experiments.py            # CLI to train & evaluate the 4 controlled models (+ optional E-W flip control)
│   ├── evaluate_and_plot.py          # Reproduces Tables 1-2, paired p-values (p <= 0.036), and Figures 2-4
│   ├── attribution_and_windows.py    # Eq. (5) temporal/spatial IG attribution, 0.5-4.0 h windows, Figures 5 & 6
│   └── check_setup.py                # Fast 7-point integrity self-test (152,133 params, zero causal leak, etc.)
├── requirements.txt
└── LICENSE
```

---

## Quick Verification (No Raw FITS Archive Required)

Install dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

Run the 7-point model and data integrity check:

```bash
python -m src.check_setup
```

Reproduce Tables 1–2, paired eruption-cluster bootstrap and Wilcoxon significance tests (paired one-sided $p \le 0.036$), and Figures 2–4 directly from `data/catalog.csv` and `results/predictions/`:

```bash
python -m src.evaluate_and_plot
```

Reproduce observation-window convergence statistics, two-stage dual-source temporal IG attribution summary (Stage 1: 87.7% AIA / 12.3% C2; Stage 2: 51.9% C2 [peak at $t_0 + 48\text{ min}$] / 48.1% AIA), and Figure 5 directly from `results/tables/`:

```bash
python -m src.attribution_and_windows
```

All regenerated figures are saved to `output/figures/`.

---

## Full Reproduction from Solar Observations

Because the 2,542 preprocessed 23-step dual-source tensors (`data/events_npz/*.npz`) occupy ~7.5 GB, raw imagery is excluded from Git. All observations are publicly archived at:

- **SOHO/LASCO C2 Level 0.5 FITS & CDAW CME Catalog:** https://cdaw.gsfc.nasa.gov/CME_list/
- **SDO/AIA 193 Å Level 1.5 FITS:** Stanford JSOC (`aia.lev1_euv_12s`)
- **Near-Earth ICME Catalog:** Richardson & Cane, https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm

Once local calibrated frames are prepared according to `data/alignment_23step.csv.gz`:

```bash
# 1. Build 23-step 128x128 float16 dual-source tensors -> data/events_npz/
python -m src.build_dataset --raw-root /path/to/raw_solar_frames --workers 4

# 2. Train & evaluate the 4 controlled configurations (5-fold eruption-cluster CV & SC24 -> SC25)
python -m src.run_experiments --preload-ram

# (Optional) Include the Parker-spiral East-West horizontal flip control (Section 3.4)
python -m src.run_experiments --include-ew-flip --preload-ram

# 3. Verify freshly trained predictions & regenerate Figures 2-4
python -m src.evaluate_and_plot --prefer-output

# 4. Recompute live Eq. (5) temporal & spatial IG + 0.5-4.0 h windows -> Figures 5 & 6
python -m src.attribution_and_windows --recompute --prefer-output
```

---

## Key Controlled Results Summary

| Configuration | 5-Fold CV PR-AUC | 5-Fold CV Brier (BSS) | Backside Halo POFD | 5-Fold CV Iso MAE (h) | 5-Fold CV Prim MAE (h) | SC25 PR-AUC | SC25 Iso MAE (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.181 | 0.0670 (0.013) | 24.78% | 11.93 | 12.63 | 0.179 | 10.65 |
| `AIA-Only` | 0.354 | 0.0563 (0.170) | 0.00% | 11.27 | 11.97 | 0.460 | 10.20 |
| `Time-Averaged` | 0.308 | 0.0578 (0.148) | 0.44% | 12.67 | 13.65 | 0.351 | 13.05 |
| **`Joint AIA+C2`** | **0.426** | **0.0551 (0.188)** | **0.44%** | **10.41** | **11.25** | **0.509** | **10.37** |

- On full 5-fold eruption-cluster CV ($N = 2,542$), `Joint AIA+C2` outperforms all three controls in both Stage-1 arrival ranking and Stage-2 transit-time accuracy (paired one-sided $p \le 0.036$; two-sided Wilcoxon $p \le 0.014$ vs. `C2-Only` and `Time-Averaged`, $p = 0.071\text{–}0.072$ vs. `AIA-Only`).
- In SC24 → SC25 cross-cycle forward testing, subtracting the systematic inter-cycle mean transit-time offset yields a post-hoc zero-mean diagnostic isolated-event MAE of **9.47 h** ($r = 0.665$).

---

## License

Released under the MIT License (see [LICENSE](LICENSE)). Original solar observations remain subject to NASA/ESA SOHO and NASA SDO data policies.
