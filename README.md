# Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation

Official reproducible codebase, curated 2010–2026 wide-angle CME dataset, 20 five-fold model checkpoints and validation calibrators, out-of-fold Integrated Gradients (IG) attribution outputs, and publication figures for:

> **Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation**

---

## Scientific Focus

From a single Sun–Earth line-of-sight vantage point, white-light coronagraph images (`SOHO/LASCO C2`, $2.2\text{–}6.0\,R_\odot$) suffer from inner-occulter blind spots and front–back full-halo projection degeneracy, whereas full-disk extreme-ultraviolet (EUV) images (`SDO/AIA 193 Å`, $\pm 1.3\,R_\odot$) capture frontside source flares and coronal dimming without tracking outer-corona evolution after liftoff.

Rather than proposing a heavy black-box network, this repository uses a lightweight, symmetric dual-stream spatiotemporal model as a transparent analysis tool to quantify and physically interpret the complementary roles of 12-minute time-aligned `SDO/AIA 193 Å` and `SOHO/LASCO C2` sequences (`[-24 min, +240 min]`, 23 steps relative to LASCO C2 first appearance $t_0$):

1. **Five-Fold Ablation Experiments ($N = 2,542$ wide-angle CMEs, 2010–2026)**: Comparing `C2-Only`, `AIA-Only`, `Time-Averaged`, and `Joint AIA+C2` under 296 eruption-cluster five-fold cross-validation (`186` Earth-arriving members, `7.32%` base rate; `151` primary arrivals = `115` isolated + `36` multi-candidate; zero manual CDAW $V_0$ or angular width at test inference).
2. **Physical Attribution & Independent Kinematic Verification**: Out-of-fold 20-step Integrated Gradients across all `186` arriving CMEs (median completeness residuals `1.32%` for arrival prediction and `1.75%` for transit-time estimation), paired with independent Spearman/Mann–Whitney $U$ checks of the outer-corona attribution centroid $t_{\mathrm{C2}}^{\mathrm{IG}}$ against uninput NASA CDAW $V_0$, angular width, observed transit time $T$, and minimum $Dst$.
3. **Post-Eruption Time Windows (`0.5–4.0 h`) & Spatial Error Audits**: Strict exposure-timestamp cutoffs (`zero_mask`) verifying when each instrument supplies forecast skill, plus pixel-level spatial attribution maps and a complete audit of all `232` routine-threshold false positives.

---

## Key Results Summary

### Five-Fold Cross-Validation Ablations (Table 2, $N = 2,542$)

| Configuration | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ | Isolated / Primary MAE (h) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.652 | 0.181 | +0.013 | 31.1% (69/222) | 12.02 / 12.67 |
| `AIA-Only` | 0.858 | 0.354 | +0.170 | 1.8% (4/222) | 11.29 / 12.01 |
| `Time-Averaged` | 0.841 | 0.351 | +0.176 | **1.4% (3/222)** | 11.01 / 11.75 |
| **`Joint AIA+C2`** | **0.862** | **0.426\*** | **+0.188** | **1.4% (3/222)** | **10.57 / 11.35** |

- **\*Statistical Significance (10,000-iteration paired eruption-cluster bootstrap)**: `Joint AIA+C2` significantly improves Arrival `PR-AUC` over `C2-Only` ($+0.245,\ p < 0.001$), `AIA-Only` ($+0.072,\ p = 0.005$), and `Time-Averaged` ($+0.075,\ p = 0.045$), lifts top-40 alert precision to **77.5% (31/40)** (vs. 50.0% `AIA-Only` and 42.5% `Time-Averaged`), eliminates **95.7%** of NASA CDAW confirmed strict backside full-halo false alarms (`31.1% → 1.4%`), and lowers isolated / primary transit-time `MAE` below `C2-Only` by `1.45 h` ($p = 0.019$) / `1.32 h` ($p = 0.014$) and below catalog-driven 1D DBM (`14.95 h`) by over `4.38 h`.
- **Physical Attribution**: Temporal IG shifts from **92.8% `SDO/AIA 193 Å`** (`7.2%` `LASCO C2`) in arrival screening to **33.4% `SOHO/LASCO C2`** (`66.6%` `AIA`) in transit-time estimation—a **4.7×** outer-corona share increase peaking at $t_0 + 48\text{ min}$. The outer-corona attribution centroid $t_{\mathrm{C2}}^{\mathrm{IG}}$ tracks uninput CDAW initial speed $V_0$ ($\rho = -0.524,\ p = 1.6 \times 10^{-14}$), shifting **15.6 min earlier** for fast arrivals ($T < 50\text{ h}$, median $t_0 + 90.0\text{ min}$) than slow arrivals ($T > 80\text{ h}$, median $t_0 + 105.6\text{ min}$, $p = 9.9 \times 10^{-4}$).
- **Post-Eruption Time Windows & False-Positive Audit**: At `0.5 h`, `AIA 193 Å` delivers `+0.226` `PR-AUC` gain over white light ($p < 0.001$); by `1.5 h` and `2.0 h`, `Joint AIA+C2` (`PR-AUC` `0.402`, isolated `MAE` `10.99 h`) surpasses full `4.0 h` `AIA-Only` and `C2-Only` on both tasks. Among all `232` routine false positives, **97.4% (226/232)** show genuine frontside EUV activity, **1.3% (3/232)** are strict backside full halos, and **70.3% (163/232)** are partial halos (`120°–359°`).

---

## Repository Structure

```text
CoroEvoCast/
├── configs/
│   ├── frozen_training_config.json         # Locked 5-fold training, calibration & IG attribution config
│   ├── frozen_stage2_spec.json             # In-fold transit-time regression scheme comparison & lock
│   ├── catalog_matching_config.json        # CDAW/RC pairing (+/-90 min) & 23-step alignment settings
│   └── exp_config.json                     # Master catalog builder configuration
├── data/
│   ├── catalog.csv                         # 2,542 wide-angle CMEs (296 eruption clusters, 5-fold assignments)
│   ├── cdaw_halo_external_sources.csv      # 610/610 matched NASA CDAW Halo CME official source verification
│   ├── raw_cdaw_halo.html                  # Archived NASA CDAW Halo CME table for offline verification
│   ├── rc_matching_audit.csv               # Richardson & Cane ICME nearest-neighbor matching audit
│   ├── alignment_23step.csv.gz             # 23-step (12-min) dual-source frame pairing & exposure timestamps
│   └── image_features.csv                  # Zero-leakage solar disk & coronagraph image statistics
├── output/formal_final/
│   ├── checkpoints/                        # All 20 five-fold model weights (.pt) + 20 calibrators (.json)
│   ├── predictions/                        # Official 5-fold out-of-fold prediction CSVs (4 ablation models)
│   ├── statistics/                         # 10,000-iteration paired cluster-bootstrap summary JSON
│   ├── attribution/                        # 186-positive OOF IG tensors (.npz), completeness, kinematics & Fig 6 audit
│   ├── tables/                             # Table 1, Table 2, 5-fold ridge weights, 23-step IG & 0.5-4.0 h windows
│   └── figures/                            # Publication-ready 450-DPI Figures 1-6 (.png and .pdf)
├── scripts/
│   ├── verify_release_reproducibility.py   # Out-of-the-box verifier for catalog, 20 models, Tables 1-2, IG & windows
│   ├── compute_cv5_attribution_and_windows.py  # Pure 5-fold OOF IG, kinematic correlations, windows & table builder
│   ├── reproduce_paper_figures.py          # Portable 450-DPI figure regenerator (Figs 2-5 offline; Fig 6 with NPZ)
│   ├── audit_catalog_and_cdaw_halo.py      # Offline catalog, 610/610 NASA Halo & zero-overlap 5-fold audit
│   ├── step0_build_master_catalog.py       # Master wide-angle CME & Richardson-Cane pairing builder
│   └── run_unit_guards_stdlib.py           # Zero-dependency automated unit-guard runner
├── src/                                    # Core preprocessing, dual-stream causal network, calibration, training & IG
├── tests/
│   └── test_vfinal_guards.py               # Automated methodological, permutation-invariance & causality unit tests
├── requirements.txt
└── LICENSE
```

---

## Quick Offline Verification (No 7.5 GB Image Cache Required)

Install Python 3.10+ dependencies:

```bash
pip install -r requirements.txt
```

1. **Verify all manuscript numbers, 20 five-fold checkpoints & calibrators, 7-D ridge weights, Table 2, 186-positive IG shares & $t_{\mathrm{C2}}^{\mathrm{IG}}$ correlations, 0.5–4.0 h windows, and 232 false-positive breakdown**:

```bash
python scripts/verify_release_reproducibility.py
```

2. **Run methodological, permutation-invariance, and exposure-causality unit guards**:

```bash
python scripts/run_unit_guards_stdlib.py
```

3. **Run the offline dataset, 610/610 NASA CDAW Halo backside, and five-fold isolation audit**:

```bash
python scripts/audit_catalog_and_cdaw_halo.py
```

4. **Recompute Tables 1–2, 5-fold standardized ridge weights, and $t_{\mathrm{C2}}^{\mathrm{IG}}$ kinematic correlations (add `--recompute-bootstrap` to re-run all 10,000 cluster-bootstrap iterations)**:

```bash
python scripts/compute_cv5_attribution_and_windows.py --mode tables_and_stats
```

5. **Regenerate publication 450-DPI Figures 2–5 offline directly from tracked CSV/JSON/NPZ files**:

```bash
python scripts/reproduce_paper_figures.py --out-dir output/reproduced_figures
```

---

## Full End-to-End Reproduction from Raw Solar Images

Because the 2,542 preprocessed 23-step dual-source tensors (`data/events_npz/*.npz`, `23 × 3 × 128 × 128` float16 per instrument) occupy ~7.5 GB, raw imagery is excluded from Git and can be constructed from public solar archives:
- **SOHO/LASCO C2 Level 0.5 FITS & CDAW CME / Halo Catalogs**: https://cdaw.gsfc.nasa.gov/CME_list/
- **SDO/AIA 193 Å (`aia.synoptic` & `aia.lev1_euv_12s`)**: Stanford JSOC (http://jsoc.stanford.edu/)
- **Near-Earth ICME Catalog**: Richardson & Cane (https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm)

Once raw frames are staged per `data/alignment_23step.csv.gz` (or `CORO_EVENTS_NPZ_DIR` points to an existing `events_npz` directory):

```bash
# 1. Build 2,542 co-aligned 23-step 128x128 float16 dual-source tensors -> data/events_npz/
python -m src.build_dataset --raw-root /path/to/raw_solar_frames --workers 4

# 2. Train all 4 ablation configurations x 5 folds (20 checkpoints + 20 calibrators)
python -m src.run_experiments --phase train_cv5 --run-id formal_final --use-frozen-config --preload-ram

# 3. Recompute 5-fold OOF 186-positive Temporal IG (m=20), 0.5-4.0 h strict windows & 10,000-iter bootstrap
python scripts/compute_cv5_attribution_and_windows.py --mode full --m-steps-ig 20 --n-boot 10000

# 4. Regenerate Figures 2-6 (including pixel-level spatial IG heatmaps in Figure 6)
python scripts/reproduce_paper_figures.py --with-fig6
```

---

## License

Released under the MIT License (see [LICENSE](LICENSE)). Original solar images and event catalogs remain subject to NASA/ESA SOHO, NASA SDO, NASA CDAW Data Center, and Richardson & Cane data policies.
