# Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation

Official reproducible codebase, curated 2010–2026 wide-angle CME dataset, five-fold cross-validation and chronological forward-validation model checkpoints/calibrators (`40` checkpoints + `40` calibrators), out-of-fold Integrated Gradients (IG) attribution outputs, and publication figures for:

> **Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation**

---

## Scientific Focus

From a single Sun–Earth line-of-sight vantage point, white-light coronagraph images (`SOHO/LASCO C2`, $2.2\text{–}6.0\,R_\odot$) suffer from inner-occulter blind spots and front–back full-halo projection degeneracy, whereas full-disk extreme-ultraviolet (EUV) images (`SDO/AIA 193 Å`, $\pm 1.3\,R_\odot$) capture frontside source flares and coronal dimming without reflecting outer-corona propagation after liftoff.

Rather than proposing a heavy black-box network, this repository uses a lightweight (~158k parameters), symmetric dual-stream spatiotemporal model as a transparent analysis tool to quantify and physically attribute the complementary roles of 12-minute time-aligned `SDO/AIA 193 Å` and `SOHO/LASCO C2` sequences (`[-24 min, +240 min]`, 23 steps relative to LASCO C2 first appearance $t_0$):

1. **Five-Fold Eruption-Cluster Ablations & Chronological Forward Validation ($N = 2,542$ wide-angle CMEs, 2010–2026)**: Comparing `C2-Only`, `AIA-Only`, `Time-Averaged`, and `Joint AIA+C2` under 296 eruption-cluster five-fold cross-validation (`186` Earth-arriving members, `7.32%` base rate; `151` representative arrivals = `115` isolated + `36` multi-candidate; zero manual CDAW $V_0$ or angular width at test inference), paired with chronological forward validation (`2010–2021` train/val, $N = 1,439$, `208` clusters $\rightarrow$ `2022–2026` Solar Cycle 25 active-phase test, $N = 1,103$, `88` clusters, zero boundary cluster overlap) and same-fold summary-feature (`LR` / `GBM`) and catalog-$V_0$ reference baselines.
2. **Cross-Task Physical Attribution & Out-of-Fold Kinematic Verification**: Out-of-fold 20-step Integrated Gradients across all `186` arriving CMEs (median completeness residuals `1.32%` for arrival prediction and `1.75%` for the 64-D neural transit-time encoder pathway), combined with Spearman and partial-rank checks of the continuous outer-corona attribution centroid $t_{\mathrm{C2}}^{\mathrm{IG}}$ against unseen NASA CDAW $V_0$ across all `186` members, `151` representative arrivals, and `115` isolated arrivals.
3. **Strict Exposure-Timestamp Cutoff Windows (`0.5–4.0 h`) & Spatial Error Audits**: Causally truncated inference (`zero_mask`, with all online geometric descriptors recomputed strictly from valid frames $\le t_{\mathrm{cut}}$, zero post-cutoff leakage) evaluating how early EUV screening and outer-corona tracking relay across lead times, alongside pixel-level spatial IG maps and audits of all `232` routine false positives and `10` missed intense geomagnetic storms ($Dst \le -100\text{ nT}$).

---

## Key Results Summary

### 1. Five-Fold Cross-Validation Ablations (Table 2, $N = 2,542$)

| Configuration | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ | Isolated / Representative MAE (h) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.652 | 0.181 | +0.013 | 31.1% (69/222) | 12.02 / 12.67 |
| `AIA-Only` | 0.858 | 0.354 | +0.170 | 1.8% (4/222) | 11.29 / 12.01 |
| `Time-Averaged` | 0.841 | 0.351 | +0.176 | **1.4% (3/222)** | 11.01 / 11.75 |
| **`Joint AIA+C2`** | **0.862** | **0.426\*** | **+0.188** | **1.4% (3/222)** | **10.57 / 11.35** |

- **Arrival Screening & Ranking**: Configurations incorporating EUV images cut strict backside full-halo false alarms by **94.2%–95.7%** (`31.1%` in `C2-Only` $\rightarrow$ `1.8%` in `AIA-Only` and `1.4%` in `Joint AIA+C2`). Adding `LASCO C2` sequences leaves single-threshold `TSS` (`0.477` vs. `0.504`, $p = 0.324$) and `BSS` (`+0.188` vs. `+0.170`, $p = 0.197$) comparable, while significantly improving full-threshold `PR-AUC` to **0.426** over `C2-Only` ($+0.245,\ p < 0.001$), `AIA-Only` ($+0.072,\ p = 0.005$), and `Time-Averaged` ($+0.075,\ p = 0.045$), exceeding same-fold summary-feature Logistic Regression (`0.349`) and Gradient Boosting (`0.372`), and lifting top-40 candidate precision to **77.5% (31/40)**. The `PR-AUC` gain over `AIA-Only` remains positive after excluding all 315 backside/`90b` events (`0.429` vs. `0.359`, 95% CI `[+0.020, +0.112]`).
- **Transit-Time Estimation**: With zero manual catalog inputs at test inference, `Joint AIA+C2` reaches **10.57 / 11.35 h** isolated / representative `MAE` (`13.85 h` across the `36` multi-candidate representative events)—significantly outperforming `C2-Only` (`-1.45 / -1.32 h`, $p = 0.019 / 0.014$) and matching in-fold LOO manual catalog-$V_0$ ridge regression (`10.66 / 11.17 h`, vs. `14.70 / 15.77 h` fold-mean climatology and `14.95 / 15.30 h` fixed-parameter 1D DBM). Relative to `AIA-Only` (`11.29 h`, full-sample difference `-0.72 h`, $p = 0.147$), the outer-corona gain exhibits marked regime heterogeneity, concentrating in long-transit events ($T > 80\text{ h}$, `19/25` = `76.0%` improved: `20.96 → 16.98 h`, mean `-3.99 h`, median `-4.53 h`, `+4.17 h` larger reduction than $T \le 80\text{ h}$ events, 95% CI `[+1.56, +6.67] h`).

### 2. Chronological Forward Validation (`2010–2021` Train/Val $\rightarrow$ `2022–2026` SC25 Active-Phase Test, $N = 1,103$)

| Configuration | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ | Isolated ($n=36$) / Rep. ($n=65$) MAE (h) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.661 | 0.179 | +0.033 | 29.4% (20/68) | 10.66 / 12.96 |
| `AIA-Only` | 0.874 | 0.460 | +0.208 | 7.4% (5/68) | 10.24 / 11.66 |
| `Time-Averaged` | 0.873 | **0.526** | +0.220 | **5.9% (4/68)** | **10.23** / 12.59 |
| `Joint AIA+C2` | **0.875** | 0.509 | **+0.225** | 10.3% (7/68) | 10.33 / 12.24 |

- Cross-height dual-source ranking complementarity remains directionally consistent under forward extrapolation (`Joint` `0.509` vs. `C2-Only` `0.179`, $p < 0.001$; vs. `AIA-Only` `0.460`, $p = 0.077$, and `0.525` vs. `0.475` after excluding backside/`90b` events, $N = 964$), while converging with dual-source `Time-Averaged` (`0.509` vs. `0.526`, $p = 0.346$) under halved historical training positives (`92` members) and elevated solar-maximum multi-CME overlap (`44.6%`).

### 3. Physical Attribution, Cutoff Windows & Error Boundaries

- **Cross-Task Attribution & Out-of-Fold Kinematic Consistency**: Internal neural attribution shifts from **92.8% `SDO/AIA 193 Å`** (`7.2%` `LASCO C2`) in arrival prediction to **33.4% `SOHO/LASCO C2`** (`66.6%` `AIA`; outer-fold range `12.0%–47.1%`, median `44.6%`) in the transit-time encoder pathway. Across unseen out-of-fold events (Figure 5b inset), the continuous outer-corona attribution centroid $t_{\mathrm{C2}}^{\mathrm{IG}}$ shifts systematically earlier for faster CMEs across all `186` members ($\rho = -0.524,\ p = 1.6 \times 10^{-14}$), `151` representative arrivals ($\rho = -0.555,\ p = 1.5 \times 10^{-13}$), and `115` isolated arrivals ($\rho = -0.596,\ p = 2.2 \times 10^{-12}$), remaining highly significant after controlling for valid-frame or raw white-light positive brightness centroids ($\rho_{\mathrm{partial}} = -0.527$ and $-0.364$).
- **Cutoff Windows & Single-Viewpoint Boundaries**: At `0.5 h`, `AIA-Only` (`0.329`) and `Joint` (`0.316`) deliver `+0.239` and `+0.226` `PR-AUC` gains over `C2-Only` (`0.090`, $p < 0.001$) and cut strict backside false alarms from `17.2%` to `0.9%–2.3%`; by `1.5–2.0 h`, `Joint AIA+C2` (`PR-AUC = 0.402`, isolated `MAE = 10.99 h`) approaches full `4.0 h` single-source performance (`4.0 h` `AIA-Only`: `0.356`, `11.29 h`; `4.0 h` same-window `PR-AUC` gain satisfies $p_{\mathrm{Holm}} = 0.042$). Among `232` routine false positives, **97.4% (226/232)** accompany genuine frontside EUV activity (`1.4%` strict backside, `8.8%` partial-halo, and `23.6%` non-backside full-halo within-group FA rates).

---

## Repository Structure

```text
CoroEvoCast/
├── configs/
│   ├── frozen_training_config.json         # Locked 5-fold & forward training, calibration & IG config
│   └── catalog_matching_config.json        # CDAW/RC pairing (+/-90 min), splits & 23-step alignment policy
├── data/
│   ├── catalog.csv                         # 2,542 wide-angle CMEs (296 eruption clusters, 5-fold & forward tags)
│   ├── splits/                             # Historical 2010-2021 (N=1,439) & forward 2022-2026 (N=1,103) splits
│   ├── cdaw_halo_external_sources.csv      # 610/610 matched NASA CDAW Halo CME official source verification
│   ├── raw_cdaw_halo.html                  # Archived NASA CDAW Halo CME table for offline verification
│   ├── rc_matching_audit.csv               # Richardson & Cane ICME (+/-90 min) matching audit
│   ├── alignment_23step.csv.gz             # 23-step (12-min) dual-source frame pairing & exposure timestamps
│   └── image_features.csv                  # Per-event disk & coronagraph summary descriptors for simple baselines
├── output/formal_final/
│   ├── checkpoints/                        # 20 five-fold CV + 20 chronological forward-test models (.pt + .json)
│   ├── predictions/                        # 4 five-fold OOF CSVs (N=2,542) + 4 forward-test CSVs (N=1,103)
│   ├── statistics/                         # Paired cluster-bootstrap significance JSON
│   ├── attribution/                        # 186-positive OOF IG tensors (.npz), completeness, kinematics & Fig 6 audit
│   ├── tables/                             # Tables 1-2, forward comparison, 23-step IG & 0.5-4.0 h cutoff windows
│   └── figures/                            # Publication-ready 450-DPI Figures 1-6 (.png and .pdf)
├── scripts/
│   ├── verify_release_reproducibility.py   # 8-part out-of-the-box verifier for all manuscript numbers & models
│   ├── compute_cv5_attribution_and_windows.py  # 5-fold OOF IG, kinematic correlations, windows & table builder
│   ├── reproduce_paper_figures.py          # Portable 450-DPI figure regenerator (Figs 2-5 offline; Fig 6 with NPZ)
│   ├── audit_catalog_and_cdaw_halo.py      # Offline catalog, 610/610 NASA Halo & zero-overlap partition audit
│   ├── step0_build_master_catalog.py       # Master wide-angle CME & Richardson-Cane pairing builder
│   └── run_unit_guards_stdlib.py           # Zero-dependency automated unit-guard runner (11 offline + 13 raw-NPZ tests)
├── src/                                    # Modular preprocessing, dual-stream causal model, kinematics, calibration & IG
├── tests/
│   └── test_vfinal_guards.py               # Automated fairness, isolation, IG parity & exposure-causality tests
├── requirements.txt
└── LICENSE
```

---

## Quick Offline Verification (No 7.5 GB Image Cache Required)

Install Python 3.10+ dependencies:

```bash
pip install -r requirements.txt
```

1. **Verify 100% of manuscript claims across 8 automated checks (dataset & boundary isolation, all 40 checkpoints & calibrators, Table 2 & reference baselines, chronological forward test, 186/151/115 $t_{\mathrm{C2}}^{\mathrm{IG}}$ correlations, 0.5–4.0 h Holm-adjusted windows & adversarial zero-leakage causality, 232 false positives & 10 missed storms)**:

```bash
python scripts/verify_release_reproducibility.py
```

2. **Run methodological, permutation-invariance, and exposure-causality unit guards**:

```bash
python scripts/run_unit_guards_stdlib.py
```

3. **Run the offline dataset, 610/610 NASA CDAW Halo backside, and partition isolation audit**:

```bash
python scripts/audit_catalog_and_cdaw_halo.py
```

4. **Recompute Tables 1–2 and $t_{\mathrm{C2}}^{\mathrm{IG}}$ kinematic correlations**:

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

```bash
# 1. Build 2,542 co-aligned 23-step 128x128 float16 dual-source tensors -> data/events_npz/
python -m src.build_dataset --raw-root /path/to/raw_solar_frames --workers 4

# 2. Train all 4 ablation configurations (5-fold CV + 2010-2021 chronological forward validation)
python -m src.run_experiments --phase train_cv5 --run-id formal_final --use-frozen-config --preload-ram

# 3. Recompute 5-fold OOF 186-positive Temporal IG (m=20), 0.5-4.0 h strict windows & 10,000-iter bootstrap
python scripts/compute_cv5_attribution_and_windows.py --mode full --m-steps-ig 20 --n-boot 10000

# 4. Regenerate Figures 2-6 (including pixel-level spatial IG heatmaps in Figure 6)
python scripts/reproduce_paper_figures.py --with-fig6
```

---

## License

Released under the MIT License (see [LICENSE](LICENSE)). Original solar images and event catalogs remain subject to NASA/ESA SOHO, NASA SDO, NASA CDAW Data Center, and Richardson & Cane data policies.
