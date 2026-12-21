# Evaluating the Contributions of SDO/AIA and SOHO/LASCO Observations to Coronal Mass Ejection Arrival and Transit Time Prediction

Official reproducible codebase, curated 2010–2026 wide-angle CME dataset, 40 trained model checkpoints & validation calibrators, and statistical/attribution outputs for:

> **Evaluating the Contributions of SDO/AIA and SOHO/LASCO Observations to Coronal Mass Ejection Arrival and Transit Time Prediction**

---

## Scientific Scope

From a single Sun–Earth line-of-sight vantage point, white-light coronagraphs (`SOHO/LASCO C2`, $2.2\text{–}6.0\,R_\odot$) suffer from occulter blind spots and front–back full-halo projection degeneracy, whereas full-disk extreme-ultraviolet imagers (`SDO/AIA 193 Å`, $\pm 1.3\,R_\odot$) resolve frontside source activity (flares, EUV waves, and coronal dimming) without tracking outer-corona radial expansion.

This repository evaluates the complementary contributions and physical boundaries of 12-minute time-aligned `SDO/AIA 193 Å` and `SOHO/LASCO C2` sequences across two sequential early-warning tasks:
1. **Stage-1 Earth-Arrival Identification** across all **2,542 wide-angle CMEs** (apparent angular width $\ge 120^\circ$: 610 full-halo and 1,932 partial-halo events; August 2010 – June 2026), grouped into **296 eruption clusters** ($< 96\text{ h}$ waiting-time separation; 186 positive members, 7.32%);
2. **Stage-2 1 AU Transit-Time Estimation** across **151 representative Earth-arriving events** (**115 isolated single-source events** and **36 non-strictly-isolated events**), strictly using zero manual catalog parameters ($V_0$ or angular width) at validation and test inference;
3. **Post-Onset Observation-Window Evolution & Spatiotemporal Attribution** across strict real-exposure cutoffs ($\Delta t(t) \le 0.5, 1.0, 1.5, 2.0, 3.0, 4.0\text{ h}$) and 23-step / pixel-level Integrated Gradients (IG).

---

## Repository Structure

```text
CoroEvoCast/
├── configs/
│   ├── frozen_training_config.json         # Locked historical (2010-2021) training & threshold configuration
│   ├── frozen_stage2_spec.json             # Locked historical Stage-2 A-F selection specification
│   ├── catalog_matching_config.json        # Catalog pairing (+/-90 min) & 23-step alignment specification
│   └── exp_config.json
├── data/
│   ├── catalog.csv                         # 2,542 wide-angle CMEs (labels, 296 clusters, folds & partitions)
│   ├── cdaw_halo_external_sources.csv      # 100% matched external NASA CDAW Halo CME source verification (610 halos)
│   ├── raw_cdaw_halo.html                  # Archived NASA CDAW Halo CME HTML table for offline verification
│   ├── rc_matching_audit.csv               # Richardson & Cane ICME nearest-neighbor pairing audit
│   ├── alignment_23step.csv.gz             # 23-step (12-min) dual-source frame pairing & exposure timestamps
│   ├── image_features.csv                  # Zero-leakage solar image summary statistics
│   └── splits/
│       ├── catalog_historical_sc24.csv     # Physical historical partition (2010-2021, N = 1,439, 208 clusters)
│       └── catalog_chronological_sc25.csv  # Physical forward test partition (2022-2026, N = 1,103, 88 clusters)
├── output/formal_final/
│   ├── checkpoints/                        # All 40 model weights (.pt) + 40 validation calibrators (.json)
│   ├── predictions/                        # Official 5-fold CV, SC24 inner OOF, and SC25 forward prediction CSVs
│   ├── statistics/                         # 10,000-iteration paired cluster-bootstrap p-values & fairness checks
│   ├── attribution/                        # 5-seed IG completeness audits & Fig. 6c objective case selection
│   ├── tables/                             # Tables 1-2, A1-A3 (incl. 7-D standardized coefficients) & window CSVs
│   └── figures/                            # Publication-ready 450-DPI Figures 1-6 (.png and .pdf)
├── scripts/
│   ├── verify_release_reproducibility.py   # Fast standalone verification of catalog, 40 models, Table 2 & Table A3
│   ├── audit_catalog_and_cdaw_halo.py      # Offline catalog, AIA provenance (99.74% synoptic) & backside audit
│   ├── step0_build_master_catalog.py       # Master catalog & RC +/-90 min pairing builder
│   ├── run_sc24_internal_ab.py             # Historical 2010-2021 internal A/B selection (zero SC25 access)
│   ├── run_local_smoke_e2e.py              # Historical 100-event end-to-end smoke test
│   └── run_unit_guards_stdlib.py           # Zero-dependency unit-guard runner
├── src/                                    # Core preprocessing, symmetric causal encoder, gated fusion, regression & IG
├── tests/
│   └── test_vfinal_guards.py               # Automated methodological & zero-leakage unit tests
├── requirements.txt
└── LICENSE
```

---

## Quick Verification (No 7.5 GB Raw Image Cache Required)

Install Python 3.10+ dependencies:

```bash
pip install -r requirements.txt
```

1. **Verify catalog counts, external NASA CDAW 610/610 halo match, all 40 checkpoints + 40 calibrators (`157,566` trainable parameters), Table 2 metrics, and Table A3 standardized coefficients**:

```bash
python scripts/verify_release_reproducibility.py
```

2. **Run methodological & zero-leakage unit guards** (automatically runs all non-NPZ guards out-of-the-box, and all 24 tests when `data/events_npz` is present):

```bash
python scripts/run_unit_guards_stdlib.py
```

3. **Run the offline catalog, AIA data provenance (`99.74% aia.synoptic`, `0.26% aia.lev1_euv_12s`), and partition isolation audit**:

```bash
python scripts/audit_catalog_and_cdaw_halo.py
```

4. **Recompute 10,000-iteration paired eruption-cluster bootstrap tests, Tables 1–2 / A1–A2, and regenerate Figures 2–4 directly from `output/formal_final/predictions/`**:

```bash
python -m src.run_experiments --phase eval_and_plot --run-id formal_final --use-frozen-config --n-boot 10000
```

---

## Summary of Controlled Results (Table 2)

| Protocol | Configuration | Arrival AP ↑ | Brier (BSS) ↓ | TSS ↑ | Official Backside FP ↓ | Isolated MAE ($r$) [h] ↓ | Representative MAE [h] ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV** | `C2-Only` | 0.181 | 0.0670 (+0.013) | 0.214 | 31.1% (69/222) | 12.02 (0.56) | 12.67 |
| **5-Fold CV** | `AIA-Only` | 0.354 | 0.0563 (+0.170) | 0.504 | 1.8% (4/222) | 11.29 (0.61) | 12.01 |
| **5-Fold CV** | `Time-Averaged` | 0.351 | 0.0559 (+0.176) | **0.507** | **1.4% (3/222)** | 11.01 (0.61) | 11.75 |
| **5-Fold CV** | **`Joint AIA+C2`** | **0.426\*** | **0.0551 (+0.188)** | 0.477 | **1.4% (3/222)** | **10.57 (0.64)** | **11.35** |
| **2022–2026 Test** | `C2-Only` | 0.179 | 0.0754 (+0.033) | 0.134 | 29.4% (20/68) | 10.66 (0.66) | 12.96 |
| **2022–2026 Test** | `AIA-Only` | 0.460 | 0.0617 (+0.208) | **0.574** | 7.4% (5/68) | 10.24 (0.62) | **11.66** |
| **2022–2026 Test** | `Time-Averaged` | **0.526** | 0.0608 (+0.220) | 0.467 | **5.9% (4/68)** | **10.23** (0.63) | 12.59 |
| **2022–2026 Test** | **`Joint AIA+C2`** | 0.509 | **0.0604 (+0.225)** | 0.490 | 10.3% (7/68) | 10.33 (**0.66**) | 12.24 |

- **\*Two-sided 10,000-iteration paired eruption-cluster bootstrap significance (5-Fold CV)**: `Joint AIA+C2` improves Arrival AP over `C2-Only` ($+0.245, p < 0.001$), `AIA-Only` ($+0.072, p = 0.005$), and `Time-Averaged` ($+0.075, p = 0.045$), suppresses NASA CDAW confirmed backside full-halo false alarms by **95.7%** (`31.1% → 1.4%`), and reduces isolated transit-time MAE by **1.45 h** relative to `C2-Only` ($p = 0.019$) and by **>4.38 h** relative to 1D DBM (`14.95 h`), narrowing fast ($< 50\text{ h}$) and slow ($> 80\text{ h}$) tail errors by **1.99–3.99 h** relative to `AIA-Only`.
- **Temporal & Window Dynamics**: Temporal IG shifts from **87.3% `AIA 193 Å`** in Stage-1 arrival screening to **48.3% `LASCO C2`** along the Stage-2 encoder pathway (peaking at $t_0 + 48\text{ min}$). Under strict real-exposure cutoffs ($\Delta t \le T_{\mathrm{cut}}$), adding `AIA 193 Å` yields $+0.337$ AP gain by $0.5\text{ h}$ post-onset, while `LASCO C2` contributes $+0.047\text{–}0.055$ escape-confirmation gain at $3.0\text{–}4.0\text{ h}$.

---

## Full End-to-End Reproduction from Raw Solar Observations

Because the 2,542 preprocessed 23-step dual-source tensors (`data/events_npz/*.npz`) occupy ~7.5 GB, raw imagery is excluded from Git and can be built from public archives:
- **SOHO/LASCO C2 Level 0.5 FITS & CDAW CME / Halo Catalogs**: https://cdaw.gsfc.nasa.gov/CME_list/
- **SDO/AIA 193 Å (`aia.synoptic` & `aia.lev1_euv_12s`)**: Stanford JSOC (http://jsoc.stanford.edu/)
- **Near-Earth ICME Catalog**: Richardson & Cane (https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm)

Once local frames are staged according to `data/alignment_23step.csv.gz` (or `CORO_EVENTS_NPZ_DIR` points to the `.npz` tensor directory):

```bash
# 1. Build 2,542 23-step 128x128 float16 dual-source tensors -> data/events_npz/
python -m src.build_dataset --raw-root /path/to/raw_solar_frames --workers 4

# 2. Historical 2010-2021 internal 5-fold A/B selection & Stage-2 locking (ZERO SC25 access)
python scripts/run_sc24_internal_ab.py

# 3. Single forward SC25 evaluation, full-cycle 296-cluster 5-fold CV, live 5-seed IG, 6 strict windows & plots
python -m src.run_experiments --phase eval_sc25 --run-id formal_final --use-frozen-config --preload-ram
python -m src.run_experiments --phase train_cv5 --run-id formal_final --use-frozen-config --preload-ram
python -m src.run_experiments --phase attr_and_windows --run-id formal_final --use-frozen-config --preload-ram
python -m src.run_experiments --phase eval_and_plot --run-id formal_final --use-frozen-config --n-boot 10000
```

---

## License

Released under the MIT License (see [LICENSE](LICENSE)). Original solar observations and event catalogs remain subject to NASA/ESA SOHO, NASA SDO, CDAW Data Center, and Richardson & Cane data policies.
