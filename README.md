# Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation

Official reproducible codebase, curated 2010–2026 wide-angle CME dataset, symmetric five-fold cross-validation and chronological forward-validation model checkpoints/calibrators (`40` checkpoints + `40` calibrators), task-aligned open-source external baseline benchmarks, out-of-fold Integrated Gradients (IG) attribution outputs, and publication figures for:

> **Contributions of Joint SDO/AIA and SOHO/LASCO Images to Coronal Mass Ejection Arrival Prediction and Transit-Time Estimation**

---

## Scientific Focus

From a single Sun–Earth line-of-sight vantage point, white-light coronagraph images (`SOHO/LASCO C2`, $2.2\text{–}6.0\,R_\odot$) suffer from inner-occulter blind spots and front–back full-halo projection degeneracy, whereas full-disk extreme-ultraviolet (EUV) images (`SDO/AIA 193 Å`, $\pm 1.3\,R_\odot$) capture frontside source flares and coronal dimming without reflecting outer-corona propagation after liftoff.

Rather than proposing a heavy black-box network, this repository uses a lightweight (~158k parameters), strictly symmetric dual-stream spatiotemporal model as a transparent analysis tool to quantify and physically attribute the complementary roles of 12-minute time-aligned `SDO/AIA 193 Å` and `SOHO/LASCO C2` sequences (`[-24 min, +240 min]`, 23 steps relative to LASCO C2 first appearance $t_0$):

1. **Symmetric Five-Fold Eruption-Cluster Ablations, Chronological Forward Validation & Open-Source External Baselines ($N = 2,542$ wide-angle CMEs, 2010–2026)**: Comparing `C2-Only`, `AIA-Only`, `Time-Averaged`, and `Joint AIA+C2` (with upward-equalized dual classification heads and equalized learning rates across single- and dual-stream variants) alongside task-aligned open-source and literature external baselines (`DeepGeoCME`, `Tang2026-TimeSformer`, `Chierichini2024-RF/XGBoost`, `CAT-PUMA`, `CMETNet-CNN`, `Zhou2026a-3DCNN`, `Wang2019-2DCNN`, and `1D DBM`) under 296 eruption-cluster five-fold cross-validation (`186` Earth-arriving members, `7.32%` base rate; `151` representative arrivals = `115` isolated + `36` multi-candidate; zero manual CDAW $V_0$ or angular width at test inference) and chronological forward validation (`2010–2021` train/val, $N = 1,439$, `208` clusters $\rightarrow$ `2022–2026` Solar Cycle 25 active-phase test, $N = 1,103$, `88` clusters, zero boundary cluster overlap).
2. **Cross-Task Physical Attribution & Out-of-Fold Kinematic Verification**: Out-of-fold 20-step Integrated Gradients across all `186` arriving CMEs (median completeness residuals `1.32%` for arrival prediction and `1.75%` for the 64-D neural transit-time encoder pathway), combined with Spearman and partial-rank checks of the continuous outer-corona attribution centroid $t_{\mathrm{C2}}^{\mathrm{IG}}$ against unseen NASA CDAW $V_0$ across all `186` members, `151` representative arrivals, and `115` isolated arrivals.
3. **Strict Exposure-Timestamp Cutoff Windows (`0.5–4.0 h`) & Spatial Error Audits**: Causally truncated inference (`zero_mask`, with all online geometric descriptors recomputed strictly from valid frames $\le t_{\mathrm{cut}}$, zero post-cutoff leakage) evaluating how early EUV screening and outer-corona tracking relay across lead times, alongside pixel-level spatial IG maps and audits of all `232` routine false positives and `10` missed intense geomagnetic storms ($Dst \le -100\text{ nT}$).

---

## Key Results Summary

### 1. Symmetric Five-Fold Cross-Validation Ablations (Table 2, $N = 2,542$)

| Configuration | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ | Isolated / Representative MAE (h) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.678 | 0.154 | +0.015 | 37.8% (84/222) | 11.55 / 12.50 |
| `AIA-Only` | 0.847 | 0.337 | +0.165 | **1.4% (3/222)** | 11.51 / 12.16 |
| `Time-Averaged` | 0.841 | 0.351 | +0.176 | **1.4% (3/222)** | 11.01 / 11.75 |
| **`Joint AIA+C2`** | **0.862** | **0.426\*** | **+0.188** | **1.4% (3/222)** | **10.57 / 11.35** |

- **Arrival Screening & Ranking**: Configurations incorporating EUV images cut strict backside full-halo false alarms by **96.4%** (`37.8%` in `C2-Only` $\rightarrow$ `1.4%` in `AIA-Only`, `Time-Averaged`, and `Joint AIA+C2`). Under symmetric dual-branch classification heads, adding `LASCO C2` sequences significantly improves full-threshold `PR-AUC` to **0.426** over `C2-Only` ($+0.272,\ p < 0.001$), `AIA-Only` ($+0.089,\ p = 0.005$), and `Time-Averaged` ($+0.075,\ p = 0.045$), lifting top-40 candidate precision from `55.0%` (`AIA-Only`) to **77.5% (31/40)**. The `PR-AUC` gain over `AIA-Only` remains positive after excluding all 314 backside/`90b` events (`0.434` vs. `0.344`).
- **Transit-Time Estimation**: With zero manual catalog inputs at test inference, `Joint AIA+C2` reaches **10.57 / 11.35 h** isolated / representative `MAE` (`13.85 h` across the `36` multi-candidate representative events), significantly reducing transit-time errors over `AIA-Only` (`-0.94 / -0.81 h`, $p = 0.049 / 0.033$) and `C2-Only` representative arrivals (`-1.15 h`, $p = 0.021$), and concentrating its outer-corona gain in long-transit events ($T > 80\text{ h}$, `17/25` improved: `20.27 → 16.98 h`).

### 2. Task-Aligned External Baselines on the Same 5-Fold Benchmark (Tables 3 & 4)

#### (A) Earth-Arrival Prediction ($N = 2,542$, Base Rate `7.32%`)

| Method | Input Premise | Reference | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `Tang2026-TimeSformer` | LASCO C2 8-frame valid clip | Tang et al. (2026) | 0.649 | 0.172 | -0.022 | 29.7% (66/222) |
| `DeepGeoCME` | AIA 193 Å + LASCO C2 images | Yan et al. (2026); Alobaid et al. (2024) | 0.724 | 0.297 | +0.087 | **0.5% (1/222)** |
| `CAT-PUMA-SVM (Image)` | Dual-source image descriptors | Liu et al. (2018) | 0.807 | 0.312 | +0.143 | 4.5% (10/222) |
| `Chierichini2024-XGBoost` | Dual-source image descriptors | Chierichini et al. (2024) | 0.860 | 0.382 | **+0.192** | 2.3% (5/222) |
| `Chierichini2024-RF` | Dual-source image descriptors | Chierichini et al. (2024) | 0.859 | 0.389 | +0.187 | 1.8% (4/222) |
| **`Joint AIA+C2 (Ours)`** | **AIA 193 Å + LASCO C2 sequences** | **This Work** | **0.862** | **0.426** | +0.188 | 1.4% (3/222) |

#### (B) 1 AU Transit-Time Estimation (Isolated $n = 115$ / Representative $n = 151$)

| Method | Input Premise | Reference | Isolated MAE / RMSE (h) ↓ | Rep. MAE / RMSE (h) ↓ | Isolated $\le 12\text{ h}$ (%) ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `CMETNet-CNN` | LASCO C2 valid frames | Alobaid et al. (2022) | 15.38 / 19.32 | 15.68 / 19.66 | 44.3% |
| `Zhou2026a-3DCNN (MultiSeq3D)` | LASCO C2 multi-subsequences | Zhou et al. (2026a) | 14.64 / 18.67 | 15.54 / 19.59 | 47.0% |
| `Wang2019-2DCNN` | LASCO C2 valid frames | Wang et al. (2019) | 14.44 / 18.49 | 15.17 / 19.25 | 49.6% |
| `CAT-PUMA-SVR (Image)` | Dual-source image descriptors | Liu et al. (2018) | 14.08 / 17.62 | 14.85 / 18.74 | 49.6% |
| `1D DBM (Canonical)` | Manual CDAW $V_0$ ($\gamma=0.2, w=450$) | Vršnak et al. (2013) | 14.95 / 20.14 | 15.30 / 20.55 | 57.4% |
| `1D DBM (Fold-Calibrated)` | Manual CDAW $V_0$ (fold-calibrated) | Vršnak et al. (2013) | 12.26 / 15.87 | 12.95 / 16.67 | 59.1% |
| `CAT-PUMA-SVR (Manual Catalog)` | Manual CDAW catalog parameters | Liu et al. (2018) | 11.18 / 14.71 | 11.60 / 15.42 | 65.2% |
| **`Joint AIA+C2 (Ours)`** | **AIA 193 Å + LASCO C2 sequences** | **This Work** | **10.57 / 14.30** | **11.35 / 15.41** | **67.8%** |

### 3. Chronological Forward Validation (`2010–2021` Train/Val $\rightarrow$ `2022–2026` SC25 Test, $N = 1,103$)

| Configuration | ROC-AUC ↑ | PR-AUC ↑ | BSS ↑ | Backside Halo FA ↓ | Isolated ($n=36$) / Rep. ($n=65$) MAE (h) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C2-Only` | 0.671 | 0.188 | +0.042 | 58.8% (40/68) | 11.13 / 13.48 |
| `AIA-Only` | 0.872 | 0.453 | +0.187 | 7.4% (5/68) | **10.23** / **11.66** |
| `Time-Averaged` | 0.873 | **0.526** | +0.220 | **5.9% (4/68)** | **10.23** / 12.59 |
| `Joint AIA+C2` | **0.875** | 0.509 | **+0.225** | 10.3% (7/68) | 10.33 / 12.24 |

---

## Quick Offline Verification (No 7.5 GB Image Cache Required)

```bash
pip install -r requirements.txt

# 1. Run 9-part automated reproducibility verifier across all 40 checkpoints, ablations, external baselines & attribution
python scripts/verify_release_reproducibility.py

# 2. Run methodological, permutation-invariance, and exposure-causality unit guards
python scripts/run_unit_guards_stdlib.py

# 3. Run offline catalog, 610/610 NASA CDAW Halo backside, and partition isolation audit
python scripts/audit_catalog_and_cdaw_halo.py

# 4. Regenerate publication 450-DPI Figures 2-5 offline directly from tracked CSV/JSON/NPZ files
python scripts/reproduce_paper_figures.py --out-dir output/reproduced_figures
```

---

## Full End-to-End Reproduction from Raw Solar Images

```bash
# 1. Build 2,542 co-aligned 23-step 128x128 float16 dual-source tensors -> data/events_npz/
python -m src.build_dataset --raw-root /path/to/raw_solar_frames --workers 4

# 2. Train all 4 symmetric ablation configurations (5-fold CV + 2010-2021 chronological forward validation)
python -m src.run_experiments --phase train_cv5 --run-id formal_final --use-frozen-config --preload-ram

# 3. Run all task-aligned external open-source & literature baselines (CV5 + SC25 forward + 10,000-iter bootstrap)
python scripts/run_external_baselines.py --run-id formal_final --n-boot 10000

# 4. Recompute 5-fold OOF 186-positive Temporal IG (m=20), 0.5-4.0 h strict windows & 10,000-iter bootstrap
python scripts/compute_cv5_attribution_and_windows.py --mode full --m-steps-ig 20 --n-boot 10000

# 5. Regenerate Figures 2-6 (including pixel-level spatial IG heatmaps in Figure 6)
python scripts/reproduce_paper_figures.py --with-fig6
```

---

## License

Released under the MIT License (see [LICENSE](LICENSE)). Original solar images and event catalogs remain subject to NASA/ESA SOHO, NASA SDO, NASA CDAW Data Center, and Richardson & Cane data policies.
