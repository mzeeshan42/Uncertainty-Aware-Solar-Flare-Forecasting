## 2. Methodology

### 2.1 Datasets and Feature Alignment

This study uses multivariate photospheric magnetic time series from the Helioseismic and Magnetic Imager (HMI) Space-weather HMI Active Region Patches (SHARP) series (`hmi.sharp_cea_720s`) at 12-minute cadence, organized into 12-hour observation windows (60 timesteps per window) with a 24-hour prediction horizon for M-class and above flares (`mflare_last`).

- **Solar Cycle 24 (Training and Within-Cycle CV):** We use the SWAN-SF benchmark (Angryk et al., 2020), spanning May 2010 to December 2018 across 5 pre-defined partitions. After dropping windows containing any missing (NaN) feature values or fewer than 60 timesteps (34,555 of 331,185 windows, 10.4%), **296,630 windows** remain, containing **75 M-class-positive windows** (~0.0253% positive rate).
- **Solar Cycle 25 (External Cross-Cycle Test):** Because SWAN-SF ends in 2018, we constructed an evaluation-only Cycle 25 dataset covering 2022-01-01 to 2024-12-31 using `drms` queries to JSOC (`hmi.sharp_cea_720s`) and `sunpy`/HEK flare reports filtered to `FRM.Name == "SWPC"`, using strictly non-overlapping 60-row windows and the same 24-hour `mflare_last` label convention. The final Cycle 25 set contains **10,547 windows** across **684 active regions**, with **407 M-positive windows** (3.859% positive rate) and **51 X-positive windows**.

**Feature Reduction (24 to 17 SHARP Keywords, Flagged):** Live JSOC/DRMS queries for Cycle 25 returned the literal string `"Invalid KeyLink"` for 7 of the 24 SWAN-SF SHARP keywords (`TOTBSQ`, `TOTFZ`, `EPSZ`, `TOTFY`, `TOTFX`, `EPSY`, `EPSX`). To ensure an identical input space between within-cycle (Phase 3) and cross-cycle (Phase 4) experiments, all Phase 3 and Phase 4 runs use the **17 clean SHARP features** common to both cycles (`TOTUSJH`, `TOTPOT`, `TOTUSJZ`, `ABSNJZH`, `SAVNCPP`, `USFLUX`, `MEANPOT`, `MEANSHR`, `SHRGT45`, `MEANGAM`, `MEANGBT`, `MEANGBZ`, `MEANGBH`, `MEANJZH`, `MEANJZD`, `MEANALP`, `R_VALUE`). The Phase 2 LSTM baseline was completed earlier on all 24 Cycle 24 features and is retained as-is with this difference explicitly noted.

### 2.2 Region-Disjoint Splitting and Standardization

Following Ahmadzadeh et al. (2021), all splits are strictly **active-region-disjoint** (`region_id`) to prevent temporal-coherence leakage between neighboring windows of the same active region.

- **Within-Cycle 24 (Phases 2 & 3):** 5-fold cross-validation over SWAN-SF's 5 partitions. In each fold, 1 partition is held out for testing, and the remaining 4 partitions are split region-disjointly into training (70%), validation (15%), and calibration (15%).
- **Cross-Cycle 24 to 25 (Phase 4):** The entire Cycle 24 dataset is split region-disjointly into train (70%), validation (15%), and calibration (15%), and the entire Cycle 25 dataset is held out as an external test set.
- **Standardization:** Feature means and standard deviations are fit on each fold's training split only and applied (clipped to ±10 SD) to validation, calibration, and test sets—never re-fit on Cycle 25.

### 2.3 Models, Class Imbalance, and Multi-Seed Protocol

- **Baseline (`LSTMBaseline`, Phase 2):** Single-layer LSTM (`hidden_size=32`) with a linear classification head.
- **Novel Model (`TinyFlareTransformer`, Phases 3 & 4):** Positional encoding + 1-layer Transformer encoder (`d_model=32`, `n_heads=2`, `dim_feedforward=64`, `dropout=0.1`) + mean pooling + linear head, capacity-matched to the LSTM baseline to avoid overparameterization on ~75 positive examples.
- **Training:** Both models use AdamW (`lr=1e-3`, `weight_decay=1e-3`), gradient clipping (`max_norm=1.0`), early stopping on validation loss (`patience=5`, `max_epochs=40`), and **class-balanced batch sampling** with replacement (inverse class frequency). Standard `pos_weight` BCE collapsed to always-negative predictions because >99% of mini-batches at a 0.025% positive rate contain zero positives.
- **Multi-Seed Evaluation:** Because GPU training non-determinism caused material run-to-run variance on identical code and seed, all Phase 3 (5 folds × 5 seeds = 25 runs) and Phase 4 (5 seeds) experiments report **mean ± std across `SEEDS = [0, 1, 2, 3, 4]`**.

### 2.4 Calibration and Conformal Prediction

- **BSS-Platt Calibration:** Balanced batch sampling biases raw probabilities toward ~0.5. We fit a `BSSPlattCalibrator` (`p = sigmoid(a*z + b)`) on each fold's calibration logits to minimize Brier score (the DeFN-R recipe; Nishizuka et al., 2020) using bounded L-BFGS-B (`a in [1e-3, 50]`, `b in [-50, 50]`) to prevent degenerate saturation. Classification thresholds for TSS/HSS are selected once on raw validation probabilities; Brier, BSS, and ECE are reported for both raw and calibrated probabilities.
- **Split Conformal Prediction (`alpha = 0.1`, 90% target):** Both variants are computed from *calibrated* calibration-fold probabilities and applied to *calibrated* test probabilities:
  1. *Global (pooled) split conformal:* One quantile `qhat` from all calibration nonconformity scores.
  2. *Mondrian (label-conditional) split conformal* (Vovk et al., 2005, Sec. 4.3): Separate `qhat_0` and `qhat_1` computed from each true class's own calibration scores.
