# Phase 4: Cross-Cycle Evaluation (Cycle 24 → Cycle 25)

Companion to `scripts/kaggle_06_phase4_cross_cycle.py` (dry-run validated in
`tests/test_phase4_cells.py`) and `.kaggle_push_phase4/output_v5/out/phase4_cross_cycle_results.json`.

## Protocol

- **Training / Calibration:** Real SWAN-SF Cycle 24 (296,630 windows, 0.0253% M-positive),
  split region-disjointly into train (70%), val (15%), and cal (15%) for each of 5 seeds
  (`SEEDS = [0, 1, 2, 3, 4]`).
- **External Test:** Entire self-built Cycle 25 dataset (10,547 windows, 684 regions,
  407 M-positive = 3.859% positive rate), standardized using Cycle 24's train-fold mean
  and std (never re-fit on Cycle 25).
- **Features:** 17 clean SHARP features common to both cycles (7 JSOC-broken keywords
  dropped: `TOTBSQ, TOTFZ, EPSZ, TOTFY, TOTFX, EPSY, EPSX`).
- **Model & UQ:** Capacity-matched `TinyFlareTransformer` (`d_model=32, n_heads=2,
  n_layers=1, weight_decay=1e-3`), `BSSPlattCalibrator`, and both global and Mondrian
  split conformal (`alpha = 0.1`, target 90% coverage).

## Real Results (5 seeds)

| Seed | TSS | HSS | BSS (calibrated) | Coverage Flare (Global) | Coverage Flare (Mondrian) | Mean Set Size (Mondrian) |
|---|---|---|---|---|---|---|
| 0 | 0.463 | 0.070 | -0.029 | 0.0 | 0.889 | 1.24 |
| 1 | 0.516 | 0.134 | -0.033 | 0.0 | 0.850 | 1.22 |
| 2 | 0.444 | 0.215 | -0.026 | 0.0 | 0.916 | 1.35 |
| 3 | 0.558 | 0.223 | -0.032 | 0.0 | 0.980 | 1.40 |
| 4 | 0.472 | 0.236 | -0.035 | 0.0 | 0.882 | 1.26 |
| **Mean ± Std** | **0.491 ± 0.041** | **0.176** | **-0.031 ± 0.003** | **0.0** | **0.904 ± 0.044** | **1.295** |

## Key Findings

1. **Modest cross-cycle TSS drop:** Mean TSS drops from 0.517 (within Cycle 24, 17 features)
   to **0.491 (std 0.041)** on external Cycle 25, consistent with documented solar-cycle
   covariate shift (Cycle 24 spans 2010–2018 including solar minimum; Cycle 25 spans
   2022–2024 near solar maximum).
2. **HSS base-rate sensitivity:** Mean HSS rises from 0.0033 (Cycle 24) to **0.176**
   (Cycle 25) because Cycle 25's positive rate (3.86%) is ~152× higher than Cycle 24's
   (0.0253%) due to non-overlapping windowing and solar-maximum activity.
3. **Mondrian conformal generalizes across cycles:** Global split conformal fails
   completely on the flare class (`coverage_flare = 0.0` for all 5 seeds), whereas Mondrian
   conformal achieves **0.904 ± 0.044** flare-class coverage on unseen Cycle 25 — right
   at the 90% target — at an average prediction-set size of 1.295.
