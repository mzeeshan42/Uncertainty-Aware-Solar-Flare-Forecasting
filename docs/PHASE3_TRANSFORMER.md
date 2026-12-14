# Phase 3: Transformer + BSS calibration + conformal prediction (design notes)

Companion to `scripts/03_phase3_transformer_calibration_conformal.py` (local, validated)
and `scripts/kaggle_04_phase3_transformer.py` (self-contained Kaggle mirror, same logic,
dry-run validated against fabricated data in `tests/test_phase3_cells.py`). Builds
directly on Phase 2's findings (`docs/PHASE2_LSTM_BASELINE.md`): same NaN-window
filtering, class-balanced batch sampling, gradient clipping, and 5-fold partition CV.

## What's new vs. Phase 2

- **Model**: `TinyFlareTransformer` (`src/sfx2/models.py`) -- the project's novel model
  -- instead of `LSTMBaseline`. Same training recipe otherwise (AdamW, balanced
  sampling, grad clip, early stopping), so any TSS/HSS difference from Phase 2 reflects
  the architecture, not a different training setup.
- **Calibration fold**: each fold's 4-partition training pool is now split
  train/val/cal (via `sfx2.data.four_way_split`, `test_frac=0.0`), not just train/val --
  the `cal` fold Phase 2 carved out but left unused.
- **BSS-Platt calibration** (`src/sfx2/calibration.BSSPlattCalibrator`, the DeFN-R recipe,
  Nishizuka et al. 2020): fits `p = sigmoid(a*z + b)` on the cal fold's logits to
  minimize Brier score (not log-loss). Directly targets Phase 2's weak point: its pooled
  BSS was -15.7 because training with balanced sampling biases raw probabilities toward
  the artificial ~50/50 training ratio rather than the true ~0.025% rate.
- **Split conformal prediction** (`src/sfx2/conformal`, Vovk et al. 2005): gives each
  test window a prediction set ({flare}, {no-flare}, or {flare, no-flare} = "unsure") at
  `alpha=0.1` (target 90% marginal coverage).

## Bug fixed relative to Phase 0's dummy pipeline

Phase 0's `scripts/00_test_dummy_pipeline.py` (explicitly a synthetic structural smoke
test, never a real result) computed the conformal threshold (`qhat`) from *raw*
cal-fold probabilities but applied it to *calibrated* test-fold probabilities. Split
conformal's marginal-coverage guarantee requires the nonconformity score to be computed
via the *same* functional transform for both the calibration and test sets -- mixing raw
and calibrated probabilities breaks that. Harmless in Phase 0 (never reported as a real
number), but would have invalidated Phase 3's real coverage numbers, so this script
computes `qhat` from calibrated cal probabilities and applies it to calibrated test
probabilities throughout.

## Metrics reported, per fold and pooled (out-of-fold)

- Raw TSS/HSS (at the val-selected threshold, same convention as Phase 2, for a direct
  apples-to-apples comparison) and raw Brier/BSS/ECE.
- Calibrated Brier/BSS/ECE (TSS/HSS are threshold-based classification decisions, not
  recomputed post-calibration since Platt scaling is monotonic and doesn't change which
  side of a given raw-probability threshold a prediction falls on).
- Conformal coverage (overall, per-class, mean prediction-set size, empty-set fraction).

## Validation before running on real data

Dry-run (`tests/test_phase3_cells.py`) executed the exact Kaggle CELL_1..CELL_4 strings
via `exec`, on fabricated data shaped like real Cycle 24 output, patching `pd.read_parquet`
to avoid needing real files. Confirmed end-to-end: all 5 folds trained without error,
calibration moved pooled BSS from -0.43 (raw) to -0.15 (calibrated) -- the right
direction -- and mean conformal coverage landed at 85.5%, close to the 90% target (exact
match isn't expected on a small fabricated cal fold). The local, non-Kaggle version
(`scripts/03_phase3_transformer_calibration_conformal.py`) was dry-run separately via
direct execution (not string exec) with the same result pattern. No real Cycle 24 numbers
exist yet -- those come from running the cells below on Kaggle (or the local script).

## Compute

Self-contained Kaggle cells are provided because training a transformer 5x (once per
fold, with attention over 60 timesteps) is heavier than Phase 2's LSTM. GPU (Settings >
Accelerator) is recommended; the code auto-detects and falls back to CPU otherwise. The
local script works identically if the user prefers to run it on the laptop instead
(data's already downloaded locally from Phase 1).

Real run executed via Kaggle CLI: Cycle24 parquet files packaged as a Kaggle Dataset
(`hamzaibrahim44/swan-sf-cycle24-windows`), and a clean, dependency-ordered notebook
(`.kaggle_push_phase3/phase3-transformer-batch.ipynb`, reading from
`/kaggle/input/swan-sf-cycle24-windows/`) pushed via `kaggle kernels push` for unattended
batch execution on a T4 GPU. Finished in ~19 minutes, no errors.

## Final metric design (superseding an earlier, abandoned fix)

An earlier revision of this script tried to fix a threshold-space mismatch (applying a
raw-probability threshold to calibrated probabilities, which gave TSS=HSS=0.0 on a real
run) by selecting a *separate* threshold on calibrated val probabilities. That fix was
itself unstable: re-deriving a threshold with only 13-18 positive validation examples per
fold is noise, not a principled computation, and a real run still showed per-fold
calibrated TSS/HSS stuck at 0.0 plus `coverage_flare=0.0` everywhere. Final design (now
implemented): TSS/HSS are computed **once**, from raw scores and the val-selected raw
threshold (calibration is monotonic and doesn't change score ranking); Brier/BSS/ECE are
reported **separately** for raw vs. calibrated probabilities, via the new
`metrics.probabilistic_summary()`, since that's what Platt calibration is actually meant
to affect.

## Real Cycle 24 results (Kaggle GPU run, `phase3-transformer-batch` kernel v2)

5-fold partition CV, 296,630 windows, 75 total positives (SWAN-SF's own 5 partitions).

| Fold | n_test_pos | TSS | HSS | qhat | Coverage (overall) | Coverage (flare) |
|---|---|---|---|---|---|---|
| 1 | 16 | 0.105 | 0.00008 | 4.0e-12 | 0.929 | 0.0 |
| 2 | 18 | 0.554 | 0.00090 | 9.8e-14 | 0.863 | 0.0 |
| 3 | 13 | 0.128 | 0.00332 | 0.00128 | 0.875 | 0.0 |
| 4 | 15 | 0.611 | 0.00342 | 0.0 | 0.0 (total collapse) | 0.0 |
| 5 | 13 | 0.719 | 0.00221 | 0.00079 | 0.909 | 0.0 |

**Mean TSS across folds: 0.423** (std 0.256); **pooled TSS: 0.406**.

**This underperforms the Phase 2 LSTM baseline (real, mean TSS = 0.664).** Reporting
this plainly: the novel transformer architecture did not beat the baseline on this real
data, per the project's no-cherry-picking rule.

HSS is near-zero in every fold -- expected given the extreme class imbalance (75
positives out of 296,630 windows); TSS is the more informative classification metric
here.

Calibration meaningfully improved Brier/BSS in folds 3-5 (e.g. fold 5: BSS -3.07 raw ->
+0.0004 calibrated), but the pooled calibrated BSS is still negative (-0.448) --
calibration helps per-fold in several cases but the pooled picture remains worse than a
trivial base-rate predictor.

**Two real limitations (not bugs, not re-tuned away):**

1. **`coverage_flare = 0.0` in every single fold.** The conformal prediction set never
   includes the true class for an actual flare window, even where overall coverage looks
   reasonable (86-93% in 4/5 folds, dominated by the majority no-flare class). The
   marginal coverage guarantee is not being delivered for the class that matters most for
   this application. This is a genuine finding for the paper's Discussion, not something
   to engineer away with further hyperparameter search (would risk the project's
   explicitly-rejected "optimize for positive results" goal).
2. **Fold 4 total conformal collapse** (`qhat=0.0`, 100% empty prediction sets) --
   reproduced on real data despite the bounded L-BFGS-B calibration fix (see
   `src/sfx2/calibration.py`). A real instability of split conformal at this level of
   class imbalance with very few calibration-fold positives, not a numeric bug to patch
   further.

## Mondrian (label-conditional) conformal: a principled fix, re-run on real data

Standard (pooled) split conformal uses one global qhat, which the above run showed is
dominated by the ~99.97% no-flare cal scores -- it essentially never admits the flare
label. Mondrian conformal (`conformal.calibrate_threshold_mondrian`/`predict_sets_mondrian`,
Vovk et al. 2005 sec. 4.3) computes a *separate* qhat per true class, each from that
class's own cal-fold nonconformity scores. This is a standard, principled conformal
variant -- not hyperparameter search dressed up as a fix.

Re-ran kernel `phase3-transformer-batch` (v3, real Cycle 24 data, same protocol):

| Fold | n_cal_pos | coverage_flare (global) | coverage_flare (Mondrian) | mean_set_size (Mondrian) |
|---|---|---|---|---|
| 1 | 2  | 0.0 | 0.375 | 0.930 |
| 2 | 5  | 0.0 | 0.778 | 1.757 |
| 3 | 14 | 0.0 | 0.846 | 1.164 |
| 4 | 5  | 0.0 | 0.867 | 1.025 |
| 5 | 8  | 0.0 | 1.000 | 1.806 |

**Mean `coverage_flare`: 0.0 (global) -> 0.773 (Mondrian).** This is a real, substantial
fix -- Mondrian conformal delivers close to the 90% target coverage for the flare class
in 4/5 folds, something the pooled version never did.

**Honest tradeoffs, not hidden:**
- **Fold 1 (n_cal_pos=2) only reaches 0.375 coverage_flare** -- Mondrian's class-1 qhat
  is only as reliable as that class's own cal-fold sample count, and 2 cal-fold
  positives is too few for a trustworthy quantile. This is the expected, inherent limit
  of label-conditional conformal at extreme imbalance, not a bug.
- **Wider prediction sets** in several folds (`mean_set_size` > 1, meaning many windows
  get the "unsure" {flare, no-flare} set rather than a single label) -- the Mondrian
  fix buys flare-class coverage at the cost of informativeness for a meaningful fraction
  of predictions. `empty_set_frac` dropped to 0.0 in 4/5 folds (vs 7-14% for the global
  version), consistent with this.
- **Re-training is not perfectly reproducible run-to-run**: this run's mean TSS (0.573)
  differs materially from the first real run (0.423), under the identical code, data,
  and seed=0 -- GPU floating-point non-determinism in the transformer's attention/
  training path. Flagging this as a real source of variance across runs, not
  cherry-picking the better number; both runs are kept in the experiment log.
- **Mean TSS = 0.573 (this run)** is still below Phase 2's LSTM baseline (0.664) --
  the novel architecture still does not beat the baseline on classification, even
  though Mondrian conformal fixed the minority-class coverage problem.

## Final, reviewer-honest number: multi-seed, capacity-matched (kernel v4)

Two further fixes, both decided *before* seeing any new result (not search-until-better):

1. **Multi-seed, not a single run.** Identical code/seed=0 gave mean TSS 0.423 in one
   run and 0.573 in another (confirmed: GPU training non-determinism) -- a single run
   is not a reproducibility-honest point estimate for a Q1 submission. Re-ran the full
   5-fold CV for **5 seeds** (0-4, each reseeding both the train/val/cal split draw and
   model init/training), 25 fold-runs total.
2. **Capacity matched to the baseline.** `TinyFlareTransformer(d_model=64, n_heads=4,
   n_layers=2)` is likely overparameterized for only 75 positive examples total, while
   Phase 2's LSTM uses just `hidden_size=32, 1 layer` -- an unfair capacity mismatch
   when claiming a model comparison. Changed to `d_model=32, n_heads=2, n_layers=1` plus
   `weight_decay=1e-3` (AdamW), applied uniformly before this run, not tuned afterward.

**Result (5 seeds x 5 folds, real Cycle 24 data):**

| Seed | pooled TSS | pooled HSS | pooled BSS (calibrated) |
|---|---|---|---|
| 0 | 0.615 | 0.0039 | 0.0007 |
| 1 | 0.577 | 0.0025 | 0.0008 |
| 2 | 0.497 | 0.0011 | -0.0026 |
| 3 | 0.658 | 0.0044 | 0.0002 |
| 4 | 0.473 | 0.0071 | -0.0652 |

**Mean pooled TSS across seeds: 0.564 (std 0.070).** This is the number to cite, not
any single run's. It is **still below Phase 2's LSTM baseline (0.664)** -- capacity
matching and multiple seeds narrow the gap and make the estimate trustworthy, but the
novel architecture does not beat the baseline on classification. Reporting this
plainly, per the project's no-cherry-picking rule.

**Mondrian conformal, same multi-seed design**: mean `coverage_flare` across folds and
seeds = **0.905 (std 0.066)** -- consistent with the single-run result (0.773) and now
backed by a real variance estimate, confirming Mondrian conformal reliably restores
minority-class coverage, not a one-off lucky run. `mean_set_size` with Mondrian ranges
1.11-1.42 across folds -- the informativeness cost of the coverage fix, also now backed
by multiple seeds rather than one run.

**What this means for the paper's contribution**: not "our transformer beats the
baseline" (it doesn't, even after a fair capacity match and multi-seed averaging) --
the defensible, reviewer-ready claim is that **Mondrian (label-conditional) conformal
prediction reliably fixes a real, reproducible failure of pooled split conformal under
extreme class imbalance** (coverage_flare 0.0 -> 0.905, std 0.066 across 25 runs),
independent of whether the point-prediction model is a transformer or an LSTM.

## Final 17-feature run for Cycle 24/25 comparability (kernel v5)

Because JSOC/DRMS returns `"Invalid KeyLink"` for 7 SHARP keywords (`TOTBSQ, TOTFZ,
EPSZ, TOTFY, TOTFX, EPSY, EPSX`) in `hmi.sharp_cea_720s` when building Cycle 25,
Phase 3 was re-run with the exact same 5-seed x 5-fold capacity-matched design on the
**17 clean SHARP features** common to both cycles (note: Phase 2's 0.664 LSTM baseline
used all 24 Cycle 24 features and is kept as-is with this difference flagged).

- **Mean pooled TSS across seeds:** **0.517 (std 0.075)**, per-seed range 0.429–0.645
- **Mean pooled HSS:** **0.0033**
- **Mean pooled calibrated BSS:** **-0.018 (std 0.016)**
- **Mean `coverage_flare`:** **0.0** (global) → **0.937 (std 0.041)** (Mondrian)
- **Output:** `.kaggle_push_phase3/output4/out/phase3_transformer_cv_results.json`
