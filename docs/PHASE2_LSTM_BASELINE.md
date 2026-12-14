# Phase 2: LSTM baseline (design notes)

Companion to `scripts/02_phase2_lstm_baseline.py` (run locally) / `scripts/kaggle_03_phase2_lstm_baseline.py`
(Kaggle mirror, same logic). Documents the choices made -- including three iterations
that failed for real, instructive reasons -- so they can go straight into the
Methodology/Discussion chapters, and so Phase 3/4 don't have to re-derive them.

## Final result (2026-12-12, real Cycle 24 data, 5-fold partition CV)

**Mean TSS = 0.664 (std 0.099 across folds, range 0.518-0.775)** -- stable, and in the
range published SWAN-SF LSTM baselines report for M/24h. Mean HSS = 0.0015 and pooled
BSS = -15.7 are both poor, and both have a known, explained cause (not swept under the
rug): HSS is highly base-rate-sensitive and the TSS-maximizing threshold trades a lot of
false positives for recall at a ~0.025% true rate; BSS is negative because training with
balanced-sampling biases the model's raw probabilities toward the artificial ~50/50
training ratio, not the true rate -- this uncalibrated-probability gap is exactly what
Phase 3's BSS-Platt calibration step exists to close. Full numbers in
`results/phase2_lstm_baseline/phase2_lstm_baseline_cv_results.json`, raw run logs in
`docs/EXPERIMENT_LOG.md`.

## Data

Real SWAN-SF Cycle 24 (`swan_sf_cycle24_windows_meta.parquet` /
`_timeseries.parquet`, built in Phase 1): 331,185 windows, 3,205 regions, 24 SHARP
features, 60 timesteps (12h @ 12-min cadence) per window, labeled `partition` 1-5.
Label: `mflare_last` ("at least M-class in the 24h following the window's last
timestep"), matching the real SWAN-SF convention documented in `docs/SWAN_SF_FORMAT.md`.

**NaN filtering (flagged, not a code bug):** real SHARP keyword pulls have genuine NaN
feature values (sensor/quality dropouts), confirmed directly in the raw parquet (up to
167,494 / 19,871,100 timestep-rows NaN in some columns, e.g. `MEANPOT`, `EPSZ`). Any
window with >=1 NaN timestep is dropped rather than imputed -- simplest, most standard,
no fabricated values. This removes 34,555/331,185 windows (10.4%) and 11/86 M-positive,
1/4 X-positive windows (12.8%/25% -- proportional, not a disproportionate hit on the
rare positive class), leaving **296,630 windows, 75 M-positive**. Left unfiltered, NaN
silently corrupts `standardize()`'s mean/std for every feature and the model's loss goes
to NaN from epoch 0 (hit this for real, see `docs/EXPERIMENT_LOG.md`).

## Split: 5-fold cross-validation across SWAN-SF's own partitions

**Not** a single arbitrary train/val/test split. SWAN-SF's 5 partitions are specifically
built for cross-validation folds (Ahmadzadeh et al. 2021, see `docs/SWAN_SF_FORMAT.md`),
and this matters more than usual here because after NaN-filtering there are only 75
M-positive windows total -- a single random region-disjoint split leaves single digits
of positives in val/cal/test, too few for a trustworthy point estimate. Confirmed this
empirically: two back-to-back single-split runs with the same seed gave TSS=0.088 then
TSS=-0.002 (logged in `docs/EXPERIMENT_LOG.md`).

Protocol used: for each of the 5 partitions, train on the other 4 (with a 15% region-
disjoint val carve-out from those 4, for early stopping and threshold selection), test
on the held-out partition. Report both per-fold metrics and pooled (out-of-fold)
metrics -- every window gets exactly one held-out prediction across the 5 folds, which
uses the rare positive class's full statistical power instead of 5 separate noisy point
estimates.

Standardization: mean/std fit on each fold's train split only (never on that fold's val
or test), clipped to ±10 SD -- same as `src/sfx2/data.standardize`, just refit per fold.

## Model & training recipe

`LSTMBaseline`: 1-layer LSTM, hidden_size=32, linear head -- identical architecture and
defaults to `src/sfx2/models.LSTMBaseline`. AdamW, lr=1e-3, batch 128, up to 40 epochs,
early stop on val loss with patience 5 -- identical recipe to `src/sfx2/train.train_model`.
This is a literal baseline: no architecture search, no tuning beyond what Phase 0's
dummy pipeline already used. Gradient clipping (`max_norm=1.0`) was added as a general
stability safety net after an earlier un-clipped run produced NaN losses.

## Class imbalance (flagged design choice, two iterations)

Real Cycle 24 M-class positive rate is ~0.025% after NaN-filtering (75/296,630) -- far
more extreme than Phase 0's synthetic smoke test.

**Attempt 1 -- class-weighted BCE** (`pos_weight = n_negative / n_positive`, standard
practice, e.g. Liu et al. 2019): confirmed real-data run still collapsed to
TSS=HSS=0.0 (always predicts "no flare"). Root cause: with batch_size=128 and a ~0.03%
positive rate, over 99% of mini-batches contain zero positive examples, so pos_weight
-- which only rescales the loss *of a batch that already has a positive* -- never gets
a chance to act.

**Attempt 2 -- class-balanced batch sampling** (adopted): draw each epoch's training
indices via inverse-class-frequency sampling with replacement instead of a plain
permutation (`balanced_sampling=True` in `src/sfx2/train.train_model`), so positive
examples appear throughout training regardless of their rate in the raw data. This
is what actually produced a non-degenerate model (confirmed: TSS~0.5-0.8 across the 5
CV folds). Use `balanced_sampling` XOR `pos_weight`, not both (stacking both would
overcorrect toward over-predicting positive).

Caveat this introduces: training on an artificially rebalanced ~50/50 class ratio
biases the model's *raw* output probabilities away from the true ~0.025% rate, so BSS
and reliability look bad until Phase 3's calibration step corrects for it (see "Final
result" above).

## Threshold selection

TSS is extremely sensitive to the 0.5 cutoff under this much imbalance. Per fold, the
threshold is selected by scanning all unique predicted probabilities on that fold's
*validation* split only (`metrics.best_threshold_by_tss`, never on test, to avoid
threshold leakage) and applied to that fold's test partition -- standard practice in the
solar-flare forecasting literature (e.g. Bloomfield et al. 2012).

## Compute

Runs locally on the laptop CPU (not Kaggle): the two Cycle 24 parquet files had already
been downloaded to `~/Downloads` earlier in Phase 1, before the "keep everything on
Kaggle" decision, so no new large download was needed. `scripts/kaggle_03_phase2_lstm_baseline.py`
is kept as an exact Kaggle-notebook mirror of the same logic (self-contained cells) in
case Kaggle/GPU compute is needed for Phase 3's heavier transformer runs.

## Metrics reported

Per-fold and pooled (out-of-fold) TSS, HSS, Brier score, BSS (vs. train-prevalence
climatology), and ECE -- both at threshold 0.5 and at the val-selected threshold, via
`src/sfx2/metrics.summarize`. No calibration or conformal prediction applied yet
(Phase 3).
