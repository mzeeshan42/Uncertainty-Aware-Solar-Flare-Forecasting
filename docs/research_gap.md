# Research gap (from the literature review)

Source: `Literature Review: Uncertainty-Aware Probabilistic Solar Flare Forecasting from
Multivariate Time Series` (Mohsin, Nov 5 2026). Full text kept at
`docs/literature_review_source_text.txt` for reference; do not rewrite it — this project
only adds the Methodology / Results / Discussion chapters that follow it.

## The gap this project fills

1. Reliable, calibrated probabilities exist (Nishizuka et al. 2020 "DeFN-R"; Abduallah et
   al. 2023 "SolarFlareNet") but none of the reviewed papers gives a **per-forecast
   confidence range** (prediction interval or "unsure" flag).
2. Cross-solar-cycle robustness has been studied (Wang et al. 2020; Goodwin et al. 2024)
   but only with LSTMs or simple classifiers (decision tree / SVM / MLP) — never a
   transformer.
3. Ahmadzadeh et al. (2021) showed naive time-slice splitting leaks information between
   train/test because neighbouring slices of the same active region look alike ("temporal
   coherence"). Every split in this project partitions by **active region**, never by time
   slice.
4. A March 2026 preprint (Hong et al.) does conformal-style uncertainty but on full-disk
   images + regression, not historical multivariate time series, and is not peer-reviewed.

## Proposed contribution (this project)

An uncertainty-aware transformer that:
- Outputs a BSS-calibrated probability (style of DeFN-R) **and** a per-forecast confidence
  interval via split conformal prediction (fallback: deep ensembles / MC dropout).
- Trains on Solar Cycle 24 (SWAN-SF, ends Dec 2018) and evaluates out-of-sample on a
  self-built Solar Cycle 25 set (SHARP + GOES records).
- Uses active-region-level train/val/test splits throughout.
- Is compared against an LSTM baseline (Liu et al. 2019 style) trained on the *same*
  splits — never against numbers quoted from other papers' different data/splits.

## Hard rule

Every number in Results comes from a run with logs in `docs/EXPERIMENT_LOG.md`. If the
transformer underperforms the baseline on any metric, Discussion says so and explains why,
rather than omitting or rounding favourably. Any approximation of a cited paper's method
(rather than an exact reproduction) is flagged where it happens.
