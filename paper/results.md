## 3. Results

### 3.1 Summary Across All Phases

Table 1 summarizes the classification, probabilistic calibration, and conformal coverage results across Phase 2 (LSTM baseline), Phase 3 (within-Cycle 24 Transformer), and Phase 4 (cross-Cycle 24 to 25 Transformer).

| Phase & Model | Feat. | Protocol | TSS (Mean±Std) | HSS | Cal. BSS | Cov. Global | Cov. Mondrian |
|---|---|---|---|---|---|---|---|
| Phase 2: LSTM Baseline | 24 | C24 5-fold CV (1 seed) | **0.664 ± 0.099** | 0.0015 | -15.7 (raw) | — | — |
| Phase 3: Transformer (v4, superseded) | 24 | C24 5-fold × 5 seeds | 0.564 ± 0.070 | — | — | 0.000 | 0.905 ± 0.066 |
| Phase 3: Transformer (v5, final) | 17 | C24 5-fold × 5 seeds | 0.517 ± 0.075 | 0.0033 | -0.018 ± 0.016 | 0.000 | **0.937 ± 0.041** |
| Phase 4: Transformer (v5, final) | 17 | C24 → C25 (5 seeds) | 0.491 ± 0.041 | **0.176** | -0.031 ± 0.003 | 0.000 | **0.904 ± 0.044** |

*Table 1. Headline metrics across all experimental phases. Phase 3 (v4) is retained for transparency alongside the final 17-feature Phase 3 (v5) and Phase 4 runs.*

### 3.2 Classification Skill (Within-Cycle and Cross-Cycle)

On within-Cycle 24 5-fold CV, the capacity-matched `TinyFlareTransformer` (17 features) achieves a mean pooled TSS of **0.517 ± 0.075** across 5 seeds (per-seed range 0.429–0.645), which **underperforms the Phase 2 LSTM baseline (0.664 ± 0.099)**. When evaluated on the external Cycle 25 dataset (Phase 4), mean TSS drops modestly to **0.491 ± 0.041** (per-seed range 0.444–0.558). Mean HSS increases from 0.0033 in Cycle 24 to **0.176** in Cycle 25 due to Cycle 25's higher M-class positive rate (3.859% vs. 0.0253%).

![](figures/fig1_tss_by_fold_and_cycle.png)

*Figure 1. Left: Per-fold TSS on Cycle 24 for Phase 2 LSTM (24 features) vs. Phase 3 Transformer (17 features, mean ± std across 5 seeds). Right: Headline mean ± std TSS across Phases 2, 3, and 4.*

### 3.3 Conformal Coverage: Global vs. Mondrian

Global (pooled) split conformal prediction fails completely on the minority flare class in every run: **`coverage_flare = 0.000`** across all 25 within-cycle runs (Phase 3) and all 5 cross-cycle runs (Phase 4), because the single pooled quantile `qhat` is dominated by the ~99.97% no-flare calibration scores.

Mondrian (label-conditional) split conformal prediction resolves this failure:
- **Within-Cycle 24 (Phase 3):** `coverage_flare` increases from **0.000** to **0.937 ± 0.041**, exceeding the 90% target.
- **Cross-Cycle 24 to 25 (Phase 4):** `coverage_flare` reaches **0.904 ± 0.044** on unseen Cycle 25 data, with a mean prediction-set size of **1.295** (reflecting "unsure" `{flare, no-flare}` sets on ambiguous windows).

![](figures/fig2_conformal_coverage.png)

*Figure 2. Flare-class conformal coverage (`coverage_flare`) at `alpha = 0.1` (90% target). Global split conformal collapses to 0.000, whereas Mondrian conformal achieves 0.937 (Phase 3) and 0.904 (Phase 4).*

### 3.4 Probabilistic Calibration

BSS-Platt calibration substantially corrects the probability distortion introduced by balanced batch sampling, improving pooled BSS from strongly negative raw values to near-climatology levels (**-0.018 ± 0.016** in Phase 3; **-0.031 ± 0.003** in Phase 4).

![](figures/fig3_calibration_bss.png)

*Figure 3. Raw vs. BSS-Platt calibrated Brier Skill Score (BSS) in Phase 3 and Phase 4.*
