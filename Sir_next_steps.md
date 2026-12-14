Please do the following in order.

STEP 0: CHECK THE DATA
The paper reports only 75 flare windows out of 296,630 (0.025%). Published SWAN-SF counts are about 6,234 out of 331,186 (1.9%). Check the label reading and the NaN filter, then rerun everything.

A. MAKE THE PROTOCOL THE CONTRIBUTION
1. Active-region-disjoint training, validation, calibration and test sets, with flare counts for each.
2. A minimum number of calibration flares before reporting coverage.
3. Coverage for flare and no-flare separately, with how often the model says flare, no flare or unsure.
4. Compare Mondrian with weighted or adaptive conformal prediction for the shift to Cycle 25.
5. Intervals resampled by active region, not by window.

B. PROVE IT WORKS
1. Remove one step at a time and show what goes wrong.
2. Test on simulated data with known answers.
3. Use logistic regression, SVM, LSTM and Transformer, with the same features, splits and 5 seeds.
4. Compare with ensemble and MC dropout.
5. Report M-class and X-class on both cycles.

C. CORRECT THE WRITING
1. Don't call the model well calibrated while the Brier skill score is negative.
2. Don't claim a formal coverage guarantee across solar cycles.
3. Remove "Phase 2/3/4", "v4 superseded", "standing methodological commitment" and the note about Anthropic fonts.
4. Add authors, related work, conclusion, and code and data availability.

SUGGESTED TITLE
"A Reliability Protocol for Flare Forecasting under Class Imbalance and Solar-Cycle Shift"

STRUCTURE
Introduction, related work, protocol, validation design, results, when to use it, limitations, conclusion.
