"""Builds the 3 real matplotlib figures referenced by paper/results.md, from the
actual real-run result JSONs (no fabricated numbers):
- fig1_tss_by_fold_and_cycle.png: per-fold TSS (Phase2 LSTM vs Phase3 Transformer,
  mean+-std across seeds) + headline mean+-std TSS across Phase 2/3/4.
- fig2_conformal_coverage.png: coverage_flare, global vs Mondrian conformal,
  Phase 3 (within-cycle) vs Phase 4 (cross-cycle).
- fig3_calibration_bss.png: raw vs BSS-Platt-calibrated BSS, Phase 3 vs Phase 4.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P2 = json.loads((ROOT / "results/phase2_lstm_baseline/phase2_lstm_baseline_cv_results.json").read_text())
P3 = json.loads((ROOT / ".kaggle_push_phase3/output4/out/phase3_transformer_cv_results.json").read_text())
P4 = json.loads((ROOT / ".kaggle_push_phase4/output_v5/out/phase4_cross_cycle_results.json").read_text())

# Palette: colorblind-safe, consistent across figures.
C_LSTM = "#4477AA"
C_TRANSFORMER = "#EE6677"
C_GLOBAL = "#BBBBBB"
C_MONDRIAN = "#228833"
C_RAW = "#CCBB44"
C_CAL = "#66CCEE"
GRID_COLOR = "#dddddd"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------------- Figure 1 ---
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})

ax = axes[0]
folds = [f["fold"] for f in P3["per_fold"]]
p3_tss_mean = [f["tss_mean"] for f in P3["per_fold"]]
p3_tss_std = [f["tss_std"] for f in P3["per_fold"]]
p2_fold_lookup = {f["fold"]: f["tss"] for f in P2["per_fold"]}
p2_tss = [p2_fold_lookup[f] for f in folds]

x = np.arange(len(folds))
width = 0.35
ax.bar(x - width / 2, p2_tss, width, label="Phase 2: LSTM (24 feat.)", color=C_LSTM)
ax.bar(x + width / 2, p3_tss_mean, width, yerr=p3_tss_std, capsize=3,
       label="Phase 3: Transformer (17 feat., mean±std/5 seeds)", color=C_TRANSFORMER)
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {f}" for f in folds])
ax.set_ylabel("TSS")
ax.set_title("(a) Per-fold TSS on Cycle 24", fontsize=10.5)
ax.axhline(0, color="#888888", linewidth=0.8)
ax.legend(fontsize=7.5, loc="upper right", frameon=False)

ax2 = axes[1]
labels = ["Phase 2\nLSTM\n(C24, 24f)", "Phase 3\nTransformer\n(C24, 17f)", "Phase 4\nTransformer\n(C24→C25, 17f)"]
means = [P2["mean_tss_across_folds"], P3["mean_pooled_tss_across_seeds"], P4["mean_tss_across_seeds"]]
stds = [P2["std_tss_across_folds"], P3["std_pooled_tss_across_seeds"], P4["std_tss_across_seeds"]]
colors_bar = [C_LSTM, C_TRANSFORMER, C_TRANSFORMER]
bars = ax2.bar(labels, means, yerr=stds, capsize=4, color=colors_bar,
                edgecolor="white", linewidth=0.6)
bars[2].set_alpha(0.65)
ax2.set_ylabel("Mean TSS ± std")
ax2.set_title("(b) Headline TSS by phase", fontsize=10.5)
ax2.set_ylim(0, 0.8)
for bar, m in zip(bars, means):
    ax2.annotate(f"{m:.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                 textcoords="offset points", xytext=(0, 10 if False else 14), ha="center", fontsize=8.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_tss_by_fold_and_cycle.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Wrote fig1_tss_by_fold_and_cycle.png")

# ---------------------------------------------------------------- Figure 2 ---
fig, ax = plt.subplots(figsize=(7.2, 4.0))

groups = ["Phase 3\n(within-cycle 24,\n25 fold×seed runs)", "Phase 4\n(cross-cycle 24→25,\n5 seed runs)"]
global_cov = [P3["mean_coverage_flare_global_overall"], P4["mean_coverage_flare_global_across_seeds"]]
mondrian_cov = [P3["mean_coverage_flare_mondrian_overall"], P4["mean_coverage_flare_mondrian_across_seeds"]]
mondrian_std = [P3["std_coverage_flare_mondrian_overall"], P4["std_coverage_flare_mondrian_across_seeds"]]

x = np.arange(len(groups))
width = 0.32
ax.bar(x - width / 2, global_cov, width, label="Global (pooled) conformal", color=C_GLOBAL, edgecolor="white")
ax.bar(x + width / 2, mondrian_cov, width, yerr=mondrian_std, capsize=4,
       label="Mondrian (label-conditional) conformal", color=C_MONDRIAN, edgecolor="white")
ax.axhline(0.90, color="#aa3333", linewidth=1.1, linestyle="--", label="Target coverage (1−α = 0.90)")
ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylabel("coverage_flare")
ax.set_ylim(0, 1.18)
ax.set_title("Flare-class conformal coverage: global vs. Mondrian (α = 0.1)", fontsize=10.5, pad=14)
for xi, g, m in zip(x, global_cov, mondrian_cov):
    ax.annotate(f"{g:.3f}", (xi - width / 2, g), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
    ax.annotate(f"{m:.3f}", (xi + width / 2, m), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
ax.legend(fontsize=8.5, loc="center right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#dddddd", ncol=1)
fig.tight_layout()

fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_conformal_coverage.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Wrote fig2_conformal_coverage.png")

# ---------------------------------------------------------------- Figure 3 ---
# Raw BSS: the pooled calibrated BSS headline is persisted directly in each phase's
# result JSON; the raw (pre-calibration) pooled BSS is averaged here from each
# per-seed record's probabilistic_raw block in the real JSON (not fabricated).
p3_raw_bss = float(np.mean([s["pooled_bss_raw"] for s in P3["per_seed_pooled"]]))
p4_raw_bss = float(np.mean([s["probabilistic_raw"]["bss"] for s in P4["per_seed"]]))

raw_bss = [p3_raw_bss, p4_raw_bss]
cal_bss = [P3["mean_pooled_bss_calibrated_across_seeds"], P4["mean_bss_calibrated_across_seeds"]]
groups = ["Phase 3\n(within-cycle 24)", "Phase 4\n(cross-cycle 24→25)"]

# Raw BSS magnitude (-8.44 vs -0.067) differs by >2 orders of magnitude between phases
# (base-rate sensitivity of Brier skill score under Cycle24's 0.025% vs Cycle25's 3.86%
# positive rate) -- a single shared axis would flatten one series to invisibility, so raw
# and calibrated BSS get their own panels with independent y-scales.
fig, (ax_raw, ax_cal) = plt.subplots(1, 2, figsize=(9.0, 4.0))

x = np.arange(len(groups))
width = 0.5

ax_raw.bar(x, raw_bss, width, color=C_RAW, edgecolor="white")
ax_raw.axhline(0, color="#888888", linewidth=0.8)
ax_raw.set_xticks(x)
ax_raw.set_xticklabels(groups)
ax_raw.set_ylabel("Brier Skill Score (BSS)")
ax_raw.set_title("(a) Raw (pre-calibration) BSS", fontsize=10.5)
for xi, r in zip(x, raw_bss):
    ax_raw.annotate(f"{r:.3f}", (xi, r), textcoords="offset points",
                     xytext=(0, 6 if r >= 0 else -16), ha="center", fontsize=8.5)

ax_cal.bar(x, cal_bss, width, color=C_CAL, edgecolor="white")
ax_cal.axhline(0, color="#888888", linewidth=0.8)
ax_cal.set_xticks(x)
ax_cal.set_xticklabels(groups)
ax_cal.set_ylabel("Brier Skill Score (BSS)")
ax_cal.set_title("(b) BSS-Platt calibrated BSS", fontsize=10.5)
y_pad = max(0.01, 0.25 * max(abs(v) for v in cal_bss))
ax_cal.set_ylim(min(cal_bss) - y_pad, max(0.01, max(cal_bss) + y_pad))
for xi, c in zip(x, cal_bss):
    ax_cal.annotate(f"{c:.3f}", (xi, c), textcoords="offset points",
                     xytext=(0, 6 if c >= 0 else -16), ha="center", fontsize=8.5)

fig.suptitle("Raw vs. BSS-Platt calibrated Brier Skill Score", fontsize=11.5, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_calibration_bss.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Wrote fig3_calibration_bss.png")

print("\nALL FIGURES BUILT FROM REAL RESULT JSONs")
