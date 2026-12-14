"""Generate real matplotlib figures for Phase 5 from logged experiment JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P2_JSON = ROOT / "results" / "phase2_lstm_baseline" / "phase2_lstm_baseline_cv_results.json"
P3_JSON = ROOT / ".kaggle_push_phase3" / "output4" / "out" / "phase3_transformer_cv_results.json"
P4_JSON = ROOT / ".kaggle_push_phase4" / "output_v5" / "out" / "phase4_cross_cycle_results.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
    "grid.color": "#e8e5dc",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})


def main():
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))
    p4 = json.loads(P4_JSON.read_text(encoding="utf-8"))

    # --- Figure 1: Per-fold TSS (Phase 2 vs Phase 3) + Phase 4 Cross-Cycle ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    folds = [f["fold"] for f in p3["per_fold"]]
    p2_tss = [f["tss"] for f in p2["per_fold"]]
    p3_tss_m = [f["tss_mean"] for f in p3["per_fold"]]
    p3_tss_s = [f["tss_std"] for f in p3["per_fold"]]

    x = np.arange(len(folds))
    w = 0.36
    ax1.bar(x - w / 2, p2_tss, width=w, color="#4a7c59", label="Phase 2: LSTM (24 feat, 1 seed)")
    ax1.bar(x + w / 2, p3_tss_m, width=w, yerr=p3_tss_s, capsize=3, color="#2563eb",
            label="Phase 3: Transformer (17 feat, 5 seeds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in folds])
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("True Skill Statistic (TSS)")
    ax1.set_title("Within-Cycle 24 (5-Fold Partition CV)")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right panel: Summary comparison (mean +/- std)
    labels = ["Phase 2\nLSTM\n(C24, 24f)", "Phase 3\nTransf.\n(C24, 17f)", "Phase 4\nTransf.\n(C24->C25)"]
    means = [p2["mean_tss_across_folds"], p3["mean_pooled_tss_across_seeds"], p4["mean_tss_across_seeds"]]
    stds = [p2["std_tss_across_folds"], p3["std_pooled_tss_across_seeds"], p4["std_tss_across_seeds"]]
    colors_bar = ["#4a7c59", "#2563eb", "#d97706"]
    xb = np.arange(len(labels))
    bars = ax2.bar(xb, means, yerr=stds, capsize=4, width=0.52, color=colors_bar)
    for bar, m, s in zip(bars, means, stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + s + 0.025, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 0.92)
    ax2.set_title("Headline TSS (Mean ± Std)")
    ax2.grid(axis="y", alpha=0.7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_tss_by_fold_and_cycle.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: Conformal Coverage (Global vs Mondrian) ---
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    groups = ["Phase 3: Within-Cycle 24\n(25 runs: 5 folds × 5 seeds)", "Phase 4: Cross-Cycle 24→25\n(5 seeds on external Cycle 25)"]
    glob_cov = [p3["mean_coverage_flare_global_overall"], p4["mean_coverage_flare_global_across_seeds"]]
    mond_cov = [p3["mean_coverage_flare_mondrian_overall"], p4["mean_coverage_flare_mondrian_across_seeds"]]
    mond_std = [p3["std_coverage_flare_mondrian_overall"], p4["std_coverage_flare_mondrian_across_seeds"]]

    xg = np.arange(len(groups))
    w = 0.32
    ax.bar(xg - w / 2, glob_cov, width=w, color="#dc2626", label="Global Split Conformal (pooled qhat)")
    bars_m = ax.bar(xg + w / 2, mond_cov, width=w, yerr=mond_std, capsize=4, color="#2563eb",
                    label="Mondrian Split Conformal (per-class qhat)")
    ax.axhline(0.90, color="#1f1f1f", linestyle="--", linewidth=1.2, label="Target Coverage (1 - α = 0.90)")

    for bar, m, s in zip(bars_m, mond_cov, mond_std):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.025, f"{m:.3f} ± {s:.3f}",
                ha="center", va="bottom", fontsize=9)
    for i in range(len(groups)):
        ax.text(xg[i] - w / 2, 0.025, "0.000", ha="center", va="bottom", fontsize=9, color="#dc2626", fontweight="bold")

    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Flare-Class Coverage (coverage_flare)")
    ax.set_title("Minority-Class Conformal Coverage: Global vs. Mondrian")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_conformal_coverage.png", dpi=220)
    plt.close(fig)

    # --- Figure 3: BSS-Platt Calibration Impact ---
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    p3_bss_raw = float(np.mean([s["pooled_bss_raw"] for s in p3["per_seed_pooled"]]))
    p3_bss_cal = p3["mean_pooled_bss_calibrated_across_seeds"]
    p4_bss_raw = float(np.mean([s["probabilistic_raw"]["bss"] for s in p4["per_seed"]]))
    p4_bss_cal = p4["mean_bss_calibrated_across_seeds"]

    stages = ["Phase 3: Within-Cycle 24\n(Transformer, 17 feat)", "Phase 4: Cross-Cycle 24→25\n(Transformer, 17 feat)"]
    raw_vals = [p3_bss_raw, p4_bss_raw]
    cal_vals = [p3_bss_cal, p4_bss_cal]
    xs = np.arange(len(stages))
    w = 0.32
    b1 = ax.bar(xs - w / 2, raw_vals, width=w, color="#9ca3af", label="Raw Probabilities (balanced-sampling bias)")
    b2 = ax.bar(xs + w / 2, cal_vals, width=w, color="#0d9488", label="BSS-Platt Calibrated Probabilities")
    ax.axhline(0.0, color="#1f1f1f", linewidth=0.9)
    for bar, v in zip(b1, raw_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v - 0.12, f"{v:.2f}", ha="center", va="top", fontsize=9)
    for bar, v in zip(b2, cal_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v - 0.12, f"{v:.3f}", ha="center", va="top", fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=9.5)
    ax.set_ylabel("Brier Skill Score (BSS)")
    ax.set_title("Effect of BSS-Platt Calibration on Probabilistic Skill")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_calibration_bss.png", dpi=220)
    plt.close(fig)

    print("Generated 3 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
