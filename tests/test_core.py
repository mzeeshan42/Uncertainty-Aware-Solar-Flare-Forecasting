"""Fast, dependency-light checks on fabricated numbers only (no data download, no
training). Run before touching real data:

    python tests/test_core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2 import conformal, metrics  # noqa: E402
from sfx2.calibration import BSSPlattCalibrator  # noqa: E402
from sfx2.data import four_way_split, make_synthetic_dataset, standardize  # noqa: E402

n_checks = 0


def check(name: str, condition: bool):
    global n_checks
    n_checks += 1
    if not condition:
        raise AssertionError(f"FAILED: {name}")
    print(f"  ok: {name}")


def main():
    # --- metrics ---
    y = np.array([1, 1, 0, 0])
    p_perfect = np.array([1.0, 1.0, 0.0, 0.0])
    check("perfect forecast has brier 0", metrics.brier_score(y, p_perfect) == 0.0)
    check("perfect forecast has tss 1", metrics.tss(y, (p_perfect >= 0.5).astype(int)) == 1.0)

    p_climatology = np.full(4, y.mean())
    check(
        "climatology forecast has bss ~0",
        abs(metrics.brier_skill_score(y, p_climatology)) < 1e-9,
    )

    rng = np.random.default_rng(0)
    y_big = rng.binomial(1, 0.3, size=2000)
    p_true = np.where(y_big == 1, 0.3, 0.3)  # constant forecast = true rate
    ece = metrics.expected_calibration_error(y_big, np.full(2000, 0.3))
    check("ECE of a constant-rate forecast is small", ece < 0.05)

    # --- region-disjoint split ---
    ds = make_synthetic_dataset(n_regions=40, windows_per_region=10, seed=1)
    train, val, cal, test = four_way_split(ds, seed=1)
    all_regions = [set(d.region_id) for d in (train, val, cal, test)]
    no_overlap = all(
        len(all_regions[i] & all_regions[j]) == 0
        for i in range(4)
        for j in range(i + 1, 4)
    )
    check("four-way split has zero region overlap", no_overlap)
    check(
        "every region accounted for",
        sum(len(r) for r in all_regions) == len(np.unique(ds.region_id)),
    )

    train_s, val_s, cal_s, test_s = standardize(train, val, cal, test)
    check(
        "standardized train features have ~zero mean",
        np.allclose(train_s.X.reshape(-1, train_s.X.shape[-1]).mean(axis=0), 0, atol=1e-5),
    )

    # --- calibration moves probabilities toward the Brier-optimal direction ---
    rng = np.random.default_rng(2)
    z = rng.normal(2.0, 1.0, size=500)  # overconfident logits
    y_cal = rng.binomial(1, 0.3, size=500)  # but true rate is only 0.3
    raw_p = 1 / (1 + np.exp(-z))
    brier_before = metrics.brier_score(y_cal, raw_p)
    calibrator = BSSPlattCalibrator().fit(z, y_cal)
    brier_after = metrics.brier_score(y_cal, calibrator.predict_proba(z))
    check("BSS-Platt calibration does not increase Brier score on its own fit set", brier_after <= brier_before)

    # --- split conformal coverage, roughly at target on exchangeable data ---
    rng = np.random.default_rng(3)
    n = 4000
    y_conf = rng.binomial(1, 0.3, size=n)
    p_conf = np.clip(y_conf * 0.6 + rng.normal(0.3, 0.15, size=n), 0.01, 0.99)
    half = n // 2
    alpha = 0.1
    qhat = conformal.calibrate_threshold(y_conf[:half], p_conf[:half], alpha)
    in1, in0 = conformal.predict_sets(p_conf[half:], qhat)
    cov = metrics.coverage_and_width(y_conf[half:], in1, in0)
    check(
        f"marginal coverage near {1 - alpha} (got {cov['coverage_overall']:.3f})",
        abs(cov["coverage_overall"] - (1 - alpha)) < 0.05,
    )

    print(f"\nALL {n_checks} CHECKS PASSED")


if __name__ == "__main__":
    main()
