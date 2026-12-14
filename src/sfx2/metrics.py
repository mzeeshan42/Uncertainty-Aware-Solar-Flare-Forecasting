"""Scoring metrics shared by the baseline and the transformer.

TSS/HSS follow the standard 2x2 contingency definitions used across the solar-flare
forecasting literature (e.g. Bobra & Couvidat 2015; Liu et al. 2019). BSS follows Brier
(1950) against a climatology (training-prevalence) reference forecast.
"""
from __future__ import annotations

import numpy as np


def _contingency(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return tp, fp, fn, tn


def tss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, fp, fn, tn = _contingency(y_true, y_pred)
    pod = tp / (tp + fn) if (tp + fn) else 0.0
    pofd = fp / (fp + tn) if (fp + tn) else 0.0
    return pod - pofd


def hss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, fp, fn, tn = _contingency(y_true, y_pred)
    n = tp + fp + fn + tn
    expected_correct = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n if n else 0.0
    denom = n - expected_correct
    return (tp + tn - expected_correct) / denom if denom else 0.0


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y_true) ** 2))


def brier_skill_score(y_true: np.ndarray, p: np.ndarray, p_ref: float | None = None) -> float:
    y_true = np.asarray(y_true, dtype=float)
    if p_ref is None:
        p_ref = float(np.mean(y_true))
    bs = brier_score(y_true, p)
    bs_ref = brier_score(y_true, np.full_like(y_true, p_ref))
    return 1.0 - bs / bs_ref if bs_ref > 0 else float("nan")


def reliability_curve(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10):
    """Returns (bin_mean_pred, bin_frac_pos, bin_counts) for a reliability diagram."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    mean_pred = np.full(n_bins, np.nan)
    frac_pos = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = bin_idx == b
        counts[b] = int(mask.sum())
        if counts[b] > 0:
            mean_pred[b] = p[mask].mean()
            frac_pos[b] = y_true[mask].mean()
    return mean_pred, frac_pos, counts


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    mean_pred, frac_pos, counts = reliability_curve(y_true, p, n_bins)
    n = counts.sum()
    if n == 0:
        return float("nan")
    valid = counts > 0
    return float(np.sum(counts[valid] * np.abs(mean_pred[valid] - frac_pos[valid])) / n)


def coverage_and_width(y_true: np.ndarray, in_set_pos: np.ndarray, in_set_neg: np.ndarray):
    """For split-conformal classification sets over the two labels {0, 1}.

    in_set_pos[i] is True if label 1 (flare) is included in window i's prediction set;
    in_set_neg[i] likewise for label 0. Returns overall coverage, per-class coverage and
    the mean set size (1 or 2; a set can never be empty by construction here).
    """
    y_true = np.asarray(y_true).astype(int)
    in_set_pos = np.asarray(in_set_pos, dtype=bool)
    in_set_neg = np.asarray(in_set_neg, dtype=bool)
    set_size = in_set_pos.astype(int) + in_set_neg.astype(int)
    covered = np.where(y_true == 1, in_set_pos, in_set_neg)
    out = {
        "coverage_overall": float(covered.mean()),
        "mean_set_size": float(set_size.mean()),
        "empty_set_frac": float(np.mean(set_size == 0)),
    }
    for cls, name in ((1, "flare"), (0, "no_flare")):
        mask = y_true == cls
        out[f"coverage_{name}"] = float(covered[mask].mean()) if mask.any() else float("nan")
    return out


def best_threshold_by_tss(y_true: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Scans candidate thresholds (every unique predicted probability) and returns the
    (threshold, tss) pair that maximizes TSS -- standard practice in the solar-flare
    forecasting literature (e.g. Bloomfield et al. 2012) given how sensitive TSS is to
    the 0.5 cutoff under heavy class imbalance. Must be called on a *validation* set,
    never on the test set the final number is reported on, to avoid threshold leakage.
    """
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    candidates = np.unique(p)
    best_t, best_tss = 0.5, -2.0
    for t in candidates:
        cur = tss(y_true, (p >= t).astype(int))
        if cur > best_tss:
            best_tss, best_t = cur, float(t)
    return best_t, best_tss


def summarize(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "tss": tss(y_true, y_pred),
        "hss": hss(y_true, y_pred),
        "brier": brier_score(y_true, p),
        "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }


def probabilistic_summary(y_true: np.ndarray, p: np.ndarray) -> dict:
    """Brier/BSS/ECE only -- no tss/hss, no threshold. Use this to compare a raw vs.
    calibrated probability for the SAME classifier: a monotonic calibration transform
    doesn't change discrimination (tss/hss are a property of the score ranking, which
    calibration preserves), so there's no principled reason to re-select a threshold on
    calibrated probabilities. Doing that anyway is unstable at small sample sizes --
    re-deriving a threshold on a handful of positive examples in calibrated (compressed)
    probability space gave TSS=HSS=0.0 in every fold on a real, extremely imbalanced
    run. Report tss/hss once (via summarize on the raw score), and use this function to
    see what calibration did to probability quality.
    """
    return {
        "brier": brier_score(y_true, p),
        "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }
