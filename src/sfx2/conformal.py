"""Split conformal prediction for the binary flare / no-flare label, giving each forecast
a prediction *set* ({flare}, {no-flare}, {flare, no-flare} = "unsure", or in principle {})
with a marginal coverage guarantee at level 1 - alpha (Vovk et al. 2005; Angelopoulos &
Bates 2023). This is the "per-forecast confidence range" the literature review found
missing. Deep-ensemble / MC-dropout spread (models.TinyFlareTransformer.mc_dropout_predict)
is the Phase 3 fallback if this proves awkward for a given metric.
"""
from __future__ import annotations

import numpy as np


def nonconformity(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """s(x, y) = 1 - p(y | x): small when the model was confident and correct."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    p_true_class = np.where(y == 1, p, 1 - p)
    return 1.0 - p_true_class


def calibrate_threshold(cal_y: np.ndarray, cal_p: np.ndarray, alpha: float) -> float:
    """The split-conformal quantile from the calibration partition only."""
    scores = nonconformity(cal_y, cal_p)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def predict_sets(p: np.ndarray, qhat: float) -> tuple[np.ndarray, np.ndarray]:
    """For each window, whether label 1 (flare) and label 0 (no-flare) are in the set."""
    p = np.asarray(p, dtype=float)
    score_for_1 = 1.0 - p  # nonconformity if the true label were 1
    score_for_0 = p        # nonconformity if the true label were 0
    in_set_1 = score_for_1 <= qhat
    in_set_0 = score_for_0 <= qhat
    return in_set_1, in_set_0


def calibrate_threshold_mondrian(
    cal_y: np.ndarray, cal_p: np.ndarray, alpha: float
) -> dict:
    """Label-conditional ("Mondrian") split conformal (Vovk et al. 2005, sec. 4.3): a
    separate qhat per true class, each from that class's own cal-fold nonconformity
    scores only. Targets per-class (not just marginal) coverage -- directly addresses a
    single global qhat's tendency, under extreme class imbalance, to be set almost
    entirely by the majority class and so give ~0% coverage for the minority (flare)
    class, since a pooled quantile is dominated by the ~99.97% no-flare scores.

    Each class's qhat is only as reliable as that class's own cal-fold sample count --
    with very few calibration-fold positives (extreme imbalance), qhat for class 1 is a
    high-variance estimate from a handful of points. This is a known, inherent limit of
    Mondrian conformal at this imbalance level, not a bug; report the cal-fold positive
    count alongside any coverage number that used it.
    """
    cal_y = np.asarray(cal_y, dtype=int)
    cal_p = np.asarray(cal_p, dtype=float)
    scores = nonconformity(cal_y, cal_p)
    qhats = {}
    for cls in (0, 1):
        mask = cal_y == cls
        n = int(mask.sum())
        if n == 0:
            qhats[cls] = 1.0  # no cal data for this class: maximally conservative (always include)
            continue
        cls_scores = scores[mask]
        q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        qhats[cls] = float(np.quantile(cls_scores, q_level, method="higher"))
    return qhats


def predict_sets_mondrian(p: np.ndarray, qhats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Like predict_sets, but label-1 membership uses qhats[1] (calibrated on class-1
    cal examples only) and label-0 membership uses qhats[0] (class-0 cal examples only)."""
    p = np.asarray(p, dtype=float)
    score_for_1 = 1.0 - p
    score_for_0 = p
    in_set_1 = score_for_1 <= qhats[1]
    in_set_0 = score_for_0 <= qhats[0]
    return in_set_1, in_set_0
