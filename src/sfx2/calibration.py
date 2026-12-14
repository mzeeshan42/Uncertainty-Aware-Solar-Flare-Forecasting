"""Post-hoc calibration, fit to optimise Brier skill score rather than log-loss -- the
DeFN-R recipe (Nishizuka et al. 2020): keep the model, change what calibration optimises
for, so the output probability tracks the observed event rate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class BSSPlattCalibrator:
    """p = sigmoid(a * z + b), with (a, b) chosen to minimise the Brier score (not
    log-loss) on a held-out calibration partition.
    """

    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, z: np.ndarray, y: np.ndarray) -> "BSSPlattCalibrator":
        z = np.asarray(z, dtype=float)
        y = np.asarray(y, dtype=float)

        def brier_loss(params):
            a, b = params
            p = 1.0 / (1.0 + np.exp(-(a * z + b)))
            return float(np.mean((p - y) ** 2))

        # Bounded L-BFGS-B, not unconstrained Nelder-Mead: on a small, extremely
        # imbalanced calibration fold (single-digit positives), unconstrained Brier
        # minimization can run away to a near-saturated (a, b) that drives almost every
        # probability to 0 or 1 -- this produced a degenerate split-conformal qhat=0.0
        # (100% empty prediction sets) on a real Phase 3 fold. a>0 is enforced since a
        # well-trained model's logit should be positively associated with the true label.
        result = minimize(
            brier_loss, x0=np.array([1.0, 0.0]), method="L-BFGS-B",
            bounds=[(1e-3, 50.0), (-50.0, 50.0)],
        )
        self.a, self.b = result.x
        return self

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))
