"""Phase 0: run the *entire* pipeline on tiny synthetic data, end to end, so we know
nothing is structurally broken before touching any real data (per the project plan).

Nothing here is a real result -- it is a synthetic sanity check only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2 import conformal, metrics  # noqa: E402
from sfx2.calibration import BSSPlattCalibrator  # noqa: E402
from sfx2.data import four_way_split, make_synthetic_dataset, standardize  # noqa: E402
from sfx2.models import LSTMBaseline, TinyFlareTransformer  # noqa: E402
from sfx2.train import predict_logits, sigmoid, train_model  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase0_dummy"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_model(name: str, model, train, val, cal, test) -> dict:
    print(f"\n=== {name} ===")
    info = train_model(model, train, val, max_epochs=6, patience=3, seed=0)
    print(f"  wall clock: {info['wall_clock_s']:.2f}s")

    cal_p_raw = sigmoid(predict_logits(model, cal))
    test_p_raw = sigmoid(predict_logits(model, test))

    calibrator = BSSPlattCalibrator().fit(predict_logits(model, cal), cal.y)
    test_p_cal = calibrator.predict_proba(predict_logits(model, test))

    alpha = 0.1
    qhat = conformal.calibrate_threshold(cal.y, cal_p_raw, alpha)
    in_set_1, in_set_0 = conformal.predict_sets(test_p_cal, qhat)
    cov = metrics.coverage_and_width(test.y, in_set_1, in_set_0)

    raw_metrics = metrics.summarize(test.y, test_p_raw)
    cal_metrics = metrics.summarize(test.y, test_p_cal)

    return {
        "wall_clock_s": info["wall_clock_s"],
        "raw": raw_metrics,
        "calibrated": cal_metrics,
        "conformal_alpha": alpha,
        "conformal_qhat": qhat,
        "coverage": cov,
    }


def main():
    print("Phase 0 dummy pipeline -- synthetic data only, no real result.")
    ds = make_synthetic_dataset(n_regions=60, windows_per_region=20, seed=0)
    train, val, cal, test = four_way_split(ds, val_frac=0.15, cal_frac=0.15, test_frac=0.15, seed=0)
    train, val, cal, test = standardize(train, val, cal, test)
    print(
        f"regions: train={len(np.unique(train.region_id))} "
        f"val={len(np.unique(val.region_id))} cal={len(np.unique(cal.region_id))} "
        f"test={len(np.unique(test.region_id))}"
    )
    assert (
        set(train.region_id) & set(val.region_id)
        | set(train.region_id) & set(test.region_id)
        | set(train.region_id) & set(cal.region_id)
        | set(val.region_id) & set(test.region_id)
        | set(val.region_id) & set(cal.region_id)
        | set(cal.region_id) & set(test.region_id)
    ) == set(), "region leakage detected"
    print("region-disjoint split verified: no leakage.")

    n_features = train.X.shape[-1]
    seq_len = train.X.shape[1]

    results = {}
    results["lstm_baseline"] = run_model(
        "LSTM baseline", LSTMBaseline(n_features=n_features, hidden_size=16), train, val, cal, test
    )
    results["tiny_transformer"] = run_model(
        "Tiny transformer",
        TinyFlareTransformer(n_features=n_features, d_model=32, n_heads=2, n_layers=2, seq_len=seq_len),
        train,
        val,
        cal,
        test,
    )

    out_path = RESULTS_DIR / "dummy_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")
    print(json.dumps(results, indent=2))
    print("\nPHASE 0 DUMMY PIPELINE: ALL STEPS COMPLETED (synthetic data, structural check only).")


if __name__ == "__main__":
    main()
