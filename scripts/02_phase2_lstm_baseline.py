"""Phase 2: LSTM baseline on real SWAN-SF (Cycle 24) data, run locally (laptop CPU).

Uses 5-fold cross-validation across SWAN-SF's own partition structure (partition column
in the meta parquet), NOT an arbitrary single train/val/test split. This matches how the
benchmark is actually meant to be used (Ahmadzadeh et al. 2021 built the 5 partitions
specifically for cross-validation folds -- see docs/SWAN_SF_FORMAT.md) and was adopted
after a single-split run proved unstable: two back-to-back single-split runs with the
same seed gave very different TSS (0.088 vs -0.002) because real Cycle 24 only has 75
M-positive windows after NaN-filtering, so a random split leaves single digits of
positives in val/cal/test -- too few for a trustworthy point estimate. Logged in
docs/EXPERIMENT_LOG.md and docs/PHASE2_LSTM_BASELINE.md.

Originally planned for Kaggle (see scripts/kaggle_03_phase2_lstm_baseline.py) since the
3.7GB timeseries file was being kept Kaggle-side only -- but the user had already
downloaded both Cycle 24 parquet files to the laptop earlier in Phase 1, so this runs
the real sfx2 package directly.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2.data import Dataset, region_safe_split, standardize  # noqa: E402
from sfx2.models import LSTMBaseline  # noqa: E402
from sfx2.train import predict_logits, sigmoid, train_model  # noqa: E402
from sfx2 import metrics  # noqa: E402

DOWNLOADS = Path.home() / "Downloads"
META_PATH = DOWNLOADS / "swan_sf_cycle24_windows_meta.parquet"
TS_PATH = DOWNLOADS / "swan_sf_cycle24_windows_timeseries.parquet"

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase2_lstm_baseline"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
    "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
    "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE",
]
WINDOW_ROWS = 60


def load_cycle24():
    t0 = time.time()
    print(f"loading {META_PATH} ...")
    meta_all = pd.read_parquet(META_PATH)
    print(f"loading {TS_PATH} (3.7GB, may take a bit) ...")
    ts_all = pd.read_parquet(TS_PATH, columns=["window_id", "timestep_idx", *FEATURE_COLS])
    print(f"  loaded in {time.time() - t0:.1f}s: {len(meta_all)} windows, {len(ts_all)} timestep-rows")

    counts = ts_all.groupby("window_id", sort=False).size()
    bad_ids = set(counts[counts != WINDOW_ROWS].index)

    # Real SHARP keyword pulls have genuine NaN feature values (quality/sensor dropouts,
    # confirmed present in the raw data: up to ~167k/19.9M timestep-rows NaN in some
    # columns). Drop any window with >=1 NaN timestep rather than impute -- simplest,
    # most standard, no fabricated values. Confirmed this removes 34,555/331,185 windows
    # (10.4%) and 11/86 M-positive, 1/4 X-positive windows (12.8%/25%, proportional, not
    # a disproportionate hit on the rare positive class) -- see docs/PHASE2_LSTM_BASELINE.md.
    nan_ids = set(ts_all.loc[ts_all[FEATURE_COLS].isna().any(axis=1), "window_id"].unique())
    bad_ids |= nan_ids

    if bad_ids:
        n_mpos_dropped = int(meta_all.loc[meta_all["window_id"].isin(bad_ids), "mflare_last"].sum())
        n_xpos_dropped = int(meta_all.loc[meta_all["window_id"].isin(bad_ids), "xflare_last"].sum())
        print(
            f"dropping {len(bad_ids)} windows ({len(nan_ids)} with NaN features, "
            f"{len(bad_ids) - len(nan_ids)} with != {WINDOW_ROWS} timesteps); "
            f"of which M-positive: {n_mpos_dropped}, X-positive: {n_xpos_dropped}"
        )
        meta_all = meta_all[~meta_all["window_id"].isin(bad_ids)].reset_index(drop=True)
        ts_all = ts_all[~ts_all["window_id"].isin(bad_ids)].reset_index(drop=True)

    n_windows = len(meta_all)
    wids_from_ts = np.array(ts_all["window_id"].tolist()).reshape(n_windows, WINDOW_ROWS)[:, 0]
    wids_from_meta = np.array(meta_all["window_id"].tolist())
    assert (wids_from_ts == wids_from_meta).all(), "window order mismatch between meta and timeseries"

    X = ts_all[FEATURE_COLS].values.reshape(n_windows, WINDOW_ROWS, len(FEATURE_COLS)).astype(np.float32)
    y = meta_all["mflare_last"].astype(int).values
    region_id = meta_all["region_id"].values
    partition = meta_all["partition"].values

    print(f"X shape: {X.shape}")
    print(f"positive rate: {y.mean():.5f} ({y.sum()} / {len(y)})")
    print(f"regions: {len(np.unique(region_id))}")
    print(f"partitions: {sorted(np.unique(partition).tolist())}")
    return X, y, region_id, partition


def run_fold(fold_k, X, y, region_id, partition, seed=0):
    print(f"\n=== fold {fold_k}: test = partition {fold_k} ===")
    test_mask = partition == fold_k
    pool_mask = ~test_mask

    pool_ds = Dataset(X=X[pool_mask], y=y[pool_mask], region_id=region_id[pool_mask])
    # region-disjoint 85/15 train/val split within the 4 non-test partitions (test_frac=0
    # so region_safe_split's "test" fold is empty -- the real test fold is the held-out
    # partition, kept separate so no region ever appears in both train/val and test)
    train, val, _empty = region_safe_split(pool_ds, val_frac=0.15, test_frac=0.0, seed=seed)
    assert len(_empty.y) == 0
    assert set(train.region_id).isdisjoint(set(val.region_id)), "region leakage train/val"

    test_ds = Dataset(X=X[test_mask], y=y[test_mask], region_id=region_id[test_mask])
    assert set(train.region_id).isdisjoint(set(test_ds.region_id)), "region leakage train/test"
    assert set(val.region_id).isdisjoint(set(test_ds.region_id)), "region leakage val/test"

    train, val, test_ds = standardize(train, val, test_ds)

    n_pos = int(train.y.sum())
    print(
        f"train: {len(train.y)} windows / {len(np.unique(train.region_id))} regions, pos={n_pos}; "
        f"val: {len(val.y)} windows, pos={int(val.y.sum())}; "
        f"test: {len(test_ds.y)} windows, pos={int(test_ds.y.sum())}"
    )

    model = LSTMBaseline(n_features=train.X.shape[-1], hidden_size=32, num_layers=1)
    info = train_model(model, train, val, max_epochs=40, patience=5, seed=seed, balanced_sampling=True)
    print(f"  wall clock: {info['wall_clock_s']:.1f}s, best val loss: {info['best_val_loss']:.4f}")

    val_p = sigmoid(predict_logits(model, val))
    test_p = sigmoid(predict_logits(model, test_ds))
    best_threshold, val_best_tss = metrics.best_threshold_by_tss(val.y, val_p)

    return {
        "fold": int(fold_k),
        "n_train": int(len(train.y)),
        "n_test": int(len(test_ds.y)),
        "n_test_pos": int(test_ds.y.sum()),
        "val_selected_threshold": best_threshold,
        "val_tss_at_selected_threshold": val_best_tss,
        "wall_clock_s": info["wall_clock_s"],
        "y_test": test_ds.y,
        "p_test": test_p,
        "threshold": best_threshold,
    }


def main():
    X, y, region_id, partition = load_cycle24()

    fold_results = []
    for k in sorted(np.unique(partition).tolist()):
        fold_results.append(run_fold(k, X, y, region_id, partition, seed=0))

    # per-fold metrics (own val-selected threshold applied to that fold's test partition)
    per_fold = []
    for r in fold_results:
        m = metrics.summarize(r["y_test"], r["p_test"], threshold=r["threshold"])
        per_fold.append({"fold": r["fold"], "n_test": r["n_test"], "n_test_pos": r["n_test_pos"], **m})
        print(f"fold {r['fold']}: {m}")

    # pooled (out-of-fold) metrics: every window appears exactly once as test across the
    # 5 folds, so concatenating gives one held-out prediction per window -- more stable
    # than averaging 5 point estimates each computed on single-digit positive counts.
    y_pooled = np.concatenate([r["y_test"] for r in fold_results])
    p_pooled = np.concatenate([r["p_test"] for r in fold_results])
    y_pred_pooled = np.concatenate(
        [(r["p_test"] >= r["threshold"]).astype(int) for r in fold_results]
    )
    pooled_at_own_thresholds = {
        "tss": metrics.tss(y_pooled, y_pred_pooled),
        "hss": metrics.hss(y_pooled, y_pred_pooled),
        "brier": metrics.brier_score(y_pooled, p_pooled),
        "bss": metrics.brier_skill_score(y_pooled, p_pooled),
        "ece": metrics.expected_calibration_error(y_pooled, p_pooled),
    }
    pooled_at_0_5 = metrics.summarize(y_pooled, p_pooled, threshold=0.5)

    results = {
        "protocol": "5-fold partition cross-validation (SWAN-SF's own partitions)",
        "n_total_windows": int(len(y_pooled)),
        "n_total_positive": int(y_pooled.sum()),
        "per_fold": per_fold,
        "pooled_at_own_fold_thresholds": pooled_at_own_thresholds,
        "pooled_at_threshold_0.5": pooled_at_0_5,
        "mean_tss_across_folds": float(np.mean([f["tss"] for f in per_fold])),
        "std_tss_across_folds": float(np.std([f["tss"] for f in per_fold])),
        "mean_hss_across_folds": float(np.mean([f["hss"] for f in per_fold])),
        "std_hss_across_folds": float(np.std([f["hss"] for f in per_fold])),
    }

    out_json = RESULTS_DIR / "phase2_lstm_baseline_cv_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("\n" + json.dumps(results, indent=2))
    print(f"\nWrote {out_json}")
    print("PHASE 2 LSTM BASELINE (5-fold CV, real Cycle 24 data): DONE")


if __name__ == "__main__":
    main()
