"""Phase 3: TinyFlareTransformer (the novel model) + BSS-Platt calibration + split
conformal prediction, evaluated against the same 5-fold partition CV protocol as
Phase 2's LSTM baseline, on real SWAN-SF Cycle 24 data.

Reuses everything Phase 2 established and fixed for real (see
docs/PHASE2_LSTM_BASELINE.md and docs/EXPERIMENT_LOG.md): NaN-window filtering,
class-balanced batch sampling (not pos_weight), gradient clipping, 5-fold partition CV
with per-fold train/val/cal splits, and val-selected TSS threshold.

New vs. Phase 2:
- Model is TinyFlareTransformer (src/sfx2/models.py) instead of LSTMBaseline.
- Each fold's pool (4 training partitions) is now split 4 ways (train/val/cal), not 3,
  so there's a dedicated calibration fold for BSS-Platt + split conformal -- the cal
  fold Phase 2 carved out but left unused.
- BSS-Platt calibration (src/sfx2/calibration.BSSPlattCalibrator) is fit on the cal
  fold's logits, to fix exactly the miscalibration Phase 2's balanced-sampling training
  introduced (confirmed: Phase 2's pooled BSS was -15.7).
- Split conformal (src/sfx2/conformal) gives each test window a prediction set at
  alpha=0.1 (90% target coverage). IMPORTANT FIX relative to Phase 0's dummy pipeline:
  Phase 0 computed the conformal threshold (qhat) from *raw* cal probabilities but
  applied it to *calibrated* test probabilities -- that breaks split conformal's
  exchangeability requirement (cal and test nonconformity scores must be computed via
  the identical functional transform). Harmless for Phase 0 (explicitly a synthetic
  structural smoke test only), but would invalidate Phase 3's real coverage numbers, so
  this script computes qhat from *calibrated* cal probabilities and applies it to
  *calibrated* test probabilities throughout.
- TSS/HSS (classification/discrimination) are computed ONCE, from the raw score and
  its val-selected threshold -- NOT separately for calibrated probabilities. A
  monotonic calibration transform doesn't change discrimination in principle (tss/hss
  are a property of the score ranking); re-deriving a threshold on a handful of
  positives in the calibrated (compressed) probability space is pure noise, and an
  earlier attempt at exactly that gave TSS=HSS=0.0 in every fold on real data. Brier/
  BSS/ECE (what calibration is actually meant to change) ARE reported separately for
  raw vs. calibrated probabilities, via metrics.probabilistic_summary.
- Conformal coverage is reported BOTH ways: a single global qhat (pooled split
  conformal, Vovk et al. 2005), and a label-conditional ("Mondrian") qhat per class
  (conformal.calibrate_threshold_mondrian). A real run showed the global-qhat version
  giving coverage_flare=0.0 in every fold -- a single pooled quantile is dominated by
  the ~99.97% no-flare cal scores, so it never admits label 1 into the prediction set.
  Mondrian conformal calibrates each class against its own cal-fold scores instead, to
  test whether that actually restores flare-class coverage, or whether too few cal-fold
  positives make even the Mondrian qhat degenerate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2 import conformal, metrics  # noqa: E402
from sfx2.calibration import BSSPlattCalibrator  # noqa: E402
from sfx2.data import Dataset, four_way_split, standardize  # noqa: E402
from sfx2.models import TinyFlareTransformer  # noqa: E402
from sfx2.train import predict_logits, sigmoid, train_model  # noqa: E402

DOWNLOADS = Path.home() / "Downloads"
META_PATH = DOWNLOADS / "swan_sf_cycle24_windows_meta.parquet"
TS_PATH = DOWNLOADS / "swan_sf_cycle24_windows_timeseries.parquet"

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase3_transformer"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]
WINDOW_ROWS = 60
ALPHA = 0.1  # conformal: target 90% marginal coverage


def load_cycle24():
    t0 = time.time()
    print(f"loading {META_PATH} ...")
    meta_all = pd.read_parquet(META_PATH)
    print(f"loading {TS_PATH} (3.7GB, may take a bit) ...")
    ts_all = pd.read_parquet(TS_PATH, columns=["window_id", "timestep_idx", *FEATURE_COLS])
    print(f"  loaded in {time.time() - t0:.1f}s: {len(meta_all)} windows, {len(ts_all)} timestep-rows")

    counts = ts_all.groupby("window_id", sort=False).size()
    bad_ids = set(counts[counts != WINDOW_ROWS].index)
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
    train, val, cal, _empty = four_way_split(pool_ds, val_frac=0.15, cal_frac=0.15, test_frac=0.0, seed=seed)
    assert len(_empty.y) == 0

    test_ds = Dataset(X=X[test_mask], y=y[test_mask], region_id=region_id[test_mask])
    assert set(train.region_id).isdisjoint(set(val.region_id))
    assert set(train.region_id).isdisjoint(set(cal.region_id))
    assert set(train.region_id).isdisjoint(set(test_ds.region_id))
    assert set(val.region_id).isdisjoint(set(cal.region_id))
    assert set(val.region_id).isdisjoint(set(test_ds.region_id))
    assert set(cal.region_id).isdisjoint(set(test_ds.region_id))

    train, val, cal, test_ds = standardize(train, val, cal, test_ds)

    print(
        f"train: {len(train.y)} windows / {len(np.unique(train.region_id))} regions, pos={int(train.y.sum())}; "
        f"val: {len(val.y)} windows, pos={int(val.y.sum())}; "
        f"cal: {len(cal.y)} windows, pos={int(cal.y.sum())}; "
        f"test: {len(test_ds.y)} windows, pos={int(test_ds.y.sum())}"
    )

    # Capacity matched to Phase 2's LSTM baseline (hidden_size=32, 1 layer), decided
    # before seeing any new result, not searched for after the fact: d_model=64/
    # n_heads=4/n_layers=2 is likely overparameterized for only 75 positive examples
    # total, and a fair novel-vs-baseline comparison shouldn't give the novel model a
    # much larger parameter budget. weight_decay added for the same small-sample
    # overfitting concern.
    seq_len = train.X.shape[1]
    model = TinyFlareTransformer(
        n_features=train.X.shape[-1], d_model=32, n_heads=2, n_layers=1, seq_len=seq_len
    )
    info = train_model(
        model, train, val, max_epochs=40, patience=5, seed=seed,
        balanced_sampling=True, weight_decay=1e-3,
    )
    print(f"  wall clock: {info['wall_clock_s']:.1f}s, best val loss: {info['best_val_loss']:.4f}")

    cal_logits = predict_logits(model, cal)
    test_logits = predict_logits(model, test_ds)
    val_logits = predict_logits(model, val)

    cal_p_raw = sigmoid(cal_logits)
    test_p_raw = sigmoid(test_logits)
    val_p_raw = sigmoid(val_logits)

    calibrator = BSSPlattCalibrator().fit(cal_logits, cal.y)
    cal_p_cal = calibrator.predict_proba(cal_logits)
    test_p_cal = calibrator.predict_proba(test_logits)

    # Threshold for TSS/HSS selected ONCE, on val's RAW probabilities (same convention
    # as Phase 2, for a direct apples-to-apples TSS comparison between the two models).
    # NOT re-derived on calibrated probabilities: a monotonic calibration transform
    # doesn't change discrimination (tss/hss are a property of the score ranking, which
    # calibration preserves in principle) -- re-selecting a threshold on a handful of
    # positive examples in the calibrated (compressed) probability space is just noise,
    # and a first attempt at this gave TSS=HSS=0.0 in every fold on real data.
    best_threshold, val_best_tss = metrics.best_threshold_by_tss(val.y, val_p_raw)

    # Split conformal: qhat from calibrated cal probabilities, applied to calibrated
    # test probabilities -- both computed via the same transform (see module docstring).
    qhat = conformal.calibrate_threshold(cal.y, cal_p_cal, ALPHA)
    in_set_1, in_set_0 = conformal.predict_sets(test_p_cal, qhat)
    coverage = metrics.coverage_and_width(test_ds.y, in_set_1, in_set_0)

    # Mondrian (label-conditional) conformal: separate qhat per class, from that
    # class's own cal-fold scores only (see conformal.calibrate_threshold_mondrian).
    n_cal_pos = int(cal.y.sum())
    qhats_mondrian = conformal.calibrate_threshold_mondrian(cal.y, cal_p_cal, ALPHA)
    in_set_1_m, in_set_0_m = conformal.predict_sets_mondrian(test_p_cal, qhats_mondrian)
    coverage_mondrian = metrics.coverage_and_width(test_ds.y, in_set_1_m, in_set_0_m)

    return {
        "fold": int(fold_k),
        "n_train": int(len(train.y)),
        "n_test": int(len(test_ds.y)),
        "n_test_pos": int(test_ds.y.sum()),
        "n_cal_pos": n_cal_pos,
        "val_selected_threshold": best_threshold,
        "val_tss_at_selected_threshold": val_best_tss,
        "wall_clock_s": info["wall_clock_s"],
        "qhat": qhat,
        "qhats_mondrian": qhats_mondrian,
        "y_test": test_ds.y,
        "p_test_raw": test_p_raw,
        "p_test_cal": test_p_cal,
        "threshold": best_threshold,
        "coverage": coverage,
        "coverage_mondrian": coverage_mondrian,
    }


SEEDS = [0, 1, 2, 3, 4]  # multi-seed: a single run's point estimate is not reproducibility-honest


def main():
    X, y, region_id, partition = load_cycle24()

    fold_ids = sorted(np.unique(partition).tolist())
    grid = [(k, s) for k in fold_ids for s in SEEDS]
    fold_results = []
    t_start = time.time()
    for i, (k, s) in enumerate(grid):
        fold_results.append(run_fold(k, X, y, region_id, partition, seed=s))
        elapsed = time.time() - t_start
        done = i + 1
        avg = elapsed / done
        remaining = avg * (len(grid) - done)
        print(
            f"[progress] fold-seed {done}/{len(grid)} done, elapsed {elapsed/60:.1f}m, "
            f"est. remaining ~{remaining/60:.1f}m"
        )

    per_fold_seed = []
    for r in fold_results:
        # Classification metrics computed ONCE, from raw scores (see run_fold).
        cls_m = metrics.summarize(r["y_test"], r["p_test_raw"], threshold=r["threshold"])
        prob_raw = metrics.probabilistic_summary(r["y_test"], r["p_test_raw"])
        prob_cal = metrics.probabilistic_summary(r["y_test"], r["p_test_cal"])
        row = {
            "fold": r["fold"],
            "seed": r["seed"],
            "n_test": r["n_test"],
            "n_test_pos": r["n_test_pos"],
            "n_cal_pos": r["n_cal_pos"],
            "classification": cls_m,
            "probabilistic_raw": prob_raw,
            "probabilistic_calibrated": prob_cal,
            "qhat": r["qhat"],
            "coverage": r["coverage"],
            "qhats_mondrian": r["qhats_mondrian"],
            "coverage_mondrian": r["coverage_mondrian"],
        }
        per_fold_seed.append(row)
        print(
            f"fold {r['fold']} seed {r['seed']}: classification={cls_m} coverage={r['coverage']} "
            f"coverage_mondrian={r['coverage_mondrian']} n_cal_pos={r['n_cal_pos']}"
        )

    # Per-fold aggregate across seeds: mean +/- std, not a single run.
    per_fold = []
    for fk in fold_ids:
        rows = [r for r in per_fold_seed if r["fold"] == fk]
        per_fold.append({
            "fold": fk,
            "n_seeds": len(rows),
            "tss_mean": float(np.mean([x["classification"]["tss"] for x in rows])),
            "tss_std": float(np.std([x["classification"]["tss"] for x in rows])),
            "hss_mean": float(np.mean([x["classification"]["hss"] for x in rows])),
            "bss_calibrated_mean": float(np.mean([x["probabilistic_calibrated"]["bss"] for x in rows])),
            "coverage_overall_mean": float(np.mean([x["coverage"]["coverage_overall"] for x in rows])),
            "coverage_flare_global_mean": float(np.mean([x["coverage"]["coverage_flare"] for x in rows])),
            "coverage_flare_mondrian_mean": float(np.mean([x["coverage_mondrian"]["coverage_flare"] for x in rows])),
            "coverage_flare_mondrian_std": float(np.std([x["coverage_mondrian"]["coverage_flare"] for x in rows])),
            "mean_set_size_mondrian_mean": float(np.mean([x["coverage_mondrian"]["mean_set_size"] for x in rows])),
        })

    # Per-seed pooled (across folds) TSS/HSS/BSS -- mean +/- std ACROSS SEEDS is the
    # headline reproducibility-honest number, not one run's pooled value.
    per_seed_pooled = []
    for s in SEEDS:
        rows = [r for r in fold_results if r["seed"] == s]
        y_pooled_s = np.concatenate([r["y_test"] for r in rows])
        p_raw_pooled_s = np.concatenate([r["p_test_raw"] for r in rows])
        p_cal_pooled_s = np.concatenate([r["p_test_cal"] for r in rows])
        y_pred_pooled_s = np.concatenate([(r["p_test_raw"] >= r["threshold"]).astype(int) for r in rows])
        per_seed_pooled.append({
            "seed": s,
            "pooled_tss": metrics.tss(y_pooled_s, y_pred_pooled_s),
            "pooled_hss": metrics.hss(y_pooled_s, y_pred_pooled_s),
            "pooled_bss_raw": metrics.brier_skill_score(y_pooled_s, p_raw_pooled_s),
            "pooled_bss_calibrated": metrics.brier_skill_score(y_pooled_s, p_cal_pooled_s),
        })

    results = {
        "protocol": "5-fold partition cross-validation (SWAN-SF's own partitions), multi-seed",
        "model": "TinyFlareTransformer (d_model=32, n_heads=2, n_layers=1, weight_decay=1e-3) "
                 "-- capacity matched to Phase 2's LSTM baseline",
        "seeds": SEEDS,
        "n_total_windows": int(len(y)),
        "n_total_positive": int(y.sum()),
        "conformal_alpha": ALPHA,
        "per_fold_seed": per_fold_seed,
        "per_fold": per_fold,
        "per_seed_pooled": per_seed_pooled,
        "mean_pooled_tss_across_seeds": float(np.mean([s["pooled_tss"] for s in per_seed_pooled])),
        "std_pooled_tss_across_seeds": float(np.std([s["pooled_tss"] for s in per_seed_pooled])),
        "mean_pooled_hss_across_seeds": float(np.mean([s["pooled_hss"] for s in per_seed_pooled])),
        "mean_pooled_bss_calibrated_across_seeds": float(np.mean([s["pooled_bss_calibrated"] for s in per_seed_pooled])),
        "std_pooled_bss_calibrated_across_seeds": float(np.std([s["pooled_bss_calibrated"] for s in per_seed_pooled])),
        "mean_coverage_flare_global_overall": float(np.mean([f["coverage_flare_global_mean"] for f in per_fold])),
        "mean_coverage_flare_mondrian_overall": float(np.mean([f["coverage_flare_mondrian_mean"] for f in per_fold])),
        "std_coverage_flare_mondrian_overall": float(np.std([f["coverage_flare_mondrian_mean"] for f in per_fold])),
    }

    out_json = RESULTS_DIR / "phase3_transformer_cv_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("\n" + json.dumps(results, indent=2))
    print(f"\nWrote {out_json}")
    print("PHASE 3 TRANSFORMER + CALIBRATION + CONFORMAL (5-fold x multi-seed CV, real Cycle 24 data): DONE")


if __name__ == "__main__":
    main()
