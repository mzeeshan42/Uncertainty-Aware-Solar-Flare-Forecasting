"""Kaggle notebook cells for Phase 2: LSTM baseline on real SWAN-SF (Cycle 24) data.

Self-contained (no import of the local `sfx2` package -- Kaggle can't see this repo),
but mirrors `src/sfx2/models.py`, `src/sfx2/train.py`, `src/sfx2/metrics.py`, and
`scripts/02_phase2_lstm_baseline.py` (the version actually run and validated) exactly.
Paste CELL_1..CELL_4 into the SAME Kaggle notebook used for Phase 1, one at a time,
after Cycle 24's `swan_sf_cycle24_windows_meta.parquet` / `_timeseries.parquet` exist
under /kaggle/working/out/ (if the kernel was restarted, re-run Cells 1-3 of
kaggle_01_download_parse_swan_sf.py first).

This supersedes an earlier version of this file. Two real bugs were found and fixed
while running this locally first (both logged in docs/EXPERIMENT_LOG.md and
docs/PHASE2_LSTM_BASELINE.md -- read those for the full story):

1. Real SHARP data has genuine NaN feature values (sensor/quality dropouts: up to
   ~167k/19.9M timestep-rows NaN in some columns). Windows with any NaN timestep are
   dropped (10.4% of windows, a proportional -- not disproportionate -- hit on the rare
   M-positive windows: 11/86 dropped). Without this, NaN silently corrupts every
   feature's mean/std during standardization and the model's loss goes to NaN from
   epoch 0.
2. Real Cycle 24 is ~0.03% M-positive after the NaN-drop (75 positive windows out of
   296,630). Class-weighted BCE (pos_weight) alone still collapsed to a useless
   always-"no flare" classifier (TSS=HSS=0), because at batch_size=128 and this rate,
   >99% of mini-batches contain zero positive examples, so pos_weight never gets a
   chance to act. Fixed with balanced batch sampling (inverse-frequency sampling with
   replacement each epoch, guaranteeing positive examples appear throughout training)
   instead. Gradient clipping (max_norm=1.0) was also added as a general stability
   safety net.
3. A single region-disjoint train/val/cal/test split proved unstable: two back-to-back
   runs with the same seed gave very different TSS (0.088 vs -0.002), because with only
   ~75 positive windows total, a random split leaves single digits of positives in
   val/cal/test -- too few for a trustworthy point estimate. Switched to **5-fold cross-
   validation across SWAN-SF's own partition column** (the benchmark's actual designed
   protocol, Ahmadzadeh et al. 2021 -- see docs/SWAN_SF_FORMAT.md): train on 4
   partitions, test on the 5th, rotate, then report both per-fold and pooled
   (out-of-fold, all windows concatenated) metrics. This gets real statistical power out
   of a rare-event dataset instead of one noisy single split.

Architecture/hyperparameters otherwise match sfx2.models.LSTMBaseline /
sfx2.train.train_model defaults (hidden_size=32, 1 layer, AdamW lr=1e-3, batch 128, up
to 40 epochs, early stop patience 5) -- a literal "LSTM baseline", not a tuned model.
Training runs on GPU if the notebook's Settings > Accelerator is turned on (recommended:
5 full training runs take a while on CPU), falling back to CPU automatically otherwise.
"""

# ============================== CELL_1 ==============================
CELL_1 = r"""
import os
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/out"
meta_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_meta.parquet")
ts_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_timeseries.parquet")

FEATURE_COLS = [
    "TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
    "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
    "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE",
]
WINDOW_ROWS = 60

meta_all = pd.read_parquet(meta_path)
ts_all = pd.read_parquet(ts_path)
print(f"loaded meta: {len(meta_all)} windows, ts: {len(ts_all)} timestep-rows")

# drop any window that doesn't have exactly WINDOW_ROWS timesteps (defensive -- SWAN_SF_FORMAT.md
# says every window is exactly 60 rows, but don't silently trust that for every real window)
counts = ts_all.groupby("window_id", sort=False).size()
bad_ids = set(counts[counts != WINDOW_ROWS].index)

# Real SHARP data has genuine NaN feature values (quality/sensor dropouts, confirmed:
# up to ~167k/19.9M timestep-rows NaN in some columns). Drop any window with >=1 NaN
# timestep rather than impute -- simplest, most standard, no fabricated values. Confirmed
# this removes 34,555/331,185 windows (10.4%) and 11/86 M-positive, 1/4 X-positive windows
# (12.8%/25%, proportional, not a disproportionate hit on the rare positive class).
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
print("PHASE 2 CELL_1 (load + reshape): DONE")
"""

# ============================== CELL_2 ==============================
CELL_2 = r"""
import time
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"training on: {device}")

# train/val only (no test carved here -- the held-out partition IS the test fold)
def region_safe_split(region_id_arr, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    regions = np.unique(region_id_arr)
    rng.shuffle(regions)
    n_val = max(1, int(round(len(regions) * val_frac)))
    val_r = set(regions[:n_val])
    train_r = set(regions[n_val:])
    assert not (train_r & val_r)
    train_mask = np.isin(region_id_arr, list(train_r))
    val_mask = np.isin(region_id_arr, list(val_r))
    return train_mask, val_mask

def standardize_fit(Xa):
    mean = Xa.reshape(-1, Xa.shape[-1]).mean(axis=0)
    std = Xa.reshape(-1, Xa.shape[-1]).std(axis=0)
    std[std == 0] = 1.0
    return mean, std

def standardize_apply(Xa, mean, std):
    return np.clip((Xa - mean) / std, -10, 10).astype(np.float32)

class LSTMBaseline(nn.Module):
    def __init__(self, n_features, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                             num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1]).squeeze(-1)

# balanced_sampling draws each epoch's indices via class-balanced sampling with
# replacement instead of a plain permutation -- needed because pos_weight alone still
# collapsed to TSS=0 at this imbalance (confirmed: see module docstring at the top of
# this file). Gradient clipping (max_norm=1.0) is a general stability safety net, added
# after an earlier unweighted/un-clipped run produced NaN losses from epoch 0.
def train_model(model, Xtr, ytr, Xval, yval, max_epochs=40, batch_size=128, lr=1e-3,
                 patience=5, seed=0, balanced_sampling=True):
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr_t = torch.tensor(Xtr, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)
    Xval_t = torch.tensor(Xval, device=device)
    yval_t = torch.tensor(yval, dtype=torch.float32, device=device)

    n = len(Xtr_t)
    sample_weights = None
    if balanced_sampling:
        class_count = np.bincount(ytr.astype(int), minlength=2).astype(np.float64)
        inv_freq = np.where(class_count > 0, 1.0 / np.maximum(class_count, 1), 0.0)
        sample_weights = torch.tensor(inv_freq[ytr.astype(int)], dtype=torch.float32)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    t0 = time.time()

    for epoch in range(max_epochs):
        model.train()
        perm = (torch.multinomial(sample_weights, n, replacement=True)
                if balanced_sampling else torch.randperm(n))
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xval_t), yval_t))

        print(f"    epoch {epoch:02d}  train_loss={epoch_loss:.4f}  val_loss={val_loss:.4f}")
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"    early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_loss": best_val_loss, "wall_clock_s": time.time() - t0}

@torch.no_grad()
def predict_proba(model, Xa):
    model.eval()
    logits = model(torch.tensor(Xa, device=device)).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))

def contingency(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return tp, fp, fn, tn

def tss(y_true, y_pred):
    tp, fp, fn, tn = contingency(y_true, y_pred)
    pod = tp / (tp + fn) if (tp + fn) else 0.0
    pofd = fp / (fp + tn) if (fp + tn) else 0.0
    return pod - pofd

def hss(y_true, y_pred):
    tp, fp, fn, tn = contingency(y_true, y_pred)
    n = tp + fp + fn + tn
    expected_correct = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n if n else 0.0
    denom = n - expected_correct
    return (tp + tn - expected_correct) / denom if denom else 0.0

def brier_score(y_true, p):
    return float(np.mean((p - y_true) ** 2))

def brier_skill_score(y_true, p, p_ref=None):
    if p_ref is None:
        p_ref = float(np.mean(y_true))
    bs = brier_score(y_true, p)
    bs_ref = brier_score(y_true, np.full_like(y_true, p_ref, dtype=float))
    return 1.0 - bs / bs_ref if bs_ref > 0 else float("nan")

def expected_calibration_error(y_true, p, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    n = len(y_true)
    total = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        total += mask.sum() * abs(p[mask].mean() - y_true[mask].mean())
    return float(total / n) if n else float("nan")

# Scan every unique predicted probability as a candidate threshold; return the one
# maximizing TSS. Must be called on a VALIDATION set, never on test.
def best_threshold_by_tss(y_true, p):
    candidates = np.unique(p)
    best_t, best_tss = 0.5, -2.0
    for t in candidates:
        cur = tss(y_true, (p >= t).astype(int))
        if cur > best_tss:
            best_tss, best_t = cur, float(t)
    return best_t, best_tss

def summarize(y_true, p, threshold=0.5):
    y_pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "tss": tss(y_true, y_pred),
        "hss": hss(y_true, y_pred),
        "brier": brier_score(y_true, p),
        "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }

print("PHASE 2 CELL_2 (helper functions defined): DONE")
"""

# ============================== CELL_3 ==============================
CELL_3 = r"""
fold_results = []
for fold_k in sorted(np.unique(partition).tolist()):
    print(f"\n=== fold {fold_k}: test = partition {fold_k} ===")
    test_mask = partition == fold_k
    pool_mask = ~test_mask

    pool_region_id = region_id[pool_mask]
    train_mask_rel, val_mask_rel = region_safe_split(pool_region_id, val_frac=0.15, seed=0)

    pool_idx = np.where(pool_mask)[0]
    train_idx = pool_idx[train_mask_rel]
    val_idx = pool_idx[val_mask_rel]
    test_idx = np.where(test_mask)[0]

    assert set(region_id[train_idx]).isdisjoint(set(region_id[val_idx])), "region leakage train/val"
    assert set(region_id[train_idx]).isdisjoint(set(region_id[test_idx])), "region leakage train/test"
    assert set(region_id[val_idx]).isdisjoint(set(region_id[test_idx])), "region leakage val/test"

    Xtr_raw, ytr = X[train_idx], y[train_idx]
    Xval_raw, yval = X[val_idx], y[val_idx]
    Xtest_raw, ytest = X[test_idx], y[test_idx]

    mean, std = standardize_fit(Xtr_raw)
    Xtr = standardize_apply(Xtr_raw, mean, std)
    Xval = standardize_apply(Xval_raw, mean, std)
    Xtest = standardize_apply(Xtest_raw, mean, std)

    print(f"  train: {len(Xtr)} windows / {len(np.unique(region_id[train_idx]))} regions, pos={int(ytr.sum())}; "
          f"val: {len(Xval)} windows, pos={int(yval.sum())}; test: {len(Xtest)} windows, pos={int(ytest.sum())}")

    model = LSTMBaseline(n_features=Xtr.shape[-1], hidden_size=32, num_layers=1)
    info = train_model(model, Xtr, ytr, Xval, yval, max_epochs=40, patience=5, seed=0, balanced_sampling=True)
    print(f"  wall clock: {info['wall_clock_s']:.1f}s, best val loss: {info['best_val_loss']:.4f}")

    val_p = predict_proba(model, Xval)
    test_p = predict_proba(model, Xtest)
    best_threshold, val_best_tss = best_threshold_by_tss(yval, val_p)

    fold_results.append({
        "fold": int(fold_k),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xtest)),
        "n_test_pos": int(ytest.sum()),
        "val_selected_threshold": best_threshold,
        "val_tss_at_selected_threshold": val_best_tss,
        "wall_clock_s": info["wall_clock_s"],
        "y_test": ytest,
        "p_test": test_p,
        "threshold": best_threshold,
    })

print("\nPHASE 2 CELL_3 (5-fold CV training): DONE")
"""

# ============================== CELL_4 ==============================
CELL_4 = r"""
import json

per_fold = []
for r in fold_results:
    m = summarize(r["y_test"], r["p_test"], threshold=r["threshold"])
    per_fold.append({"fold": r["fold"], "n_test": r["n_test"], "n_test_pos": r["n_test_pos"], **m})
    print(f"fold {r['fold']}: {m}")

y_pooled = np.concatenate([r["y_test"] for r in fold_results])
p_pooled = np.concatenate([r["p_test"] for r in fold_results])
y_pred_pooled = np.concatenate([(r["p_test"] >= r["threshold"]).astype(int) for r in fold_results])

pooled_at_own_thresholds = {
    "tss": tss(y_pooled, y_pred_pooled),
    "hss": hss(y_pooled, y_pred_pooled),
    "brier": brier_score(y_pooled, p_pooled),
    "bss": brier_skill_score(y_pooled, p_pooled),
    "ece": expected_calibration_error(y_pooled, p_pooled),
}
pooled_at_0_5 = summarize(y_pooled, p_pooled, threshold=0.5)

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

print("\n" + json.dumps(results, indent=2))

out_json = os.path.join(OUT_DIR, "phase2_lstm_baseline_cv_results.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"Wrote {out_json}")
print("PHASE 2 CELL_4 (pooled evaluation + save): DONE")
"""
