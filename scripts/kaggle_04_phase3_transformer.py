"""Kaggle notebook cells for Phase 3: TinyFlareTransformer (the novel model) +
BSS-Platt calibration + split conformal prediction, on real SWAN-SF Cycle 24 data.

Self-contained (no import of the local `sfx2` package), mirrors
`scripts/03_phase3_transformer_calibration_conformal.py` (validated locally against
fabricated data first -- see that file's docstring and docs/PHASE3_TRANSFORMER.md)
exactly. Paste CELL_1..CELL_4 into the SAME Kaggle notebook used for Phase 1/2, one at
a time, after Cycle 24's parquet files exist under /kaggle/working/out/ (if the kernel
restarted, re-run Cells 1-3 of kaggle_01_download_parse_swan_sf.py first).

Builds on everything Phase 2 found and fixed for real (see docs/EXPERIMENT_LOG.md):
NaN-window filtering, class-balanced batch sampling (pos_weight alone collapses the
model at this ~0.025% positive rate), gradient clipping, and 5-fold partition CV
(SWAN-SF's own designed protocol -- a single split proved statistically unstable with
only 75 M-positive windows total).

New vs. Phase 2:
- Model is TinyFlareTransformer, not LSTMBaseline.
- Each fold's 4-partition training pool is split train/val/cal (not just train/val), so
  there's a calibration fold for BSS-Platt + split conformal.
- BSS-Platt calibration (Nishizuka et al. 2020 recipe: Platt scaling fit to minimize
  Brier score, not log-loss) directly targets Phase 2's weak point: its pooled BSS was
  -15.7 because balanced-sampling training biases raw probabilities toward the
  artificial ~50/50 training ratio.
- Split conformal (Vovk et al. 2005) gives each test window a prediction set at
  alpha=0.1 (90% target marginal coverage). IMPORTANT: the conformal quantile (qhat) is
  computed from *calibrated* cal-fold probabilities and applied to *calibrated*
  test-fold probabilities -- both via the identical transform, which split conformal's
  validity proof requires. (An earlier Phase 0 dummy-pipeline smoke test mixed raw-cal
  qhat with calibrated-test application; harmless there since it was synthetic and
  structural-only, but fixed here since this is a real reported result.)
- TSS/HSS (classification/discrimination) are computed ONCE, from the raw score and
  its val-selected threshold -- NOT re-derived for calibrated probabilities. A
  monotonic calibration transform doesn't change discrimination in principle (tss/hss
  are a property of the score ranking); re-selecting a threshold on a handful of
  positives in the calibrated (compressed) probability space is pure noise -- an
  earlier attempt at exactly that gave TSS=HSS=0.0 in every fold on real data. Brier/
  BSS/ECE (what calibration is actually meant to change) ARE reported separately for
  raw vs. calibrated probabilities (summarize vs. probabilistic_summary).
- BSSPlattCalibrator fits (a, b) via bounded L-BFGS-B, not unconstrained Nelder-Mead --
  on a small, extremely imbalanced cal fold the unconstrained fit can run away to a
  near-saturated solution, which produced a degenerate qhat=0.0 (100% empty conformal
  sets) on one real fold.
- Conformal coverage is reported BOTH ways: a single global qhat (pooled split
  conformal), and a label-conditional ("Mondrian", Vovk et al. 2005 sec. 4.3) qhat per
  class. A real run of the global-qhat version gave coverage_flare=0.0 in every fold --
  a single pooled quantile is dominated by the ~99.97% no-flare cal scores, so it never
  admits label 1 into the prediction set. Mondrian conformal calibrates each class
  against its own cal-fold scores instead, to test whether that restores flare-class
  coverage (caveat: with very few cal-fold positives, the class-1 qhat is high-variance).

Training a transformer 5x (once per fold) is heavier than Phase 2's LSTM -- turn on a
GPU in Settings > Accelerator if available; the code auto-detects and falls back to CPU.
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
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]
WINDOW_ROWS = 60
ALPHA = 0.1  # conformal: target 90% marginal coverage

meta_all = pd.read_parquet(meta_path)
ts_all = pd.read_parquet(ts_path)
print(f"loaded meta: {len(meta_all)} windows, ts: {len(ts_all)} timestep-rows")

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
print("PHASE 3 CELL_1 (load + reshape): DONE")
"""

# ============================== CELL_2 ==============================
CELL_2 = r"""
import math
import time
import torch
from torch import nn
from scipy.optimize import minimize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"training on: {device}")

def region_safe_four_way_split(region_id_arr, val_frac=0.15, cal_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    regions = np.unique(region_id_arr)
    rng.shuffle(regions)
    def n_for(frac):
        return max(1, int(round(len(regions) * frac))) if frac > 0 else 0
    n_val, n_cal = n_for(val_frac), n_for(cal_frac)
    val_r = set(regions[:n_val])
    cal_r = set(regions[n_val : n_val + n_cal])
    train_r = set(regions[n_val + n_cal :])
    assert not (train_r & val_r) and not (train_r & cal_r) and not (val_r & cal_r)
    train_mask = np.isin(region_id_arr, list(train_r))
    val_mask = np.isin(region_id_arr, list(val_r))
    cal_mask = np.isin(region_id_arr, list(cal_r))
    return train_mask, val_mask, cal_mask

def standardize_fit(Xa):
    mean = Xa.reshape(-1, Xa.shape[-1]).mean(axis=0)
    std = Xa.reshape(-1, Xa.shape[-1]).std(axis=0)
    std[std == 0] = 1.0
    return mean, std

def standardize_apply(Xa, mean, std):
    return np.clip((Xa - mean) / std, -10, 10).astype(np.float32)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]

class TinyFlareTransformer(nn.Module):
    def __init__(self, n_features, d_model=64, n_heads=4, n_layers=2, seq_len=60, dropout=0.1):
        super().__init__()
        assert d_model <= 64 and n_layers <= 4
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(pooled).squeeze(-1)

def train_model(model, Xtr, ytr, Xval, yval, max_epochs=40, batch_size=128, lr=1e-3,
                 patience=5, seed=0, balanced_sampling=True, weight_decay=1e-3):
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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
def predict_logits(model, Xa):
    model.eval()
    return model(torch.tensor(Xa, device=device)).cpu().numpy()

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

class BSSPlattCalibrator:
    # p = sigmoid(a*z + b), (a, b) chosen to minimize Brier score (not log-loss) on a
    # held-out calibration fold -- the DeFN-R recipe (Nishizuka et al. 2020).
    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, z, y):
        z = np.asarray(z, dtype=float); y = np.asarray(y, dtype=float)
        def brier_loss(params):
            a, b = params
            p = 1.0 / (1.0 + np.exp(-(a * z + b)))
            return float(np.mean((p - y) ** 2))
        # Bounded L-BFGS-B, not unconstrained Nelder-Mead: on a small, extremely
        # imbalanced calibration fold, unconstrained Brier minimization can run away to
        # a near-saturated (a, b) that drives almost every probability to 0 or 1 --
        # this produced a degenerate split-conformal qhat=0.0 (100% empty prediction
        # sets) on a real fold. a>0 enforced (a well-trained model's logit should be
        # positively associated with the true label).
        result = minimize(
            brier_loss, x0=np.array([1.0, 0.0]), method="L-BFGS-B",
            bounds=[(1e-3, 50.0), (-50.0, 50.0)],
        )
        self.a, self.b = result.x
        return self

    def predict_proba(self, z):
        z = np.asarray(z, dtype=float)
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))

def nonconformity(y, p):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    p_true_class = np.where(y == 1, p, 1 - p)
    return 1.0 - p_true_class

def calibrate_threshold(cal_y, cal_p, alpha):
    scores = nonconformity(cal_y, cal_p)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))

def predict_sets(p, qhat):
    p = np.asarray(p, dtype=float)
    in_set_1 = (1.0 - p) <= qhat
    in_set_0 = p <= qhat
    return in_set_1, in_set_0

def calibrate_threshold_mondrian(cal_y, cal_p, alpha):
    # Label-conditional ("Mondrian") split conformal (Vovk et al. 2005, sec. 4.3): a
    # separate qhat per true class, from that class's own cal-fold scores only. Targets
    # per-class coverage -- a single pooled qhat is dominated by the ~99.97% no-flare
    # cal scores under this imbalance, giving ~0% coverage for the flare class. Each
    # class's qhat is only as reliable as that class's own cal-fold sample count: with
    # very few cal-fold positives, qhat for class 1 is high-variance, not a bug.
    cal_y = np.asarray(cal_y, dtype=int); cal_p = np.asarray(cal_p, dtype=float)
    scores = nonconformity(cal_y, cal_p)
    qhats = {}
    for cls in (0, 1):
        mask = cal_y == cls
        n = int(mask.sum())
        if n == 0:
            qhats[cls] = 1.0
            continue
        q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        qhats[cls] = float(np.quantile(scores[mask], q_level, method="higher"))
    return qhats

def predict_sets_mondrian(p, qhats):
    p = np.asarray(p, dtype=float)
    in_set_1 = (1.0 - p) <= qhats[1]
    in_set_0 = p <= qhats[0]
    return in_set_1, in_set_0

def coverage_and_width(y_true, in_set_pos, in_set_neg):
    y_true = np.asarray(y_true).astype(int)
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
        "tss": tss(y_true, y_pred), "hss": hss(y_true, y_pred),
        "brier": brier_score(y_true, p), "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }

def probabilistic_summary(y_true, p):
    # Brier/BSS/ECE only -- no tss/hss. Discrimination (tss/hss) is a property of the
    # score ranking, which a monotonic calibration transform doesn't change in
    # principle; re-deriving a threshold on calibrated probabilities with few positives
    # is just noise. Report tss/hss once, from the raw score.
    return {
        "brier": brier_score(y_true, p), "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }

print("PHASE 3 CELL_2 (helper functions defined): DONE")
"""

# ============================== CELL_3 ==============================
CELL_3 = r"""
# Multiple seeds per fold, not a single run: identical code/seed=0 gave mean TSS 0.423
# in one run and 0.573 in another (GPU training non-determinism) -- a single-run point
# estimate is a reproducibility red flag. SEEDS controls both the train/val/cal split
# draw and the model init/training randomness for each repeat.
SEEDS = [0, 1, 2, 3, 4]
fold_results = []
_fold_ids = sorted(np.unique(partition).tolist())
_grid = [(fk, s) for fk in _fold_ids for s in SEEDS]
_t_cv_start = time.time()
for _grid_i, (fold_k, _seed) in enumerate(_grid):
    print(f"\n=== fold {fold_k} seed {_seed}: test = partition {fold_k} ===")
    test_mask = partition == fold_k
    pool_mask = ~test_mask
    pool_region_id = region_id[pool_mask]

    train_mask_rel, val_mask_rel, cal_mask_rel = region_safe_four_way_split(
        pool_region_id, val_frac=0.15, cal_frac=0.15, seed=_seed
    )
    pool_idx = np.where(pool_mask)[0]
    train_idx = pool_idx[train_mask_rel]
    val_idx = pool_idx[val_mask_rel]
    cal_idx = pool_idx[cal_mask_rel]
    test_idx = np.where(test_mask)[0]

    assert set(region_id[train_idx]).isdisjoint(set(region_id[val_idx]))
    assert set(region_id[train_idx]).isdisjoint(set(region_id[cal_idx]))
    assert set(region_id[train_idx]).isdisjoint(set(region_id[test_idx]))
    assert set(region_id[val_idx]).isdisjoint(set(region_id[cal_idx]))
    assert set(region_id[val_idx]).isdisjoint(set(region_id[test_idx]))
    assert set(region_id[cal_idx]).isdisjoint(set(region_id[test_idx]))

    Xtr_raw, ytr = X[train_idx], y[train_idx]
    Xval_raw, yval = X[val_idx], y[val_idx]
    Xcal_raw, ycal = X[cal_idx], y[cal_idx]
    Xtest_raw, ytest = X[test_idx], y[test_idx]

    mean, std = standardize_fit(Xtr_raw)
    Xtr = standardize_apply(Xtr_raw, mean, std)
    Xval = standardize_apply(Xval_raw, mean, std)
    Xcal = standardize_apply(Xcal_raw, mean, std)
    Xtest = standardize_apply(Xtest_raw, mean, std)

    print(f"  train: {len(Xtr)} windows / {len(np.unique(region_id[train_idx]))} regions, pos={int(ytr.sum())}; "
          f"val: {len(Xval)} windows, pos={int(yval.sum())}; "
          f"cal: {len(Xcal)} windows, pos={int(ycal.sum())}; "
          f"test: {len(Xtest)} windows, pos={int(ytest.sum())}")

    seq_len = Xtr.shape[1]
    # Capacity matched to Phase 2's LSTM baseline (hidden_size=32, 1 layer), decided here
    # before seeing any new result -- not searched for after the fact. d_model=64/
    # n_heads=4/n_layers=2 is likely overparameterized for only 75 positive examples
    # total; a fair comparison should not give the novel model a much larger parameter
    # budget than the baseline it's compared against. weight_decay added for the same
    # reason (small-sample overfitting risk).
    MODEL_DESC = "TinyFlareTransformer (d_model=32, n_heads=2, n_layers=1, weight_decay=1e-3)"
    model = TinyFlareTransformer(n_features=Xtr.shape[-1], d_model=32, n_heads=2, n_layers=1, seq_len=seq_len)
    info = train_model(model, Xtr, ytr, Xval, yval, max_epochs=40, patience=5, seed=_seed,
                        balanced_sampling=True, weight_decay=1e-3)
    print(f"  wall clock: {info['wall_clock_s']:.1f}s, best val loss: {info['best_val_loss']:.4f}")

    cal_logits = predict_logits(model, Xcal)
    test_logits = predict_logits(model, Xtest)
    val_logits = predict_logits(model, Xval)

    val_p_raw = sigmoid(val_logits)
    test_p_raw = sigmoid(test_logits)

    calibrator = BSSPlattCalibrator().fit(cal_logits, ycal)
    cal_p_cal = calibrator.predict_proba(cal_logits)
    test_p_cal = calibrator.predict_proba(test_logits)

    # Threshold for TSS/HSS selected ONCE, on val's RAW probabilities. NOT re-derived on
    # calibrated probabilities: a monotonic calibration transform doesn't change
    # discrimination in principle (tss/hss are a property of the score ranking);
    # re-selecting a threshold on a handful of positives in the calibrated (compressed)
    # probability space is just noise -- it gave TSS=HSS=0.0 in every fold on a real run.
    best_threshold, val_best_tss = best_threshold_by_tss(yval, val_p_raw)

    # qhat from CALIBRATED cal probabilities, applied to CALIBRATED test probabilities --
    # both via the identical transform (split conformal's validity requirement).
    qhat = calibrate_threshold(ycal, cal_p_cal, ALPHA)
    in_set_1, in_set_0 = predict_sets(test_p_cal, qhat)
    coverage = coverage_and_width(ytest, in_set_1, in_set_0)

    # Mondrian (label-conditional) conformal: separate qhat per class, from that
    # class's own cal-fold scores only.
    n_cal_pos = int(ycal.sum())
    qhats_mondrian = calibrate_threshold_mondrian(ycal, cal_p_cal, ALPHA)
    in_set_1_m, in_set_0_m = predict_sets_mondrian(test_p_cal, qhats_mondrian)
    coverage_mondrian = coverage_and_width(ytest, in_set_1_m, in_set_0_m)

    fold_results.append({
        "fold": int(fold_k), "seed": int(_seed), "n_train": int(len(Xtr)), "n_test": int(len(Xtest)),
        "n_test_pos": int(ytest.sum()), "n_cal_pos": n_cal_pos,
        "val_selected_threshold": best_threshold,
        "val_tss_at_selected_threshold": val_best_tss, "wall_clock_s": info["wall_clock_s"],
        "qhat": qhat, "qhats_mondrian": qhats_mondrian,
        "y_test": ytest, "p_test_raw": test_p_raw, "p_test_cal": test_p_cal,
        "threshold": best_threshold, "coverage": coverage, "coverage_mondrian": coverage_mondrian,
    })

    _elapsed = time.time() - _t_cv_start
    _done = _grid_i + 1
    _avg = _elapsed / _done
    _remaining = _avg * (len(_grid) - _done)
    print(f"[progress] fold-seed {_done}/{len(_grid)} done, elapsed {_elapsed/60:.1f}m, "
          f"est. remaining ~{_remaining/60:.1f}m")

print("\nPHASE 3 CELL_3 (5-fold x multi-seed CV training + calibration + conformal): DONE")
"""

# ============================== CELL_4 ==============================
CELL_4 = r"""
import json

# One row per (fold, seed) -- the full, ungrouped result set, not pre-averaged away.
per_fold_seed = []
for r in fold_results:
    cls_m = summarize(r["y_test"], r["p_test_raw"], threshold=r["threshold"])
    prob_raw = probabilistic_summary(r["y_test"], r["p_test_raw"])
    prob_cal = probabilistic_summary(r["y_test"], r["p_test_cal"])
    row = {"fold": r["fold"], "seed": r["seed"], "n_test": r["n_test"], "n_test_pos": r["n_test_pos"],
           "n_cal_pos": r["n_cal_pos"],
           "classification": cls_m, "probabilistic_raw": prob_raw,
           "probabilistic_calibrated": prob_cal, "qhat": r["qhat"], "coverage": r["coverage"],
           "qhats_mondrian": r["qhats_mondrian"], "coverage_mondrian": r["coverage_mondrian"]}
    per_fold_seed.append(row)
    print(f"fold {r['fold']} seed {r['seed']}: classification={cls_m} coverage={r['coverage']} "
          f"coverage_mondrian={r['coverage_mondrian']} n_cal_pos={r['n_cal_pos']}")

SEEDS_USED = sorted(set(r["seed"] for r in per_fold_seed))
FOLDS_USED = sorted(set(r["fold"] for r in per_fold_seed))

# Per-fold aggregate across seeds: mean +/- std, not a single run.
per_fold = []
for fk in FOLDS_USED:
    rows = [r for r in per_fold_seed if r["fold"] == fk]
    per_fold.append({
        "fold": fk, "n_seeds": len(rows),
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
for s in SEEDS_USED:
    rows = [r for r in fold_results if r["seed"] == s]
    y_pooled_s = np.concatenate([r["y_test"] for r in rows])
    p_raw_pooled_s = np.concatenate([r["p_test_raw"] for r in rows])
    p_cal_pooled_s = np.concatenate([r["p_test_cal"] for r in rows])
    y_pred_pooled_s = np.concatenate([(r["p_test_raw"] >= r["threshold"]).astype(int) for r in rows])
    per_seed_pooled.append({
        "seed": s,
        "pooled_tss": tss(y_pooled_s, y_pred_pooled_s),
        "pooled_hss": hss(y_pooled_s, y_pred_pooled_s),
        "pooled_bss_raw": brier_skill_score(y_pooled_s, p_raw_pooled_s),
        "pooled_bss_calibrated": brier_skill_score(y_pooled_s, p_cal_pooled_s),
    })

results = {
    "protocol": "5-fold partition cross-validation (SWAN-SF's own partitions), multi-seed",
    "model": MODEL_DESC,
    "seeds": SEEDS_USED,
    "n_total_windows": int(sum(r["n_test"] for r in fold_results) // len(SEEDS_USED)),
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

print("\n" + json.dumps(results, indent=2))
out_json = os.path.join(OUT_DIR, "phase3_transformer_cv_results.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"Wrote {out_json}")
print("PHASE 3 CELL_4 (pooled evaluation + save): DONE")
"""
