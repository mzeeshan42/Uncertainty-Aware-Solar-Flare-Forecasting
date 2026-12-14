"""Phase 4: cross-cycle evaluation. Train on real SWAN-SF Cycle 24 only (region-disjoint
train/val/cal split, no partition held out -- there's no within-Cycle24 test fold here,
because Cycle 25 IS the test set), evaluate on the ENTIRE self-built Cycle 25 set
(docs/CYCLE25_BUILD.md: "Since Cycle 25 is evaluation-only, no train/val split is needed
within it -- the whole set is held out").

Same model, calibration and conformal design as Phase 3's final (multi-seed,
capacity-matched TinyFlareTransformer, BSS-Platt calibration, both global and Mondrian
split conformal) -- reused as-is so any TSS/coverage difference reflects the cross-cycle
generalization question (Sun et al. 2022; Wang et al. 2020; Ahmadzadeh et al. 2021 all
flag this as a real robustness concern for flare forecasting), not a different recipe.

Known, flagged (not engineered away) distribution differences between train (Cycle 24)
and test (Cycle 25), per docs/CYCLE25_BUILD.md and the EXPERIMENT_LOG sanity-check note:
- Cycle 25's M-positive rate (~3.3%) is ~128x Cycle 24's (~0.025%) -- windows/region is
  also ~7x lower (Cycle 25's non-overlapping-by-design windowing vs Cycle 24's denser
  sliding windows). A model trained on Cycle 24's extreme imbalance, and conformal
  calibrated on Cycle 24's cal-fold score distribution, is being applied to a test set
  with a very different marginal class balance -- this is itself a legitimate thing to
  report, not a bug to "fix" by re-weighting Cycle 25 to look like Cycle 24.
- Cycle 24 (SWAN-SF) spans 2010-2018 (includes the Cycle 24 solar minimum); Cycle 25's
  self-built window spans 2022-2024 (near Cycle 25's maximum) -- real solar-cycle-phase
  covariate shift, not an artifact.
- Cycle 25's features are standardized using Cycle 24's TRAIN-fold mean/std (never
  re-fit on Cycle 25), the correct practice for an external, held-out evaluation set.

Needs internet: false (reads two pre-built Kaggle Datasets,
swan-sf-cycle24-windows and swan-sf-cycle25-windows).
"""

# ============================== CELL_1 ==============================
CELL_1 = r"""
import os
import numpy as np
import pandas as pd

# Real mount path confirmed via debug walk: when a kernel attaches two dataset_sources
# from the same owner, Kaggle nests them under /kaggle/input/datasets/<owner>/<slug>/,
# not the usual /kaggle/input/<slug>/ (which is what Phase 3's single-dataset kernel
# used successfully). Not documented anywhere obvious -- found by listing the directory.
C24_DIR = "/kaggle/input/datasets/hamzaibrahim44/swan-sf-cycle24-windows"
C25_DIR = "/kaggle/input/datasets/hamzaibrahim44/swan-sf-cycle25-windows"
OUT_DIR = "/kaggle/working/out"
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]
WINDOW_ROWS = 60
ALPHA = 0.1

def load_windows(meta_path, ts_path, label="data"):
    meta_all = pd.read_parquet(meta_path)
    ts_all = pd.read_parquet(ts_path)
    print(f"[{label}] loaded meta: {len(meta_all)} windows, ts: {len(ts_all)} timestep-rows")

    counts = ts_all.groupby("window_id", sort=False).size()
    bad_ids = set(counts[counts != WINDOW_ROWS].index)
    nan_ids = set(ts_all.loc[ts_all[FEATURE_COLS].isna().any(axis=1), "window_id"].unique())
    bad_ids |= nan_ids
    if bad_ids:
        print(f"[{label}] dropping {len(bad_ids)} windows ({len(nan_ids)} with NaN features, "
              f"{len(bad_ids) - len(nan_ids)} with != {WINDOW_ROWS} timesteps)")
        meta_all = meta_all[~meta_all["window_id"].isin(bad_ids)].reset_index(drop=True)
        ts_all = ts_all[~ts_all["window_id"].isin(bad_ids)].reset_index(drop=True)

    n_windows = len(meta_all)
    wids_from_ts = np.array(ts_all["window_id"].tolist()).reshape(n_windows, WINDOW_ROWS)[:, 0]
    wids_from_meta = np.array(meta_all["window_id"].tolist())
    assert (wids_from_ts == wids_from_meta).all(), "window order mismatch between meta and timeseries"

    X = ts_all[FEATURE_COLS].values.reshape(n_windows, WINDOW_ROWS, len(FEATURE_COLS)).astype(np.float32)
    y = meta_all["mflare_last"].astype(int).values
    region_id = meta_all["region_id"].values
    print(f"[{label}] X shape: {X.shape}, positive rate: {y.mean():.5f} ({y.sum()}/{len(y)}), "
          f"regions: {len(np.unique(region_id))}")
    return X, y, region_id

X24, y24, region24 = load_windows(
    os.path.join(C24_DIR, "swan_sf_cycle24_windows_meta.parquet"),
    os.path.join(C24_DIR, "swan_sf_cycle24_windows_timeseries.parquet"),
    label="Cycle24 (train)",
)
X25, y25, region25 = load_windows(
    os.path.join(C25_DIR, "swan_sf_cycle25_windows_meta.parquet"),
    os.path.join(C25_DIR, "swan_sf_cycle25_windows_timeseries.parquet"),
    label="Cycle25 (external test)",
)
print("PHASE 4 CELL_1 (load Cycle24 train + Cycle25 external test): DONE")
"""

# ============================== CELL_2 ==============================
# Identical helper functions to Phase 3's final design (kaggle_04_phase3_transformer.py
# CELL_2): model, training loop, calibration, global + Mondrian conformal, metrics.
CELL_2 = r"""
import math
import time
import torch
from torch import nn
from scipy.optimize import minimize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"training on: {device}")

def region_safe_three_way_split(region_id_arr, val_frac=0.15, cal_frac=0.15, seed=0):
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

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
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
    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, z, y):
        z = np.asarray(z, dtype=float); y = np.asarray(y, dtype=float)
        def brier_loss(params):
            a, b = params
            p = 1.0 / (1.0 + np.exp(-(a * z + b)))
            return float(np.mean((p - y) ** 2))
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
    return {
        "brier": brier_score(y_true, p), "bss": brier_skill_score(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }

print("PHASE 4 CELL_2 (helper functions defined): DONE")
"""

# ============================== CELL_3 ==============================
CELL_3 = r"""
# Train on Cycle24 only (region-disjoint train/val/cal, NO fold held out -- Cycle25 is
# the external test set), multi-seed (5 seeds), same capacity-matched model as Phase 3's
# final design. Evaluate the trained+calibrated model on the ENTIRE Cycle25 set.
SEEDS = [0, 1, 2, 3, 4]
MODEL_DESC = "TinyFlareTransformer (d_model=32, n_heads=2, n_layers=1, weight_decay=1e-3)"

seed_results = []
_t_start = time.time()
for _i, _seed in enumerate(SEEDS):
    print(f"\n=== seed {_seed}: train on Cycle24, eval on Cycle25 ===")
    train_mask, val_mask, cal_mask = region_safe_three_way_split(
        region24, val_frac=0.15, cal_frac=0.15, seed=_seed
    )
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    cal_idx = np.where(cal_mask)[0]
    assert set(region24[train_idx]).isdisjoint(set(region24[val_idx]))
    assert set(region24[train_idx]).isdisjoint(set(region24[cal_idx]))
    assert set(region24[val_idx]).isdisjoint(set(region24[cal_idx]))

    Xtr_raw, ytr = X24[train_idx], y24[train_idx]
    Xval_raw, yval = X24[val_idx], y24[val_idx]
    Xcal_raw, ycal = X24[cal_idx], y24[cal_idx]

    mean, std = standardize_fit(Xtr_raw)
    Xtr = standardize_apply(Xtr_raw, mean, std)
    Xval = standardize_apply(Xval_raw, mean, std)
    Xcal = standardize_apply(Xcal_raw, mean, std)
    # Cycle25 standardized with Cycle24's TRAIN-fold mean/std -- never re-fit on the
    # external test set.
    X25_std = standardize_apply(X25, mean, std)

    print(f"  Cycle24 train: {len(Xtr)} windows / {len(np.unique(region24[train_idx]))} regions, "
          f"pos={int(ytr.sum())}; val: {len(Xval)}, pos={int(yval.sum())}; "
          f"cal: {len(Xcal)}, pos={int(ycal.sum())}")
    print(f"  Cycle25 eval (external, held out entirely): {len(X25_std)} windows, pos={int(y25.sum())}")

    seq_len = Xtr.shape[1]
    model = TinyFlareTransformer(n_features=Xtr.shape[-1], d_model=32, n_heads=2, n_layers=1, seq_len=seq_len)
    info = train_model(model, Xtr, ytr, Xval, yval, max_epochs=40, patience=5, seed=_seed,
                        balanced_sampling=True, weight_decay=1e-3)
    print(f"  wall clock: {info['wall_clock_s']:.1f}s, best val loss: {info['best_val_loss']:.4f}")

    val_logits = predict_logits(model, Xval)
    cal_logits = predict_logits(model, Xcal)
    test_logits = predict_logits(model, X25_std)  # "test" here = the Cycle25 external set

    val_p_raw = sigmoid(val_logits)
    test_p_raw = sigmoid(test_logits)

    calibrator = BSSPlattCalibrator().fit(cal_logits, ycal)
    cal_p_cal = calibrator.predict_proba(cal_logits)
    test_p_cal = calibrator.predict_proba(test_logits)

    best_threshold, val_best_tss = best_threshold_by_tss(yval, val_p_raw)

    n_cal_pos = int(ycal.sum())
    qhat = calibrate_threshold(ycal, cal_p_cal, ALPHA)
    in_set_1, in_set_0 = predict_sets(test_p_cal, qhat)
    coverage = coverage_and_width(y25, in_set_1, in_set_0)

    qhats_mondrian = calibrate_threshold_mondrian(ycal, cal_p_cal, ALPHA)
    in_set_1_m, in_set_0_m = predict_sets_mondrian(test_p_cal, qhats_mondrian)
    coverage_mondrian = coverage_and_width(y25, in_set_1_m, in_set_0_m)

    seed_results.append({
        "seed": int(_seed), "n_train": int(len(Xtr)), "n_test": int(len(X25_std)),
        "n_test_pos": int(y25.sum()), "n_cal_pos": n_cal_pos,
        "val_selected_threshold": best_threshold, "val_tss_at_selected_threshold": val_best_tss,
        "wall_clock_s": info["wall_clock_s"], "qhat": qhat, "qhats_mondrian": qhats_mondrian,
        "y_test": y25, "p_test_raw": test_p_raw, "p_test_cal": test_p_cal,
        "threshold": best_threshold, "coverage": coverage, "coverage_mondrian": coverage_mondrian,
    })

    _elapsed = time.time() - _t_start
    _done = _i + 1
    _avg = _elapsed / _done
    _remaining = _avg * (len(SEEDS) - _done)
    print(f"[progress] seed {_done}/{len(SEEDS)} done, elapsed {_elapsed/60:.1f}m, "
          f"est. remaining ~{_remaining/60:.1f}m")

print("\nPHASE 4 CELL_3 (cross-cycle: train Cycle24, eval Cycle25, multi-seed): DONE")
"""

# ============================== CELL_4 ==============================
CELL_4 = r"""
import json

per_seed = []
for r in seed_results:
    cls_m = summarize(r["y_test"], r["p_test_raw"], threshold=r["threshold"])
    prob_raw = probabilistic_summary(r["y_test"], r["p_test_raw"])
    prob_cal = probabilistic_summary(r["y_test"], r["p_test_cal"])
    row = {"seed": r["seed"], "n_test": r["n_test"], "n_test_pos": r["n_test_pos"],
           "n_cal_pos": r["n_cal_pos"], "classification": cls_m,
           "probabilistic_raw": prob_raw, "probabilistic_calibrated": prob_cal,
           "qhat": r["qhat"], "coverage": r["coverage"],
           "qhats_mondrian": r["qhats_mondrian"], "coverage_mondrian": r["coverage_mondrian"]}
    per_seed.append(row)
    print(f"seed {r['seed']}: classification={cls_m} coverage={r['coverage']} "
          f"coverage_mondrian={r['coverage_mondrian']}")

results = {
    "protocol": "Cross-cycle evaluation: train on Cycle24 (region-disjoint train/val/cal, "
                "no fold held out), evaluate on the ENTIRE self-built Cycle25 set "
                "(external, never seen in training/calibration). Multi-seed (5 seeds).",
    "model": MODEL_DESC,
    "seeds": [r["seed"] for r in seed_results],
    "n_train_cycle24_total": int(len(y24)), "n_test_cycle25_total": int(len(y25)),
    "cycle24_positive_rate": float(np.mean(y24)), "cycle25_positive_rate": float(np.mean(y25)),
    "conformal_alpha": ALPHA,
    "per_seed": per_seed,
    "mean_tss_across_seeds": float(np.mean([s["classification"]["tss"] for s in per_seed])),
    "std_tss_across_seeds": float(np.std([s["classification"]["tss"] for s in per_seed])),
    "mean_hss_across_seeds": float(np.mean([s["classification"]["hss"] for s in per_seed])),
    "mean_bss_calibrated_across_seeds": float(np.mean([s["probabilistic_calibrated"]["bss"] for s in per_seed])),
    "std_bss_calibrated_across_seeds": float(np.std([s["probabilistic_calibrated"]["bss"] for s in per_seed])),
    "mean_coverage_flare_global_across_seeds": float(np.mean([s["coverage"]["coverage_flare"] for s in per_seed])),
    "mean_coverage_flare_mondrian_across_seeds": float(np.mean([s["coverage_mondrian"]["coverage_flare"] for s in per_seed])),
    "std_coverage_flare_mondrian_across_seeds": float(np.std([s["coverage_mondrian"]["coverage_flare"] for s in per_seed])),
    "mean_set_size_mondrian_across_seeds": float(np.mean([s["coverage_mondrian"]["mean_set_size"] for s in per_seed])),
}

print("\n" + json.dumps(results, indent=2))
out_json = os.path.join(OUT_DIR, "phase4_cross_cycle_results.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"Wrote {out_json}")
print("PHASE 4 CELL_4 (pooled evaluation + save): DONE")
"""
