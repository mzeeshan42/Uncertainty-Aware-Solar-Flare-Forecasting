"""Local dry-run of kaggle_03_phase2_lstm_baseline.py's CELL_1..CELL_4 against a small
fabricated meta/timeseries parquet pair shaped like the real Cycle 24 output, executed
exactly as Kaggle would run them (via exec in a shared namespace) -- before handing the
real cells to Kaggle. No real data touched.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kaggle_03_phase2_lstm_baseline as cells  # noqa: E402

FEATURE_COLS = [
    "TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
    "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
    "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE",
]


def make_fake_swan(n_regions=120, windows_per_region=6, flare_rate=0.08, seed=0):
    rng = np.random.default_rng(seed)
    meta_rows, ts_rows = [], []
    wid = 0
    for r in range(n_regions):
        region_id = 1000 + r
        base = rng.normal(0, 1, size=len(FEATURE_COLS))
        p_flare = rng.beta(2.0, 2.0 / flare_rate - 2.0)
        for w in range(windows_per_region):
            label = int(rng.binomial(1, p_flare))
            window_id = f"fake_{wid}"
            wid += 1
            meta_rows.append({
                "window_id": window_id, "region_id": region_id, "mflare_last": label,
            })
            drift = 0.5 * label
            block = base[None, :] + drift + rng.normal(0, 0.3, size=(60, len(FEATURE_COLS)))
            sub = pd.DataFrame(block, columns=FEATURE_COLS)
            sub.insert(0, "timestep_idx", range(60))
            sub.insert(0, "window_id", window_id)
            ts_rows.append(sub)
    return pd.DataFrame(meta_rows), pd.concat(ts_rows, ignore_index=True)


def main():
    meta_all, ts_all = make_fake_swan()

    # Avoid needing a parquet engine (pyarrow/fastparquet) installed locally just for this
    # dry-run -- Kaggle's base image already has one. What needs checking here is the
    # reshape/split/train/eval LOGIC, not pandas' own parquet round-trip.
    fake_tables = {"meta": meta_all, "ts": ts_all}

    def fake_read_parquet(path, *a, **kw):
        path = str(path)
        return fake_tables["meta"] if "meta" in path else fake_tables["ts"]

    ns = {}
    with mock.patch("pandas.read_parquet", side_effect=fake_read_parquet):
        exec(compile(cells.CELL_1, "<CELL_1>", "exec"), ns)
    assert ns["X"].shape == (len(meta_all), 60, len(FEATURE_COLS)), "bad X shape"
    assert ns["n_windows"] == len(meta_all)
    print("CELL_1 dry-run OK:", ns["X"].shape)

    exec(compile(cells.CELL_2, "<CELL_2>", "exec"), ns)
    assert ns["Xtr"].shape[1:] == (60, len(FEATURE_COLS))
    assert len(ns["Xtr"]) + len(ns["Xval"]) + len(ns["Xcal"]) + len(ns["Xtest"]) == ns["n_windows"]
    print("CELL_2 dry-run OK: region-disjoint split + standardize")

    # CELL_3: cut epochs down so the dry-run is fast; replace max_epochs/patience call values
    cell3 = cells.CELL_3.replace("max_epochs=40, patience=5", "max_epochs=4, patience=2")
    exec(compile(cell3, "<CELL_3>", "exec"), ns)
    print("CELL_3 dry-run OK: trained", ns["info"])

    ns["OUT_DIR"] = tempfile.mkdtemp()
    exec(compile(cells.CELL_4, "<CELL_4>", "exec"), ns)
    results = ns["results"]
    assert -1.0 <= results["tss"] <= 1.0
    assert -1.0 <= results["hss"] <= 1.0
    assert 0.0 <= results["brier"] <= 1.0
    print("CELL_4 dry-run OK:", {k: results[k] for k in ("tss", "hss", "brier", "bss")})

    print("\nALL CELLS RAN END-TO-END ON FABRICATED DATA")


if __name__ == "__main__":
    main()
