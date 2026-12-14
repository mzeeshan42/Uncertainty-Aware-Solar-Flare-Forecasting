"""Local dry-run of kaggle_06_phase4_cross_cycle.py's CELL_1..CELL_4 against fabricated
Cycle24 + Cycle25 parquet pairs shaped like the real outputs, executed via exec exactly
as Kaggle would run them. No real data touched.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kaggle_06_phase4_cross_cycle as cells  # noqa: E402

FEATURE_COLS = [
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]


def make_fake_set(n_regions=80, windows_per_region=6, flare_rate=0.06, seed=0, prefix="fake"):
    rng = np.random.default_rng(seed)
    meta_rows, ts_rows = [], []
    wid = 0
    for r in range(n_regions):
        region_id = 1000 + r
        base = rng.normal(0, 1, size=len(FEATURE_COLS))
        p_flare = rng.beta(2.0, 2.0 / flare_rate - 2.0)
        for w in range(windows_per_region):
            label = int(rng.binomial(1, p_flare))
            window_id = f"{prefix}_{wid}"
            wid += 1
            meta_rows.append({"window_id": window_id, "region_id": region_id, "mflare_last": label})
            drift = 0.5 * label
            block = base[None, :] + drift + rng.normal(0, 0.3, size=(60, len(FEATURE_COLS)))
            sub = pd.DataFrame(block, columns=FEATURE_COLS)
            sub.insert(0, "timestep_idx", range(60))
            sub.insert(0, "window_id", window_id)
            ts_rows.append(sub)
    return pd.DataFrame(meta_rows), pd.concat(ts_rows, ignore_index=True)


def main():
    meta24, ts24 = make_fake_set(n_regions=80, flare_rate=0.06, seed=0, prefix="c24")
    meta25, ts25 = make_fake_set(n_regions=30, flare_rate=0.15, seed=1, prefix="c25")
    tables = {
        "swan_sf_cycle24_windows_meta": meta24, "swan_sf_cycle24_windows_timeseries": ts24,
        "swan_sf_cycle25_windows_meta": meta25, "swan_sf_cycle25_windows_timeseries": ts25,
    }

    def fake_read_parquet(path, *a, **kw):
        path = str(path)
        for key, df in tables.items():
            if key in path:
                return df
        raise FileNotFoundError(path)

    ns = {}
    with mock.patch("pandas.read_parquet", side_effect=fake_read_parquet):
        exec(compile(cells.CELL_1, "<CELL_1>", "exec"), ns)
    assert ns["X24"].shape[1:] == (60, len(FEATURE_COLS))
    assert ns["X25"].shape[1:] == (60, len(FEATURE_COLS))
    print("CELL_1 dry-run OK:", ns["X24"].shape, ns["X25"].shape)

    exec(compile(cells.CELL_2, "<CELL_2>", "exec"), ns)
    print("CELL_2 dry-run OK: helpers defined")

    cell3 = cells.CELL_3.replace("max_epochs=40, patience=5", "max_epochs=5, patience=3")
    cell3 = cell3.replace("SEEDS = [0, 1, 2, 3, 4]", "SEEDS = [0, 1]")
    exec(compile(cell3, "<CELL_3>", "exec"), ns)
    assert len(ns["seed_results"]) == 2
    print("CELL_3 dry-run OK: 2 seeds trained, evaluated on fake Cycle25")

    ns["OUT_DIR"] = tempfile.mkdtemp()
    exec(compile(cells.CELL_4, "<CELL_4>", "exec"), ns)
    results = ns["results"]
    assert -1.0 <= results["mean_tss_across_seeds"] <= 1.0
    assert 0.0 <= results["mean_coverage_flare_mondrian_across_seeds"] <= 1.0
    assert len(results["per_seed"]) == 2
    print("CELL_4 dry-run OK:", {
        "mean_tss_across_seeds": results["mean_tss_across_seeds"],
        "mean_coverage_flare_global": results["mean_coverage_flare_global_across_seeds"],
        "mean_coverage_flare_mondrian": results["mean_coverage_flare_mondrian_across_seeds"],
    })

    print("\nALL PHASE 4 CELLS RAN END-TO-END ON FABRICATED DATA")


if __name__ == "__main__":
    main()
