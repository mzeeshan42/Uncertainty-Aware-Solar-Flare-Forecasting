"""Local dry-run of kaggle_04_phase3_transformer.py's CELL_1..CELL_4 against a small
fabricated meta/timeseries parquet pair shaped like real Cycle 24 output, executed via
exec exactly as Kaggle would run them. No real data touched.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kaggle_04_phase3_transformer as cells  # noqa: E402

FEATURE_COLS = [
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]


def make_fake_swan(n_regions_per_partition=70, windows_per_region=6, flare_rate=0.06, seed=0):
    rng = np.random.default_rng(seed)
    meta_rows, ts_rows = [], []
    wid = 0
    for part in range(1, 6):
        for r in range(n_regions_per_partition):
            region_id = part * 1000 + r
            base = rng.normal(0, 1, size=len(FEATURE_COLS))
            p_flare = rng.beta(2.0, 2.0 / flare_rate - 2.0)
            for w in range(windows_per_region):
                label = int(rng.binomial(1, p_flare))
                window_id = f"fake_{wid}"
                wid += 1
                meta_rows.append({
                    "window_id": window_id, "region_id": region_id, "partition": part,
                    "mflare_last": label, "xflare_last": 0,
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
    fake_tables = {"meta": meta_all, "ts": ts_all}

    def fake_read_parquet(path, *a, **kw):
        path = str(path)
        return fake_tables["meta"] if "meta" in path else fake_tables["ts"]

    ns = {}
    with mock.patch("pandas.read_parquet", side_effect=fake_read_parquet):
        exec(compile(cells.CELL_1, "<CELL_1>", "exec"), ns)
    assert ns["X"].shape[1:] == (60, len(FEATURE_COLS))
    print("CELL_1 dry-run OK:", ns["X"].shape)

    exec(compile(cells.CELL_2, "<CELL_2>", "exec"), ns)
    print("CELL_2 dry-run OK: helpers defined")

    cell3 = cells.CELL_3.replace("max_epochs=40, patience=5", "max_epochs=5, patience=3")
    cell3 = cell3.replace("SEEDS = [0, 1, 2, 3, 4]", "SEEDS = [0, 1]")  # keep dry-run fast
    exec(compile(cell3, "<CELL_3>", "exec"), ns)
    assert len(ns["fold_results"]) == 10  # 5 folds x 2 seeds
    print("CELL_3 dry-run OK: 5 folds x 2 seeds trained")

    ns["OUT_DIR"] = tempfile.mkdtemp()
    exec(compile(cells.CELL_4, "<CELL_4>", "exec"), ns)
    results = ns["results"]
    assert -1.0 <= results["mean_pooled_tss_across_seeds"] <= 1.0
    assert 0.0 <= results["mean_coverage_flare_mondrian_overall"] <= 1.0
    assert len(results["per_seed_pooled"]) == 2
    assert len(results["per_fold"]) == 5
    print("CELL_4 dry-run OK:", {
        "mean_pooled_tss_across_seeds": results["mean_pooled_tss_across_seeds"],
        "std_pooled_tss_across_seeds": results["std_pooled_tss_across_seeds"],
        "mean_coverage_flare_global_overall": results["mean_coverage_flare_global_overall"],
        "mean_coverage_flare_mondrian_overall": results["mean_coverage_flare_mondrian_overall"],
    })

    print("\nALL CELLS RAN END-TO-END ON FABRICATED DATA")


if __name__ == "__main__":
    main()
