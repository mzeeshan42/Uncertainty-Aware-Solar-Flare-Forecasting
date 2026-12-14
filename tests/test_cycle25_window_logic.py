"""Local dry-run of CELL_6's window-building/labeling logic on fabricated data, to catch
bugs before handing the real cells to the user for a ~hour-long Kaggle run."""
import os
import pandas as pd
import numpy as np

# --- fabricate sharp_all: one NOAA AR, 130 contiguous 12-min rows (= 26 hours), ---
# --- plus a second AR with a gap in the middle to test the gap-skip path ---
FEATURE_COLS = ["F1", "F2"]

t0 = pd.Timestamp("2022-03-01 00:00:00")
rows = []
for i in range(130):
    rows.append({"NOAA_AR": 111, "T_REC": t0 + pd.Timedelta(minutes=12 * i), "F1": i, "F2": -i})
# AR 222: 70 rows, then a 1-hour gap, then 70 more rows
t1 = pd.Timestamp("2022-03-05 00:00:00")
for i in range(70):
    rows.append({"NOAA_AR": 222, "T_REC": t1 + pd.Timedelta(minutes=12 * i), "F1": i, "F2": i})
t1b = t1 + pd.Timedelta(minutes=12 * 70) + pd.Timedelta(hours=1)
for i in range(70):
    rows.append({"NOAA_AR": 222, "T_REC": t1b + pd.Timedelta(minutes=12 * i), "F1": i, "F2": i})
sharp_all = pd.DataFrame(rows)

# --- fabricate flares: one M-class flare 3h after AR111's first window ends,
# --- one C-class flare 30h after (should NOT land in any 24h horizon here) ---
flares = pd.DataFrame([
    {"ar_noaanum": 111, "event_starttime": t0 + pd.Timedelta(hours=12, minutes=36 + 180), "goes_letter": "M"},
    {"ar_noaanum": 111, "event_starttime": t0 + pd.Timedelta(hours=12 + 30), "goes_letter": "C"},
])

LABEL_COLS = ["BFLARE", "CFLARE", "MFLARE", "XFLARE"]
CLASS_RANK = {"B": 1, "C": 2, "M": 3, "X": 4}
WINDOW_ROWS = 60
STEP_ROWS = 60
HORIZON = pd.Timedelta(hours=24)
STEP_SECONDS = 720

flares_by_ar = {}
for ar, grp in flares.groupby("ar_noaanum"):
    flares_by_ar[int(ar)] = grp.sort_values("event_starttime")[["event_starttime", "goes_letter"]].to_numpy()

def label_window(ar, t_end):
    evs = flares_by_ar.get(int(ar))
    if evs is None:
        return {"bflare_last": 0, "cflare_last": 0, "mflare_last": 0, "xflare_last": 0}
    horizon_end = t_end + HORIZON
    best_rank = 0
    for t_start, letter in evs:
        if t_end < t_start <= horizon_end:
            best_rank = max(best_rank, CLASS_RANK.get(letter, 0))
    return {
        "bflare_last": int(best_rank >= 1),
        "cflare_last": int(best_rank >= 2),
        "mflare_last": int(best_rank >= 3),
        "xflare_last": int(best_rank >= 4),
    }

meta_rows = []
ts_rows = []
window_counter = 0

for ar, grp in sharp_all.sort_values("T_REC").groupby("NOAA_AR"):
    grp = grp.reset_index(drop=True)
    n = len(grp)
    i = 0
    while i + WINDOW_ROWS <= n:
        block = grp.iloc[i:i + WINDOW_ROWS]
        gaps_ok = all(
            (block["T_REC"].iloc[j + 1] - block["T_REC"].iloc[j]).total_seconds() == STEP_SECONDS
            for j in range(WINDOW_ROWS - 1)
        )
        if gaps_ok:
            t_end = block["T_REC"].iloc[-1]
            window_id = f"c25_{int(ar)}_{window_counter}"
            window_counter += 1
            labels = label_window(ar, t_end)
            meta_rows.append({
                "window_id": window_id, "region_id": int(ar), "partition": "cycle25",
                "class_folder": "NA", "window_start": str(block["T_REC"].iloc[0]),
                "window_end": str(t_end), "n_rows": WINDOW_ROWS, **labels,
            })
            sub = block[FEATURE_COLS].copy().reset_index(drop=True)
            sub.insert(0, "timestep_idx", range(WINDOW_ROWS))
            sub.insert(0, "window_id", window_id)
            ts_rows.append(sub)
            i += STEP_ROWS
        else:
            i += 1

meta_c25 = pd.DataFrame(meta_rows)
ts_c25 = pd.concat(ts_rows, ignore_index=True)

print(meta_c25)
print()
# AR111: 130 contiguous rows -> 2 non-overlapping 60-row windows (0-59, 60-119), 10 left over.
ar111 = meta_c25[meta_c25.region_id == 111].reset_index(drop=True)
assert len(ar111) == 2, f"expected 2 windows for AR111, got {len(ar111)}"
w0 = ar111.iloc[0]  # ends t0+11h48m; M flare at t0+15h36m falls in (end, end+24h] -> M (so C,B too)
assert (w0.bflare_last, w0.cflare_last, w0.mflare_last, w0.xflare_last) == (1, 1, 1, 0)
w1 = ar111.iloc[1]  # ends t0+23h48m; only the C flare at t0+30h falls in (end, end+24h]
assert (w1.bflare_last, w1.cflare_last, w1.mflare_last, w1.xflare_last) == (1, 1, 0, 0)

# AR222: gap-skip must not merge across the 1h gap -> exactly 2 clean windows (not 1, not 3)
ar222 = meta_c25[meta_c25.region_id == 222]
assert len(ar222) == 2, f"expected 2 gap-respecting windows for AR222, got {len(ar222)}"
assert (ar222[["bflare_last", "cflare_last", "mflare_last", "xflare_last"]].to_numpy() == 0).all()

assert len(meta_c25) == 4
print("ALL CHECKS PASSED")

# Also validate scripts/kaggle_05_build_cycle25_batch.py CELL_3 directly via exec
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kaggle_05_build_cycle25_batch as c25_cells

with tempfile.TemporaryDirectory() as tmpdir:
    cell3_src = c25_cells.CELL_3.replace("/kaggle/working/out", tmpdir.replace("\\", "/"))
    ns = {
        "os": os, "pd": pd, "np": np,
        "flares": flares.copy(),
        "sharp_all": sharp_all.copy(),
        "FEATURE_COLS": FEATURE_COLS,
    }
    exec(compile(cell3_src, "<c25_CELL_3>", "exec"), ns)
    m_exec = ns["meta_c25"]
    assert list(m_exec.columns) == [
        "window_id", "region_id", "partition", "class_folder",
        "window_start", "window_end", "n_rows",
        "bflare_last", "cflare_last", "mflare_last", "xflare_last",
    ], f"unexpected columns: {m_exec.columns.tolist()}"
    assert len(m_exec) == 4
    assert not m_exec[["bflare_last", "cflare_last", "mflare_last", "xflare_last"]].isna().any().any()
    print("kaggle_05_build_cycle25_batch CELL_3 DRY-RUN PASSED")
