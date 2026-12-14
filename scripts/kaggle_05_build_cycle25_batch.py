"""Kaggle notebook cells to rebuild the self-built Cycle 25 evaluation set as ONE
self-contained batch job (`kaggle kernels push`), so the output parquet files are
actually committed and pullable via `kaggle kernels output` -- unlike the original
`kaggle_02_build_cycle25.py` cells, which were only ever run interactively in a live
kernel session whose /kaggle/working files are never part of a committed batch output
(confirmed: a later `kernels push` run of that session failed with a real
FileNotFoundError trying to reuse those files).

Same design, data sources and choices as kaggle_02_build_cycle25.py (see
docs/CYCLE25_BUILD.md) -- this just combines CELL_4 (flare catalog), CELL_5 (SHARP
pull) and CELL_6 (window build) into one notebook with the needed top-level imports and
per-chunk progress/ETA logging added, so it can run unattended start-to-finish.

Needs internet (JSOC `drms` + sunpy/HEK queries) -- enable_internet: true in
kernel-metadata.json, unlike Phase 3's batch kernel.
"""

# ============================== CELL_1 ==============================
CELL_1 = r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sunpy[net]", "drms"], check=True)

import os, time, warnings
import numpy as np
import pandas as pd
from sunpy.net import Fido, attrs as a
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/out", exist_ok=True)

CYCLE25_START = "2022-01-01"
CYCLE25_END = "2024-12-31"

def month_ranges(start, end):
    months = pd.date_range(start, end, freq="MS")
    ranges = []
    for i in range(len(months)):
        m_start = months[i]
        m_end = (m_start + pd.offsets.MonthEnd(1)) + pd.Timedelta(hours=23, minutes=48)
        if m_end > pd.Timestamp(end):
            m_end = pd.Timestamp(end)
        ranges.append((m_start, m_end))
    return ranges

_months = month_ranges(CYCLE25_START, CYCLE25_END)
_t0 = time.time()
flare_frames = []
for _i, (m_start, m_end) in enumerate(_months):
    for attempt in range(5):
        try:
            res = Fido.search(a.Time(m_start, m_end), a.hek.FL, a.hek.FRM.Name == "SWPC")
            tbl = res["hek"]
            n = len(tbl)
            if n:
                df = tbl["event_starttime", "event_peaktime", "event_endtime",
                          "fl_goescls", "ar_noaanum"].to_pandas()
                flare_frames.append(df)
            print(f"{m_start.date()}..{m_end.date()}: {n} flares")
            break
        except Exception as e:
            print(f"  retry {attempt+1}/5 after error: {e}")
            time.sleep(5)
    _elapsed = time.time() - _t0
    _done = _i + 1
    _avg = _elapsed / _done
    _remaining = _avg * (len(_months) - _done)
    print(f"[progress] flare catalog month {_done}/{len(_months)}, elapsed {_elapsed/60:.1f}m, "
          f"est. remaining ~{_remaining/60:.1f}m")

flares = pd.concat(flare_frames, ignore_index=True)
flares["event_starttime"] = pd.to_datetime(flares["event_starttime"])
flares = flares[flares["ar_noaanum"] > 0].copy()
flares["goes_letter"] = flares["fl_goescls"].astype(str).str[0]
flares.to_parquet("/kaggle/working/out/cycle25_flare_catalog.parquet", index=False)
print("TOTAL usable flare events (NOAA AR known):", len(flares))
print("PHASE 1 CYCLE25 FLARE CATALOG: DONE")
"""

# ============================== CELL_2 ==============================
CELL_2 = r"""
import drms

FEATURE_COLS = [
    "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "MEANPOT", "MEANSHR",
    "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP",
    "R_VALUE",
]
KEYS = "T_REC,HARPNUM,NOAA_AR," + ",".join(FEATURE_COLS)

def week_ranges(start, end):
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    ranges = []
    cur = start
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=7) - pd.Timedelta(minutes=12), end)
        ranges.append((cur, nxt))
        cur = cur + pd.Timedelta(days=7)
    return ranges

c = drms.Client()
_weeks = week_ranges(CYCLE25_START, CYCLE25_END)
_t0 = time.time()
sharp_chunks = []
for _i, (w_start, w_end) in enumerate(_weeks):
    ds = f"hmi.sharp_cea_720s[][{w_start:%Y.%m.%d_%H:%M:%S}_TAI-{w_end:%Y.%m.%d_%H:%M:%S}_TAI]"
    for attempt in range(5):
        try:
            k = c.query(ds, key=KEYS)
            n = len(k) if k is not None else 0
            print(f"{w_start.date()}..{w_end.date()}: {n} SHARP rows")
            if n:
                sharp_chunks.append(k)
            break
        except Exception as e:
            print(f"  retry {attempt+1}/5 after error: {e}")
            time.sleep(5)
    _elapsed = time.time() - _t0
    _done = _i + 1
    _avg = _elapsed / _done
    _remaining = _avg * (len(_weeks) - _done)
    print(f"[progress] SHARP week {_done}/{len(_weeks)}, elapsed {_elapsed/60:.1f}m, "
          f"est. remaining ~{_remaining/60:.1f}m")

sharp_all = pd.concat(sharp_chunks, ignore_index=True)
sharp_all["T_REC"] = pd.to_datetime(sharp_all["T_REC"].str.replace("_TAI", ""), format="%Y.%m.%d_%H:%M:%S")
sharp_all = sharp_all[sharp_all["NOAA_AR"] > 0].copy()
for _col in FEATURE_COLS:
    sharp_all[_col] = pd.to_numeric(sharp_all[_col], errors="coerce")
sharp_all = sharp_all.dropna(subset=FEATURE_COLS)
sharp_all.to_parquet("/kaggle/working/out/cycle25_sharp_raw.parquet", index=False)
print("TOTAL usable SHARP rows (NOAA AR known, no NaN features):", len(sharp_all))
print("PHASE 1 CYCLE25 SHARP PULL: DONE")
"""

# ============================== CELL_3 ==============================
CELL_3 = r"""
LABEL_COLS = ["bflare_last", "cflare_last", "mflare_last", "xflare_last"]
CLASS_RANK = {"B": 1, "C": 2, "M": 3, "X": 4}
WINDOW_ROWS = 60          # 60 x 12min = 12h
STEP_ROWS = 60            # non-overlapping windows
HORIZON = pd.Timedelta(hours=24)
STEP_SECONDS = 720        # 12 minutes

flares_by_ar = {}
for ar, grp in flares.groupby("ar_noaanum"):
    flares_by_ar[int(ar)] = grp.sort_values("event_starttime")[["event_starttime", "goes_letter"]].to_numpy()

def label_window(ar, t_end):
    evs = flares_by_ar.get(int(ar))
    if evs is None:
        return {c: 0 for c in LABEL_COLS}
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
ts_c25 = pd.concat(ts_rows, ignore_index=True) if ts_rows else pd.DataFrame()
assert not meta_c25[LABEL_COLS].isna().any().any(), "NaN found in Cycle 25 label columns"
assert not ts_c25[FEATURE_COLS].isna().any().any(), "NaN found in Cycle 25 feature columns"

meta_path = "/kaggle/working/out/swan_sf_cycle25_windows_meta.parquet"
ts_path = "/kaggle/working/out/swan_sf_cycle25_windows_timeseries.parquet"
meta_c25.to_parquet(meta_path, index=False)
ts_c25.to_parquet(ts_path, index=False)

print(f"TOTAL windows: {len(meta_c25)}")
print(f"TOTAL regions: {meta_c25['region_id'].nunique()}")
print(f"M-class positive windows: {int(meta_c25['mflare_last'].sum())}")
print(f"X-class positive windows: {int(meta_c25['xflare_last'].sum())}")
print(f"Wrote {meta_path} ({os.path.getsize(meta_path)/1e6:.1f} MB)")
print(f"Wrote {ts_path} ({os.path.getsize(ts_path)/1e6:.1f} MB)")
print("PHASE 1 CYCLE25 WINDOW BUILD: DONE")
"""
