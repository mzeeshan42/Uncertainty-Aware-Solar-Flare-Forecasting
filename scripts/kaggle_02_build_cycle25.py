"""Kaggle notebook cells for Phase 1's self-built Cycle 25 evaluation set.

Paste CELL_4, CELL_5, CELL_6 (in that order) into new cells of the SAME Kaggle notebook
used for kaggle_01_download_parse_swan_sf.py, after Cell 3 has already produced
/kaggle/working/out/swan_sf_cycle24_windows_{meta,timeseries}.parquet.

Data sources (all confirmed reachable and correctly formatted from this machine before
writing this file -- not guessed):
  - SHARP keywords: drms query against hmi.sharp_cea_720s (same 24 features, 12-min
    cadence, confirmed against a real 2020 sample).
  - Flare catalog: sunpy Fido/HEK query filtered to FRM.Name == "SWPC" (NOAA's own flare
    reports, republished through HEK). Confirmed against the real 2017-09-06 X9.3 flare
    and the real May 2024 superstorm (AR 13664, X5.8/X1.5), both came back correct.
  - The old NCEI yearly goes-xrs-report_*.txt archive is DEAD past 2017 (checked: file
    list stops at "2017-ytd"); ftp.swpc.noaa.gov is unreachable from this machine. HEK is
    the only verified-working source for post-2017 flare events here.

Design choices made here (flagged explicitly, since this set is self-built, not from a
published, exactly-reproduced method):
  - Time range 2022-01-01 to 2024-12-31 (3 years): skips the 2019-2021 solar minimum to
    keep flare activity (and so positive-class windows) meaningful, and keeps the pull
    size tractable. Not the full Cycle 25 to date.
  - Non-overlapping 12h windows per region (one window every 60 rows), unlike SWAN-SF's
    own denser sliding windows. This is an evaluation set (train on Cycle 24 only, per the
    project plan), so window density matters less than having clean, non-redundant windows.
  - Windows require all 60 rows present at exact 12-minute spacing (no gaps); anything
    else is dropped rather than interpolated.
  - Label flags use the SAME "at least this class occurs in the next 24h" convention
    documented in docs/SWAN_SF_FORMAT.md for the real SWAN-SF data, so Cycle 24 and
    Cycle 25 labels are directly comparable.
  - Windows where NOAA_AR == 0 (SHARP region not yet assigned a NOAA number) are dropped,
    since flare matching needs a NOAA AR number. This is a standard limitation, not an
    oversight -- flagged here for the Methodology chapter.
"""

# ============================== CELL 3B ==============================
# Cleanup: free the raw .tar.gz archives (already parsed into parquet, no longer needed)
# and remove the hidden .ipynb_checkpoints folder, which Kaggle's "New Dataset" rejects
# with "File name contains invalid characters" because it starts with a dot.
CELL_3B = r"""
import shutil
shutil.rmtree("/kaggle/working/raw", ignore_errors=True)
shutil.rmtree("/kaggle/working/.ipynb_checkpoints", ignore_errors=True)
print("cleanup done -- retry New Dataset now")
"""

# ============================== CELL 4 ==============================
# Flare catalog via HEK (chunked by month, with retries). Takes a few minutes.
# Kaggle's base image doesn't ship sunpy or drms, so install them first.
CELL_4 = r"""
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

flare_frames = []
for m_start, m_end in month_ranges(CYCLE25_START, CYCLE25_END):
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

flares = pd.concat(flare_frames, ignore_index=True)
flares["event_starttime"] = pd.to_datetime(flares["event_starttime"])
flares = flares[flares["ar_noaanum"] > 0].copy()
flares["goes_letter"] = flares["fl_goescls"].astype(str).str[0]
flares.to_parquet("/kaggle/working/out/cycle25_flare_catalog.parquet", index=False)
print("TOTAL usable flare events (NOAA AR known):", len(flares))
print("PHASE 1 CYCLE25 FLARE CATALOG: DONE")
"""

# ============================== CELL 5 ==============================
# SHARP keyword pull (chunked by month, with retries). This is the long-running cell.
CELL_5 = r"""
import os
import drms

os.makedirs("/kaggle/working/out", exist_ok=True)

FEATURE_COLS = [
    "TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
    "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
    "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE",
]
KEYS = "T_REC,HARPNUM,NOAA_AR," + ",".join(FEATURE_COLS)

# JSOC rejects an all-HARPs query over a full month with status=6 (request too large,
# confirmed by testing locally: 14 days / ~12,000 rows succeeds, a full month fails).
# Pull in 7-day chunks instead -- confirmed safe (~3,700 rows/week).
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
sharp_chunks = []
for w_start, w_end in week_ranges(CYCLE25_START, CYCLE25_END):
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

sharp_all = pd.concat(sharp_chunks, ignore_index=True)
sharp_all["T_REC"] = pd.to_datetime(sharp_all["T_REC"].str.replace("_TAI", ""), format="%Y.%m.%d_%H:%M:%S")
sharp_all = sharp_all[sharp_all["NOAA_AR"] > 0].copy()
sharp_all = sharp_all.dropna(subset=FEATURE_COLS)
sharp_all.to_parquet("/kaggle/working/out/cycle25_sharp_raw.parquet", index=False)
print("TOTAL usable SHARP rows (NOAA AR known, no NaN features):", len(sharp_all))
print("PHASE 1 CYCLE25 SHARP PULL: DONE")
"""

# ============================== CELL 6 ==============================
# Build 12h windows (non-overlapping) per NOAA AR, label from the flare catalog, save
# parquet files in the SAME schema as the Cycle 24 ones (window_id, region_id, ...).
CELL_6 = r"""
import os
os.makedirs("/kaggle/working/out", exist_ok=True)

LABEL_COLS = ["BFLARE", "CFLARE", "MFLARE", "XFLARE"]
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
        t = block["T_REC"].to_numpy()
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
                "window_id": window_id,
                "region_id": int(ar),
                "partition": "cycle25",
                "class_folder": "NA",
                "window_start": str(block["T_REC"].iloc[0]),
                "window_end": str(t_end),
                "n_rows": WINDOW_ROWS,
                **labels,
            })
            sub = block[FEATURE_COLS].copy().reset_index(drop=True)
            sub.insert(0, "timestep_idx", range(WINDOW_ROWS))
            sub.insert(0, "window_id", window_id)
            ts_rows.append(sub)
            i += STEP_ROWS
        else:
            i += 1  # slide by one row past the gap and retry

meta_c25 = pd.DataFrame(meta_rows)
ts_c25 = pd.concat(ts_rows, ignore_index=True) if ts_rows else pd.DataFrame()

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
