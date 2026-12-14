"""Kaggle notebook cells for Phase 1's SWAN-SF (Cycle 24) data pull.

This file is kept in the repo for the record; paste its three CELL blocks into a Kaggle
notebook one at a time (internet must be ON in notebook Settings). Confirmed file layout
is documented in docs/SWAN_SF_FORMAT.md -- this parser is not a guess.
"""

# ============================== CELL 1 ==============================
CELL_1 = r"""
import os, io, re, time, tarfile
import requests
import pandas as pd

RAW_DIR = "/kaggle/working/raw"
OUT_DIR = "/kaggle/working/out"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    "partition1_instances.tar.gz": 3642446,
    "partition2_instances.tar.gz": 3642449,
    "partition3_instances.tar.gz": 3642433,
    "partition4_instances.tar.gz": 3642451,
    "partition5_instances.tar.gz": 3642450,
}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-script/1.0"}
print("ready")
"""

# ============================== CELL 2 ==============================
CELL_2 = r"""
def download_resumable(name, file_id):
    path = os.path.join(RAW_DIR, name)
    url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
    head = requests.head(url, headers=HEADERS, timeout=60, allow_redirects=True)
    total = int(head.headers.get("Content-Length", 0))
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have and total and have >= total:
        print(f"{name}: already complete ({have} bytes)")
        return path
    mode = "ab" if have else "wb"
    req_headers = dict(HEADERS)
    if have:
        req_headers["Range"] = f"bytes={have}-"
        print(f"{name}: resuming from {have} / {total} bytes")
    else:
        print(f"{name}: starting download, {total} bytes")
    t0 = time.time()
    with requests.get(url, headers=req_headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path, mode) as f:
            downloaded = have
            last_print = time.time()
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                downloaded += len(chunk)
                if time.time() - last_print > 15:
                    mb = downloaded / 1e6
                    rate = (downloaded - have) / 1e6 / (time.time() - t0)
                    print(f"  {name}: {mb:.0f} MB ({rate:.1f} MB/s)")
                    last_print = time.time()
    print(f"{name}: done, {os.path.getsize(path)} bytes")
    return path

for name, fid in FILES.items():
    for attempt in range(5):
        try:
            download_resumable(name, fid)
            break
        except Exception as e:
            print(f"  retry {attempt+1}/5 after error: {e}")
            time.sleep(5)
print("ALL DOWNLOADS DONE")
"""

# ============================== CELL 3 ==============================
CELL_3 = r"""
FEATURE_COLS = [
    "TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
    "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
    "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE",
]
LABEL_COLS = ["BFLARE", "CFLARE", "MFLARE", "XFLARE"]
FNAME_RE = re.compile(r"ar(\d+)_s([0-9T:\-]+)_e([0-9T:\-]+)\.csv$")

def parse_partition(tar_path, partition_idx):
    meta_rows = []
    ts_rows = []
    window_id_counter = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".csv"):
                continue
            parts = member.name.split("/")
            if len(parts) < 3:
                continue
            class_folder = parts[1]
            fname = parts[-1]
            m = FNAME_RE.search(fname)
            if not m:
                continue
            region_id = int(m.group(1))
            window_start, window_end = m.group(2), m.group(3)

            f = tar.extractfile(member)
            if f is None:
                continue
            try:
                df = pd.read_csv(io.BytesIO(f.read()), sep="\t")
            except Exception:
                continue
            if df.empty or not set(FEATURE_COLS).issubset(df.columns):
                continue

            window_id = f"p{partition_idx}_{window_id_counter}"
            window_id_counter += 1
            last = df.iloc[-1]
            meta_rows.append({
                "window_id": window_id,
                "region_id": region_id,
                "partition": partition_idx,
                "class_folder": class_folder,
                "window_start": window_start,
                "window_end": window_end,
                "n_rows": len(df),
                **{f"{c.lower()}_last": last.get(c) for c in LABEL_COLS},
            })
            sub = df[FEATURE_COLS].copy()
            sub.insert(0, "timestep_idx", range(len(sub)))
            sub.insert(0, "window_id", window_id)
            ts_rows.append(sub)

    meta_df = pd.DataFrame(meta_rows)
    ts_df = pd.concat(ts_rows, ignore_index=True) if ts_rows else pd.DataFrame()
    return meta_df, ts_df

all_meta, all_ts = [], []
for name in FILES:
    partition_idx = int(re.search(r"partition(\d+)", name).group(1))
    path = os.path.join(RAW_DIR, name)
    print(f"parsing {name} ...")
    meta_df, ts_df = parse_partition(path, partition_idx)
    print(f"  {len(meta_df)} windows, {len(ts_df)} timestep-rows")
    all_meta.append(meta_df)
    all_ts.append(ts_df)

meta_all = pd.concat(all_meta, ignore_index=True)
ts_all = pd.concat(all_ts, ignore_index=True)

meta_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_meta.parquet")
ts_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_timeseries.parquet")
meta_all.to_parquet(meta_path, index=False)
ts_all.to_parquet(ts_path, index=False)

print(f"TOTAL windows: {len(meta_all)}")
print(f"TOTAL regions: {meta_all['region_id'].nunique()}")
print(f"M-class positive windows: {int(meta_all['mflare_last'].sum())}")
print(f"Wrote {meta_path} ({os.path.getsize(meta_path)/1e6:.1f} MB)")
print(f"Wrote {ts_path} ({os.path.getsize(ts_path)/1e6:.1f} MB)")
print("PHASE 1 KAGGLE PARSE: DONE")
"""
