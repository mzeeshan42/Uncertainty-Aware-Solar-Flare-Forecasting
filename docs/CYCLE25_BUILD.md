# Self-built Cycle 25 evaluation set — method (for the Methodology chapter)

SWAN-SF (Cycle 24) only covers data through Dec 2018, so Phase 1 requires a separate,
self-built set from Solar Cycle 25 to test cross-cycle generalization. There is no
published "SWAN-SF for Cycle 25" to reproduce, so this is a from-scratch construction,
documented here in full per the project's "flag any approximated method" rule.

## Data sources (confirmed reachable and correctly formatted before coding, 2026-12-11)

- **SHARP features**: `drms` query against JSOC series `hmi.sharp_cea_720s`, same 24
  physical feature columns as SWAN-SF (see `docs/SWAN_SF_FORMAT.md`), same 12-minute
  cadence. Verified against a real 2020-01-01 sample before use.
- **Flare catalog**: `sunpy` Fido/HEK query filtered to `a.hek.FRM.Name == "SWPC"`, i.e.
  NOAA SWPC's own flare event reports as republished through the Heliophysics Events
  Knowledgebase. Verified against two known real events: the 2017-09-06 X9.3 flare
  (AR 12673) and the May 2024 superstorm (AR 13664, X5.8 and X1.5 flares) — both came
  back with the correct class and AR number.
- The classic NCEI yearly `goes-xrs-report_*.txt` archive was checked and found dead past
  2017 (file listing stops at "2017-ytd"). `ftp.swpc.noaa.gov` (the other classic source)
  is unreachable from this machine. HEK is the only verified-working source for recent
  flare events here, which is why it's used instead of the archive format SWAN-SF's own
  authors may have used originally.

## Design choices (not dictated by any paper — ours, and why)

| Choice | Value | Why |
|---|---|---|
| Time range | 2022-01-01 to 2024-12-31 (3 years) | Skips the 2019–2021 solar minimum (little flare activity, would mostly add trivially-negative windows) and keeps the SHARP pull volume tractable. Not the full Cycle 25 to date. |
| Window length | 60 rows @ 12min = 12h | Matches SWAN-SF exactly, for comparability. |
| SHARP pull chunk size | 7-day chunks (not monthly) | JSOC's `jsoc_info` rejects an all-HARPs keyword query past a certain result size with `status=6` ("request too large", empty error message). Measured directly: 21 days / 22,951 rows succeeds, 25 days fails. 7-day chunks (~3,700-4,000 rows each) stay well under that threshold. |
| Window spacing | Non-overlapping (step = 60 rows) | This is an evaluation-only set (plan trains on Cycle 24 only); non-overlapping windows avoid redundant near-duplicate windows inflating the eval set, unlike SWAN-SF's own denser sliding windows used for training. |
| Gap handling | A window is kept only if all 60 rows are exactly 12 minutes apart; anything else is dropped (not interpolated) | Avoids silently manufacturing feature values across data gaps (missing SHARP records, instrument gaps, etc.). |
| NOAA_AR == 0 rows | Dropped | SHARP regions not yet assigned a NOAA active-region number can't be matched to the flare catalog by AR number. Standard limitation, not an oversight. |
| Label convention | `{B,C,M,X}FLARE_last` = 1 if a flare of at least that class occurs in the 24h after the window's last timestamp | Identical convention to the real SWAN-SF label columns (confirmed in `docs/SWAN_SF_FORMAT.md`), so Cycle 24 and Cycle 25 labels are directly comparable. |

## Region IDs

`region_id` = NOAA active-region number, consistent with Cycle 24's `region_id`, so the
project's region-safe splitting code (`src/sfx2/data.py`) applies unchanged. Since Cycle
25 is evaluation-only, no train/val split is needed within it — the whole set is held out.

## Output schema

Same two-parquet schema as Cycle 24 (`src/sfx2/data.py` loader will treat both
identically): `swan_sf_cycle25_windows_meta.parquet` (window_id, region_id, partition=
"cycle25", window_start/end, n_rows, `{b,c,m,x}flare_last`) and
`swan_sf_cycle25_windows_timeseries.parquet` (window_id, timestep_idx, 24 feature
columns).
