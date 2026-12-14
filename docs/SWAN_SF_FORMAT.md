# SWAN-SF real file format (confirmed, not guessed)

Confirmed on 2026-12-11 by downloading `addenda.tar.gz` in full (34MB) and the first 15MB
of `partition1_instances.tar.gz` from Harvard Dataverse (doi:10.7910/DVN/EBCFKM) and
inspecting the actual files -- not from memory of the paper.

## Dataverse file IDs (for `https://dataverse.harvard.edu/api/access/datafile/<id>`)

| File | id | size |
|---|---|---|
| addenda.tar.gz | 3642452 | 34 MB (supplementary flare-catalog cross-matches; not needed for the windows) |
| partition1_instances.tar.gz | 3642446 | 1.27 GB |
| partition2_instances.tar.gz | 3642449 | 1.51 GB |
| partition3_instances.tar.gz | 3642433 | 0.74 GB |
| partition4_instances.tar.gz | 3642451 | 0.89 GB |
| partition5_instances.tar.gz | 3642450 | 1.30 GB |
| SWAN.tar.gz | 3642432 | 0.74 GB (not used -- see note below) |

Measured download speed from the project laptop: ~0.34 MB/s sustained (confirmed twice) =
~4-5 hours for the 5 partitions. This is why Phase 1's data pull moved to Kaggle.

## Archive layout

```
partition1/
  NF/
    FQ_ar610_s2011-05-25T13:48:00_e2011-05-26T01:36:00.csv
    C5.1@1384:Secondary_ar401_s2011-03-05T23:36:00_e2011-03-06T11:24:00.csv
    ...
  (other class folders, not yet confirmed by name -- expect B/C/M/X-class folders
   alongside NF; the parser keys off the per-row BFLARE/CFLARE/MFLARE/XFLARE columns,
   not the folder name, so this doesn't matter for correctness)
```

Filename pattern: `<context>_ar<NOAA_AR_NUMBER>_s<ISO start>_e<ISO end>.csv`. `<context>`
is either `FQ` (flare-quiet) or `<CLASS><magnitude>@<id>:<Primary|Secondary>` for a window
near a cataloged flare. `ar<N>` is the NOAA active-region number -- this is the project's
**region_id** for active-region-safe splitting.

## CSV content (tab-separated, one file = one 12h window)

- 61 lines: 1 header + **60 rows at 12-minute cadence = 12 hours**, confirming the
  "12h-observation" convention from the literature review.
- 55 columns. The **24 physical SHARP/magnetic feature columns** (this project's feature
  set, matching Bobra & Couvidat 2015 / Liu et al. 2019's SHARP parameter list):
  `TOTUSJH, TOTBSQ, TOTPOT, TOTUSJZ, ABSNJZH, SAVNCPP, USFLUX, TOTFZ, MEANPOT, EPSZ,
  MEANSHR, SHRGT45, MEANGAM, MEANGBT, MEANGBZ, MEANGBH, MEANJZH, TOTFY, MEANJZD, MEANALP,
  TOTFX, EPSY, EPSX, R_VALUE`.
- Positional/quality columns (not used as model features): `CRVAL1, CRLN_OBS, CRLT_OBS,
  CRVAL2, HC_ANGLE, SPEI, LAT_MIN, LON_MIN, LAT_MAX, LON_MAX, QUALITY, XR_MAX, XR_QUAL,
  IS_TMFI`.
- Label columns, one pair per flare class: `BFLARE, BFLARE_LABEL, CFLARE, CFLARE_LABEL,
  MFLARE, MFLARE_LABEL, XFLARE, XFLARE_LABEL` and `..._LOC` variants. `BFLARE`/`CFLARE`/
  `MFLARE`/`XFLARE` are the authoritative 0/1 flags per row for "a flare of at least this
  class occurs in the forecast window following this timestamp" -- this is the **24h
  prediction window** the literature review describes. The main task (matching the
  project plan's M/24) uses `MFLARE` from the **last row** of each window as the label,
  per the same "label is that of the last row" convention used elsewhere in this field.

## Note on SWAN.tar.gz and addenda.tar.gz

Not downloaded/parsed: `SWAN.tar.gz` (734 MB) appears to be a separate bundle (possibly a
reduced/normalized release) and `addenda.tar.gz` is supplementary flare-catalog
cross-matching data, not per-window instances. The five `partitionN_instances.tar.gz`
files are the ones used for cross-validation folds in the published SWAN-SF literature
(Ahmadzadeh et al. 2021) and are what the Kaggle download/parse notebook pulls. Flagged
here as a deliberate scope choice, not an oversight.
