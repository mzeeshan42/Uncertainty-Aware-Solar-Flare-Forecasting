# Gemini Session Log (`gemini.md`)

**Started:** 2026-12-12 (picking up from `HANDOFF.md` mid-Phase-4).  
This file records every action, decision, and bug fix taken in this session so any future agent can pick up cleanly without re-deriving anything.

---

## 1. Decisions & Findings So Far

1. **17-feature reduction (24 → 17 SHARP keywords), applied consistently:**
   - Per `HANDOFF.md` §5, JSOC/DRMS returns `"Invalid KeyLink"` for 7 SHARP keywords (`TOTBSQ, TOTFZ, EPSZ, TOTFY, TOTFX, EPSY, EPSX`) in `hmi.sharp_cea_720s`.
   - Kept the 17 clean SHARP features:
     `TOTUSJH, TOTPOT, TOTUSJZ, ABSNJZH, SAVNCPP, USFLUX, MEANPOT, MEANSHR, SHRGT45, MEANGAM, MEANGBT, MEANGBZ, MEANGBH, MEANJZH, MEANJZD, MEANALP, R_VALUE`.
   - Updated `FEATURE_COLS` in:
     - `scripts/kaggle_05_build_cycle25_batch.py` (also removed the 7 broken keys from `KEYS` in the DRMS query and added `pd.to_numeric(..., errors="coerce")` before `dropna(subset=FEATURE_COLS)`).
     - `scripts/kaggle_04_phase3_transformer.py`
     - `scripts/kaggle_06_phase4_cross_cycle.py`
     - `scripts/03_phase3_transformer_calibration_conformal.py`
     - `tests/test_phase3_cells.py`
     - `tests/test_phase4_cells.py`
   - **Phase 2 (`02_phase2_lstm_baseline.py`, mean TSS = 0.664) left as-is on 24 features:** Cycle 24's pre-built SWAN-SF parquet has clean `float64` values for all 24 features. Per `HANDOFF.md` §5 and Rule 3, we keep Phase 2's logged 24-feature result and will explicitly flag the 24-vs-17 feature difference in `docs/PHASE3_TRANSFORMER.md`, `docs/EXPERIMENT_LOG.md`, and the Phase 5 paper.

2. **Caught and fixed a second real bug in `scripts/kaggle_05_build_cycle25_batch.py` (`CELL_3`):**
   - Inspecting `C:\Users\HP\Downloads\kaggle_cycle25_dataset\swan_sf_cycle25_windows_meta.parquet` revealed 5,280 NaNs in `mflare_last` (out of 10,447 windows) and 5,167 NaNs in `MFLARE`.
   - Root cause: `LABEL_COLS` in `CELL_3` was `["BFLARE", "CFLARE", "MFLARE", "XFLARE"]`, so `label_window()` returned uppercase keys when `evs is None` (flare-free active regions) vs. lowercase `bflare_last`/`cflare_last`/`mflare_last`/`xflare_last` when `evs is not None`. That would have crashed Phase 4's `meta_all["mflare_last"].astype(int)`.
   - Fix: changed `LABEL_COLS` in `kaggle_05_build_cycle25_batch.py` to `["bflare_last", "cflare_last", "mflare_last", "xflare_last"]` and added assertions in `CELL_3` that neither `meta_c25[LABEL_COLS]` nor `ts_c25[FEATURE_COLS]` contain any NaNs.
   - Added a direct `exec()` dry-run of `kaggle_05_build_cycle25_batch.py` `CELL_3` into `tests/test_cycle25_window_logic.py` (which includes a flare-free AR) to verify this fix.

3. **Dry-run validation (all passed before pushing to Kaggle):**
   - `tests/test_cycle25_window_logic.py` — passed (including `kaggle_05_build_cycle25_batch.py` `CELL_3` `exec()`).
   - `tests/test_phase3_cells.py` — passed (`X.shape = (2100, 60, 17)`).
   - `tests/test_phase4_cells.py` — passed (`X24.shape[1:] = (60, 17)`, `X25.shape[1:] = (60, 17)`).

4. **Concurrent Kaggle runs launched:**
   - Rebuilt `.kaggle_push_cycle25/cycle25-build-batch.ipynb`, `.kaggle_push_phase3/phase3-transformer-batch.ipynb`, and `.kaggle_push_phase4/phase4-cross-cycle-batch.ipynb`.
   - Pushed `hamzaibrahim44/cycle25-build-batch` (v2, CPU + internet, ~100 min) and `hamzaibrahim44/phase3-transformer-batch` (v5, T4 GPU, ~19 min). Both confirmed `RUNNING`.
   - `phase4-cross-cycle-batch` will be pushed only after `cycle25-build-batch` v2 finishes and `hamzaibrahim44/swan-sf-cycle25-windows` is updated to a new dataset version.

5. **Phase 5 PDF builder upgraded (`src/sfx2/report_pdf.py`):**
   - Inspected `C:\Users\HP\Downloads\Literature Review Uncertainty-Aware Probabilistic Solar Flare Forecasting from M.pdf` with `pdfplumber`:
     - US Letter (`612 x 792 pt`), text margin `54pt`, header/footer edge `45pt`.
     - Title `24.0pt` serif, H1 `16.5pt` serif, H2 `13.5pt` serif, Body `12.0pt` sans (`18.0pt` leading), Byline `9.0pt` sans, Header/Footer `6.0pt` `DejaVuSans`.
     - Table borders: warm gray `#e8e5dc`, header fill `#f7f6f2`.
   - **Font approximation (Rule 3):** `AnthropicSerifPrint-Regular` and `AnthropicSansPrint-Regular` are proprietary and unavailable to ReportLab, so `src/sfx2/report_pdf.py` substitutes `DejaVuSerif` and `DejaVuSans` (bundled with matplotlib; `DejaVuSans` also matches the reference PDF's footer font) at the exact same point sizes, margins, and line-spacing ratios.
   - Added `![caption](path)` image embedding, XML escaping, proportional table column widths, and smoke-tested via `scripts/00_test_pdf_pipeline.py` (`PHASE 0 PDF PIPELINE: OK`).

---

## 2. Progress Log (Updated)

1. **Phase 3 (17-feature, `phase3-transformer-batch` v5) COMPLETE:**
   - Pulled `.kaggle_push_phase3/output4/out/phase3_transformer_cv_results.json`.
   - **Mean pooled TSS across 5 seeds:** **0.517 (std 0.075)** (per-seed range 0.429–0.645).
   - **Mean pooled HSS:** **0.0033**; **Mean pooled calibrated BSS:** **-0.018 (std 0.016)**.
   - **Mean `coverage_flare`:** **0.0** (global) → **0.937 (std 0.041)** (Mondrian).
   - Logged in `docs/EXPERIMENT_LOG.md` and `docs/PHASE3_TRANSFORMER.md` (keeping 24-feature v4 labeled as superseded).

2. **Cycle 25 (`cycle25-build-batch` v2) COMPLETE & Uploaded:**
   - Pulled `.kaggle_push_cycle25/output2/out/`: **10,547 windows**, **684 regions**, **407 M-positive**, **51 X-positive**, **0 NaNs** in all label/feature columns, all 17 features `float64`.
   - Copied to `C:\Users\HP\Downloads\kaggle_cycle25_dataset\` and uploaded new version of `hamzaibrahim44/swan-sf-cycle25-windows`.

3. **Phase 4 (`phase4-cross-cycle-batch` v5) COMPLETE:**
   - Pulled `.kaggle_push_phase4/output_v5/out/phase4_cross_cycle_results.json`.
   - **Mean TSS across 5 seeds:** **0.491 (std 0.041)** (per-seed range 0.444–0.558).
   - **Mean HSS:** **0.176**; **Mean calibrated BSS:** **-0.031 (std 0.003)**.
   - **Mean `coverage_flare`:** **0.0** (global) → **0.904 (std 0.044)** (Mondrian, `mean_set_size = 1.295`).
   - Logged in `docs/EXPERIMENT_LOG.md` and `docs/PHASE4_CROSS_CYCLE.md`.

4. **Remaining (Phase 5):**
   - Generate real matplotlib figures from the logged JSONs, write `paper/methodology.md`, `paper/results.md`, `paper/discussion.md`, and build the final PDF via `scripts/07_build_paper_pdf.py`.
