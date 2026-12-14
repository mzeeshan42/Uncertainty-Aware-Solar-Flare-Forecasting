# Handoff: Uncertainty-Aware Solar Flare Forecasting — Q1 Journal Paper

**Written:** 2026-12-12. This project is being handed off from Claude to Gemini
mid-Phase-4. Everything below is what Gemini needs to pick this up without
re-deriving it. Read this whole file before touching anything.

---

## 0. The non-negotiable rules (apply to every phase, forever)

These were set by the user at the start and have not been relaxed except where
explicitly noted:

1. **No fabricated results.** Every number that goes into `docs/EXPERIMENT_LOG.md`,
   any `docs/PHASE*.md` file, or the final paper MUST come from an actual run with
   visible logs. If you didn't run it and see the output, it doesn't go in.
2. **If the novel model underperforms the baseline, say so plainly.** The user
   explicitly rejected "optimize for positive results" as a goal. Novelty is the
   goal; honest reporting either way is required. Do not iterate/tune until a
   number looks good — that is explicitly forbidden. See section 4 for how this
   played out with the transformer underperforming the LSTM baseline.
3. **Flag any place a method is approximated rather than exactly reproduced.**
4. **Compute default is CPU on laptop first, Kaggle only when a phase explicitly
   needs GPU or long walltime** — BUT this was overridden by the user mid-project:
   > "Shift 1 into the Kaggle as well. I feel like Kaggle will do earlier than my
   > laptop. So go ahead and push everything over there now."
   So in practice: **everything now runs on Kaggle via the CLI**, including things
   that could run on CPU. See section 2 for the full Kaggle workflow.
5. **Originally: "stop and check in with the user after each phase."** This was
   explicitly relaxed:
   > "notebook54623214c9 Kaggle is now connected via CLI go ahead and run on this
   > project on it and ur now allowed to pass thrrough all the phases and do it
   > all end to end"
   So Phases 3–5 can run autonomously without stopping for confirmation after
   each one — but **every real result still needs honest logging**, per rule 1.
   Still pause and tell the user about anything that looks like a genuine
   methodological problem (see section 4 for two examples of this happening and
   being handled correctly) rather than quietly working around it.
6. **Always log elapsed time + ETA in any long-running script/notebook cell.**
   This is a standing, saved user preference (memory file
   `feedback_log_time_remaining.md` in Claude's memory system — Gemini won't have
   access to that memory file, so it's restated here). Every loop over
   folds/seeds/weeks in every Kaggle cell in this project prints something like:
   ```
   [progress] fold-seed {done}/{total} done, elapsed {elapsed/60:.1f}m, est. remaining ~{remaining/60:.1f}m
   ```
   Keep doing this for every new long-running cell you write.
7. **Phase 5's PDF must match the literature review PDF's format and font**, and
   must include **real graphs and properly formatted tables**, not just text. See
   section 6 for the exact measurements.

---

## 1. Project structure and phase status

Working directory: `D:\W\os2.2` (not a git repo — plain folder).

| Phase | What | Status |
|---|---|---|
| 0 | Dummy pipeline on synthetic data (sanity check only) | ✅ Done |
| 1 | Real data: SWAN-SF Cycle 24 (download) + self-built Cycle 25 (SHARP+flare pull) | ✅ Done, but **Cycle 25's data has a bug being fixed right now** — see section 5 |
| 2 | LSTM baseline on real Cycle 24, 5-fold CV | ✅ Done. Real result: **mean TSS = 0.664 (std 0.099)** |
| 3 | Transformer + BSS-Platt calibration + conformal prediction (global AND Mondrian), multi-seed | ✅ Done for the 24-feature version. **Will likely need a re-run at 17 features** — see section 5, this is the immediate next thing to decide/do |
| 4 | Cross-cycle evaluation: train on Cycle 24, evaluate on the whole external Cycle 25 | 🔶 **IN PROGRESS, BLOCKED** on a real data bug just found — see section 5. This is where you are picking up. |
| 5 | Write paper chapters + build final PDF matching lit-review format, with real graphs/tables | ⏳ Not started. Scoped (fonts/sizes known, section 6) but no chapter text or PDF-generation code written yet beyond a Phase-0 smoke-test skeleton (`scripts/07_build_paper_pdf.py` + `src/sfx2/report_pdf.py`, both currently very basic/dummy). |

Key directories:
- `src/sfx2/` — shared library: `data.py` (splits/loading), `models.py` (LSTM +
  TinyFlareTransformer), `train.py`, `calibration.py` (BSS-Platt), `conformal.py`
  (global split conformal + Mondrian), `metrics.py`, `report_pdf.py` (Phase 5
  skeleton).
- `scripts/` — numbered local scripts (`00_`, `02_`, `03_`) AND their
  self-contained Kaggle-cell mirrors (`kaggle_01_` through `kaggle_06_`), plus
  `build_kaggle_*_batch_notebook.py` builder scripts that turn the `kaggle_NN_*.py`
  cell strings into actual `.ipynb` files for pushing.
- `tests/` — dry-run validators (`test_phase2_lstm_cells.py`,
  `test_phase3_cells.py`, `test_phase4_cells.py`) that `exec()` the Kaggle cells
  against **fabricated** data shaped like the real parquet files, to catch bugs
  *before* spending real Kaggle GPU time. Always do this before pushing a new or
  changed kernel.
- `docs/` — `EXPERIMENT_LOG.md` (the ground truth ledger — every real run gets a
  row, no exceptions), `PHASE2_LSTM_BASELINE.md`, `PHASE3_TRANSFORMER.md`,
  `CYCLE25_BUILD.md`, `research_gap.md`, `SWAN_SF_FORMAT.md`,
  `literature_review_source_text.txt`.
- `.kaggle_push_phase3/`, `.kaggle_push_phase4/`, `.kaggle_push_cycle25/` — the
  push directories (notebook + `kernel-metadata.json` + pulled `output*/` folders)
  for each Kaggle kernel. Each `output*` subfolder is a pulled run's log + result
  JSON — kept for traceability, not cleaned up.
- `paper/` — currently just `style.css`; will hold chapter markdown
  (`methodology.md`, `results.md`, `discussion.md`) for Phase 5.

**Read `docs/EXPERIMENT_LOG.md` first, in full, before doing anything else.** It
is the single source of truth for every real number produced so far, with the
log file path for each one.

---

## 2. The Kaggle CLI workflow (how we actually run things)

Everything heavy runs on Kaggle via the `kaggle` CLI, authenticated via
`~/.kaggle/credentials.json`. Binary at `D:\W\os2.2\.venv\Scripts\kaggle.exe`.
Account: `hamzaibrahim44`.

### Kaggle Datasets (data, uploaded once, read-only from kernels)
- `hamzaibrahim44/swan-sf-cycle24-windows` — real SWAN-SF Cycle 24, 3.8GB
  (`swan_sf_cycle24_windows_meta.parquet` + `swan_sf_cycle24_windows_timeseries.parquet`).
- `hamzaibrahim44/swan-sf-cycle25-windows` — self-built Cycle 25, ~55MB. **This
  dataset currently has a data-quality bug and needs to be rebuilt and
  re-uploaded — see section 5.**

### The standard pattern for any new piece of Kaggle compute
This pattern was used for Phase 2, Phase 3, the Cycle 25 data build, and Phase 4.
Keep using it:

1. Write a self-contained Kaggle-cell script at `scripts/kaggle_NN_description.py`
   as a module with top-level string constants `CELL_1`, `CELL_2`, ..., each a
   triple-quoted Python string containing exactly what one notebook cell should
   run. Each cell must be fully self-contained (its own imports) because cells
   run as separate notebook cells via papermill.
2. Write (or reuse) a `scripts/build_kaggle_NN_batch_notebook.py` that does
   `importlib.util.spec_from_file_location` on the cell script, pulls out
   `CELL_1..CELL_N`, and writes a `.ipynb` + `kernel-metadata.json` into a
   `.kaggle_push_NN/` directory. Copy an existing one of these builder scripts
   (e.g. `build_kaggle_phase4_batch_notebook.py`) rather than writing from
   scratch — they're all nearly identical.
3. `kernel-metadata.json` fields that matter: `dataset_sources` (list of
   `"owner/slug"` strings), `enable_gpu` (true for training, false for pure
   data-pull/CPU jobs), `enable_internet` (true only for jobs that need to hit
   JSOC/HEK, false otherwise — internet and GPU can't both be relied on
   simultaneously in all cases, check current Kaggle behavior if a job needs
   both).
4. **Before pushing to Kaggle, dry-run validate** by writing/updating a
   `tests/test_phaseN_cells.py` that builds small fabricated parquet files shaped
   like the real ones, then `exec(compile(cells.CELL_k, ...), ns)`'s each cell in
   order against them, asserting the expected result keys exist and are in
   sane ranges. Run it locally (`.venv/Scripts/python.exe tests/test_phaseN_cells.py`)
   and confirm it passes before spending real Kaggle time. This has caught real
   bugs before they wasted GPU quota — keep doing it.
5. Push: `cd D:\W\os2.2 && .venv/Scripts/kaggle.exe kernels push -p .kaggle_push_NN`
6. Poll: `.venv/Scripts/kaggle.exe kernels status hamzaibrahim44/<kernel-name>`
   — statuses seen: `QUEUED`, `RUNNING`, `COMPLETE`, `ERROR`. Queued time is
   variable (seen anywhere from under a minute to 10+ minutes depending on
   Kaggle's shared GPU pool — this is not something to worry about or try to fix,
   just keep polling patiently; a transient
   `HTTPSConnectionPool(... Failed to resolve 'api.kaggle.com')` DNS error is
   also just transient, retry once).
7. Pull output once `COMPLETE` or `ERROR`:
   `.venv/Scripts/kaggle.exe kernels output hamzaibrahim44/<kernel-name> -p <some-output-dir>`
   This downloads the `.log` file (JSON array of stream events — grep it for
   `"DEBUG"`, `"Error"`, `"progress]"`, or whatever you need) plus any result
   JSON the notebook wrote to `/kaggle/working/out/`.
8. On `ERROR`, pull the log and actually read the traceback before changing
   anything — see section 5 for a live example of this process finding a real,
   non-obvious bug.
9. Update `docs/EXPERIMENT_LOG.md` with a new row for every real run (success or
   instructive failure), and the relevant `docs/PHASEN_*.md` with the narrative.

### Two subtle, non-obvious Kaggle/CLI quirks discovered this project (don't
### rediscover these the hard way)

**(a) Windows path bug in `kaggle datasets create`'s resumable-upload
bookkeeping.** On Windows, `kaggle datasets create -p <dir>` can fail with:
```
[Errno 2] No such file or directory: 'C:\Users\<user>\AppData\Local\Temp\.kaggle-uploads\C_\Users\<user>\Downloads\<dir>_<file>.parquet.json'
```
Root cause: the CLI's resumable-upload tracking writes a JSON file into a path
that mirrors the source path (with `C:` replaced by `C_`), but never pre-creates
that directory. **Fix:** before running `kaggle datasets create`, run
(adjust the path to match whatever source directory you're uploading from):
```powershell
mkdir -p "/c/Users/<user>/AppData/Local/Temp/.kaggle-uploads/C_/Users/<user>/Downloads"
```
(from Git Bash) or the PowerShell equivalent, then retry. Once this directory
exists it stays fixed for future uploads from the same source path.

**(b) When a kernel's `kernel-metadata.json` lists two or more
`dataset_sources` from the SAME Kaggle account, the mount path is NOT the usual
`/kaggle/input/<slug>/`.** It is instead:
```
/kaggle/input/datasets/<owner>/<slug>/
```
(An extra `datasets/<owner>/` level is inserted.) This is NOT documented
anywhere obvious and was only found by adding a debug `os.listdir` walk of
`/kaggle/input` to a kernel and reading the output. A kernel with only ONE
dataset source (like Phase 3's) mounts normally at `/kaggle/input/<slug>/`. **Any
future kernel that attaches 2+ datasets from the same account must use the
`/kaggle/input/datasets/<owner>/<slug>/` form**, or it will fail with a
`FileNotFoundError` that looks like the dataset wasn't attached (it was — the
path is just different). This bit Phase 4's kernel (`phase4-cross-cycle-batch`,
which attaches both the Cycle24 and Cycle25 datasets) and has already been fixed
in `scripts/kaggle_06_phase4_cross_cycle.py`'s `C24_DIR`/`C25_DIR` constants — if
you rebuild that file from scratch for any reason, don't lose this fix.

---

## 3. Data and modeling details you need to know

- **SWAN-SF Cycle 24** (real benchmark dataset, not built by us): 296,630–331,185
  windows (NaN-filtered count varies by which exact filter is applied), ~75 total
  M-class-positive windows after NaN-filtering, 5 CV partitions, 24 SHARP
  keyword features, 60 timesteps/window (12h at 12-min cadence), extreme class
  imbalance (~0.025% positive rate).
- **Self-built Cycle 25** (`docs/CYCLE25_BUILD.md`): 2022-01-01 to 2024-12-31,
  non-overlapping 60-row windows, SHARP via `drms` (JSOC), flare catalog via
  `sunpy`/HEK filtered to `FRM.Name == "SWPC"`, same "at least this class in next
  24h" label convention as Cycle 24. **Cycle 25 is evaluation-only** — train on
  all of Cycle 24, evaluate on the entire Cycle 25 set, no train/val split needed
  within Cycle 25 (per `docs/CYCLE25_BUILD.md`'s original plan, still correct).
  Cycle 25's positive rate is much higher (~3.3%) than Cycle 24's (~0.025%) and
  windows/region is ~7x lower than Cycle 24's — this is a real, documented,
  methodologically-relevant difference (non-overlapping-by-design windowing +
  2022-2024 sits near Cycle 25's solar maximum vs Cycle 24's 2010-2018 span
  including its minimum), not a bug — already logged in `EXPERIMENT_LOG.md`'s
  "Cycle 24 vs Cycle 25 sanity check" note.
- **Region-disjoint (active-region-safe) splitting**
  (`sfx2.data.four_way_split`/`region_safe_four_way_split`, and a
  `region_safe_three_way_split` added for Phase 4): always split by `region_id`,
  never by window, to avoid temporal-coherence leakage between an active
  region's windows.
- **Models:** Phase 2 baseline is a small LSTM (`hidden_size=32, 1 layer`). Phase
  3/4's novel model is `TinyFlareTransformer`. **Final, capacity-matched
  config** (decided once, before seeing results, specifically to match the
  LSTM's parameter budget given only ~75 positive examples total — NOT tuned
  after the fact): `d_model=32, n_heads=2, n_layers=1`, `weight_decay=1e-3` on
  AdamW. Don't change this casually; if you do change it, it has to be a
  pre-registered decision made BEFORE looking at any new result, same as last
  time, to respect rule 2 in section 0.
- **Training:** class-balanced batch sampling (`balanced_sampling=True`,
  sampling with replacement weighted by inverse class frequency), gradient
  clipping (`max_norm=1.0`), early stopping on val loss.
- **Calibration:** `BSSPlattCalibrator` — Platt scaling (`p = sigmoid(a*z+b)`)
  fit via **bounded** L-BFGS-B (`bounds=[(1e-3,50),(-50,50)]`), not unconstrained
  Nelder-Mead — unconstrained fitting had a real degenerate-`qhat=0.0` failure
  mode on small imbalanced cal folds, this was fixed early on.
- **Metric design:** TSS/HSS computed once from raw scores + a val-selected raw
  threshold (calibration is monotonic and doesn't change discrimination).
  Brier/BSS/ECE reported separately for raw vs. calibrated probabilities.
- **Conformal prediction — two variants, both reported, always:**
  - *Global/pooled* split conformal (`sfx2.conformal.calibrate_threshold` /
    `predict_sets`): one `qhat` from all cal-fold nonconformity scores. Under
    Cycle 24's extreme imbalance this has a real, reproducible failure mode:
    `coverage_flare` (coverage restricted to true-flare test cases) collapses to
    **0.0**, because the single pooled `qhat` is dominated by the ~99.97%
    no-flare cal scores. This is a genuine limitation of the method under
    extreme imbalance, not a bug.
  - *Mondrian (label-conditional)* split conformal
    (`sfx2.conformal.calibrate_threshold_mondrian` / `predict_sets_mondrian`,
    Vovk et al. 2005 sec. 4.3) — a separate `qhat` per true class, each from
    that class's own cal-fold scores only. This is the fix: restores
    `coverage_flare` from 0.0 to ~0.77–0.91 depending on the run (see numbers
    below). This is a standard, principled, pre-existing conformal variant from
    the literature — using it is NOT "optimizing for positive results," it's a
    legitimate methodological choice that happens to fix a real problem. Keep
    reporting BOTH global and Mondrian numbers side by side, always — don't drop
    the global/pooled number just because it looks bad.
- **Multi-seed evaluation:** identical code/seed gave materially different real
  results on two separate Kaggle runs (GPU training non-determinism) — the user
  caught this as a real reproducibility red flag. Fix: always run multiple seeds
  (`SEEDS = [0,1,2,3,4]`, 5 seeds) and report mean±std as the headline number,
  never a single run. This is now baked into both the Phase 3 and Phase 4 Kaggle
  cell scripts — keep doing this for any future phase too.

---

## 4. Real results so far (all from `docs/EXPERIMENT_LOG.md` — treat that file
## as authoritative if anything here looks inconsistent with it)

**Phase 2 (LSTM baseline), final:** mean TSS = **0.664** (std 0.099, range
0.518–0.775 across 5 folds). Real, stable, final. `docs/PHASE2_LSTM_BASELINE.md`
has the full narrative including two earlier failed attempts (NaN corruption
from unfiltered real data; pos_weight-alone collapsing to always-predict-negative)
that are worth reading if you need to re-touch Phase 2.

**Phase 3 (transformer), in three real rounds, all kept in the log (not just
the best one):**
- v2 (global conformal only, single seed=0): mean TSS = 0.423 (std 0.256),
  `coverage_flare=0.0` every fold, fold 4 total collapse.
- v3 (Mondrian added, single seed=0): mean TSS = 0.573 (std 0.030) — **note
  this differs from v2's 0.423 under IDENTICAL code and seed**, due to GPU
  non-determinism. Both numbers are logged, not just the "better" one.
  `coverage_flare`: global 0.0 → Mondrian 0.773.
- **v4, FINAL (multi-seed + capacity-matched, the number to actually cite):**
  mean pooled TSS across 5 seeds = **0.564 (std 0.070)**, per-seed range
  0.473–0.658. Mean `coverage_flare` (Mondrian) across folds×seeds = **0.905
  (std 0.066)**.

**The honest bottom line, as already written into `docs/PHASE3_TRANSFORMER.md`:**
the transformer still underperforms the Phase 2 LSTM baseline on TSS (0.564 vs
0.664) even after a fair capacity match and multi-seed averaging. This is
reported plainly, not hidden, per rule 2. **The paper's defensible novel
contribution is the Mondrian conformal fix (coverage_flare 0.0 → 0.905), not a
classification-accuracy win over the baseline.** This framing was explicitly
discussed with the user (they asked "so there is no faida [benefit] if our
model isn't going to be novel and better... what should I do?" and "was it our
topic that couldn't be improved... or was it our experiments") and the agreed
answer was: the topic itself is genuinely hard (extreme imbalance is a hard
constraint on any architecture with only ~75 positive examples), the
transformer-vs-LSTM gap is more likely a capacity/experiment artifact than
proof transformers can't work here, and the UQ/conformal angle is a legitimate,
defensible contribution in its own right. **Keep this framing in Phase 5's
discussion chapter.**

**Two user-raised methodological objections that were correctly fixed (not
hand-waved), as models for how to handle any future one Gemini finds:**
1. *Single-seed non-reproducibility* (user: "a single seed/run per configuration...
   is a reproducibility red flag reviewers would catch") → fixed by implementing
   full multi-seed (5 seeds × 5 folds = 25 runs) with mean±std reported, see v4
   above.
2. *Model underperforms baseline, and the conformal fix is UQ not accuracy*
   (user: "can we fix this one too?") → the response here was deliberately
   measured: make exactly ONE principled, pre-decided change (capacity-matching
   + weight decay) rather than iteratively searching for a better number, to
   avoid violating rule 2. The result (0.564, still below 0.664) was reported
   as-is even though it didn't "fix" the underperformance — because the honest
   answer is that it's a genuinely hard problem, not evidence of a fixable bug.

---

## 5. WHERE YOU ARE PICKING UP — Phase 4, blocked on a real data-quality bug

This is the live, unresolved issue. **Do this first.**

### What Phase 4 is
Train once on all of Cycle 24 (region-disjoint train/val/cal split within
Cycle 24, no held-out Cycle-24 test partition — Cycle 25 IS the test set),
evaluate on the ENTIRE Cycle 25 set. Same model/calibration/conformal recipe as
Phase 3's final v4 design (capacity-matched TinyFlareTransformer, BSS-Platt,
global + Mondrian conformal), same 5-seed multi-seed averaging. This directly
tests cross-cycle generalization — a real concern several papers in the
literature review flag (Sun et al. 2022, Wang et al. 2020, Ahmadzadeh et al.
2021).

Script: `scripts/kaggle_06_phase4_cross_cycle.py` (CELL_1 load both cycles,
CELL_2 helper functions mirrored from Phase 3, CELL_3 train-on-Cycle24/eval-on-
Cycle25 loop across 5 seeds, CELL_4 aggregate + save JSON). Notebook builder:
`scripts/build_kaggle_phase4_batch_notebook.py`. Dry-run test:
`tests/test_phase4_cells.py` — already passing on fabricated data.

Kernel `hamzaibrahim44/phase4-cross-cycle-batch` was pushed 4 times this
session:
- v1: failed, `FileNotFoundError` on the Cycle24 path — this was the first
  hint of the `/kaggle/input/datasets/<owner>/<slug>/` mount-path quirk (section
  2b). Debugged and fixed by adding (then removing) a recursive debug directory
  walk.
- v2, v3: debug-walk versions, used to find the real mount path.
- v4: the real run, with the path fix applied. **Started running (past the
  path bug), but then crashed with a NEW, different, real bug:**
  ```
  ValueError: could not convert string to float: 'Invalid KeyLink'
  ```
  at the line that casts `ts_all[FEATURE_COLS].values...astype(np.float32)` for
  **Cycle 25's** data specifically (Cycle 24 loaded fine).

### Root cause (confirmed, not guessed — this was verified by directly querying
### DRMS live, see below)
Our self-built Cycle 25 pull (`scripts/kaggle_05_build_cycle25_batch.py`,
CELL_2, which calls `drms.Client().query(ds, key=KEYS)` against
`hmi.sharp_cea_720s`) gets back the literal string `"Invalid KeyLink"` instead
of a float for **7 of the 24 feature keywords, for 100% of rows** (confirmed:
all 626,820 timestep-rows across all 10,447 windows). The affected keywords:
**`TOTBSQ, TOTFZ, EPSZ, TOTFY, TOTFX, EPSY, EPSX`**.

This was verified as a genuine JSOC/DRMS server-side issue, not a bug in our
query, by running a fresh, minimal, live test query locally:
```python
import drms
c = drms.Client()
ds = 'hmi.sharp_cea_720s[][2023.01.01_00:00:00_TAI-2023.01.01_02:00:00_TAI]'
c.query(ds, key='T_REC,HARPNUM,NOAA_AR,TOTBSQ,TOTFZ,EPSZ,TOTFY,TOTFX,EPSY,EPSX')
# -> every one of these 7 columns comes back as the literal string "Invalid KeyLink"
c.query(ds, key='T_REC,HARPNUM,NOAA_AR,TOTUSJH,TOTPOT,USFLUX,R_VALUE')
# -> these come back as normal floats, no problem
```
These 7 keywords are apparently defined in `hmi.sharp_cea_720s`'s schema as
linked keywords whose link target is currently broken on JSOC's end — this is
outside our control and is NOT something to "fix" by changing our query.

**Crucially, Cycle 24 (the pre-built SWAN-SF benchmark, NOT built by us) does
NOT have this problem** — confirmed by directly checking
`C:\Users\HP\Downloads\swan_sf_cycle24_windows_timeseries.parquet`: all 24
feature columns are clean `float64`, including these same 7 keywords, with
sane-looking real values (e.g. `TOTBSQ` ranges ~0 to 2.5e11, `EPSZ` ranges
-0.99 to 0.9). **This means Phase 2 and Phase 3's already-reported real results
are NOT affected by this bug** — they only ever trained/evaluated on Cycle 24.
Only Cycle 25 (our own self-built pull, done much more recently than whenever
SWAN-SF's original Cycle 24 was built) has this contamination, presumably
because the JSOC-side link broke at some point between when SWAN-SF's authors
built Cycle 24 and now.

### The fix (already decided, not yet executed — this is the next concrete
### action)
Drop these 7 keywords from `FEATURE_COLS` entirely (24 features → **17**
features), for BOTH cycles, so Phase 3 (within-cycle) and Phase 4 (cross-cycle)
stay directly comparable on the same feature set and same model input
dimension. This is a **forced** decision driven by genuine data availability,
not a tunable choice made to improve a number — it does not violate rule 2.

The 17 features to keep (original 24 minus the 7 broken ones):
```
TOTUSJH, TOTPOT, TOTUSJZ, ABSNJZH, SAVNCPP, USFLUX, MEANPOT, MEANSHR,
SHRGT45, MEANGAM, MEANGBT, MEANGBZ, MEANGBH, MEANJZH, MEANJZD, MEANALP, R_VALUE
```

**Concrete remaining steps for Gemini:**
1. Update `FEATURE_COLS` to the 17-feature list above in ALL of: 
   `scripts/kaggle_05_build_cycle25_batch.py` (drop the 7 keys from the `KEYS`
   DRMS query string too, not just the post-hoc column list — no point even
   requesting known-broken keywords), `scripts/kaggle_04_phase3_transformer.py`,
   `scripts/kaggle_06_phase4_cross_cycle.py`, `scripts/03_phase3_transformer_calibration_conformal.py`
   (local mirror), and check `scripts/02_phase2_lstm_baseline.py`/
   `kaggle_03_phase2_lstm_baseline.py` and `scripts/kaggle_01_download_parse_swan_sf.py`
   too if you want Phase 2 on the same reduced feature set for full consistency
   (Phase 2's existing 0.664 number used 24 features and already finished — it's
   a judgment call whether to leave Phase 2 as-is on 24 features with this noted
   as a difference, or rerun it too; leaving it as-is and noting the difference
   is probably fine since Phase 2 isn't the novel contribution, but flag this
   explicitly in the docs either way, per rule 3).
2. Rebuild Cycle 25's data: rerun `cycle25-build-batch` kernel (dry-run test
   first via a small update to the existing Cycle25 build test if one exists,
   or just push directly since this is a straightforward column-drop — but
   still check the output for sane window/region/positive counts before trusting
   it), pull its output, re-upload as a new version of the
   `hamzaibrahim44/swan-sf-cycle25-windows` Kaggle Dataset (use
   `kaggle datasets version -p <dir> -m "<message>"` to add a new version to an
   EXISTING dataset rather than `datasets create`, which creates a new one).
3. Re-run Phase 3 (`phase3-transformer-batch`) with the 17-feature data for a
   new, final, 17-feature Phase 3 baseline number. **Keep the existing 24-feature
   v4 result in `docs/EXPERIMENT_LOG.md` and `docs/PHASE3_TRANSFORMER.md` labeled
   as superseded/24-feature, don't delete it** — add the new 17-feature number
   alongside it with a clear note of why the feature set changed (the Cycle 25
   JSOC data-availability bug above). This is exactly the same "keep both
   numbers, explain why they differ" discipline used for the v2-vs-v3 TSS
   discrepancy earlier.
4. Re-run Phase 4 (`phase4-cross-cycle-batch`) with the corrected 17-feature
   data for both cycles. Dry-run test first (`tests/test_phase4_cells.py`
   already exists and should still pass once `FEATURE_COLS` is updated in both
   the test and the cell script — update both together).
5. Report the real cross-cycle TSS/HSS/BSS/coverage numbers honestly in
   `docs/PHASE4_CROSS_CYCLE.md` (create this file) and `docs/EXPERIMENT_LOG.md`,
   whatever they show — including if cross-cycle performance drops a lot
   relative to within-cycle, which is a very plausible and completely
   publishable result given the literature's documented concern about exactly
   this. Flag the known positive-rate mismatch between Cycle24 train (~0.025%)
   and Cycle25 test (~3.3%) as a known distributional difference in that
   writeup too (section 3 above), not something to correct for.
6. Only after Phase 4 has a real, logged result, move to Phase 5.

**Files already modified in-flight for this fix, as of handoff:**
`scripts/kaggle_06_phase4_cross_cycle.py` has the `/kaggle/input/datasets/<owner>/<slug>/`
path fix applied (section 2b) but still has the OLD 24-feature `FEATURE_COLS`
— the `FEATURE_COLS` update (step 1 above) has NOT been applied yet anywhere.
`tests/test_phase4_cells.py` passes against fabricated data with the current
24-feature list but will need its fabricated-data generator's column list
updated too once `FEATURE_COLS` changes.

---

## 6. Phase 5 — paper + PDF requirements

Not started yet beyond a Phase-0 smoke-test skeleton. What's required:

- **Content:** chapters as markdown files in `paper/` (`methodology.md`,
  `results.md`, `discussion.md` — `scripts/07_build_paper_pdf.py` already
  expects these three filenames, in that order). Methodology should describe the
  region-disjoint splitting, the 5-fold CV protocol, calibration, both conformal
  variants, the multi-seed design, and the Cycle 24→25 cross-cycle protocol.
  Results should report Phase 2, Phase 3 (both 24-feature superseded and
  17-feature final numbers, clearly labeled), and Phase 4's cross-cycle numbers,
  with **real graphs and properly formatted tables** (explicit user requirement
  — not optional, not placeholder text) — e.g. a bar/box plot of per-fold TSS
  with error bars across seeds, a coverage comparison (global vs Mondrian) bar
  chart, calibration (reliability) curves, a results table with mean±std
  columns. Discussion should use the honest framing from section 4 above (the
  Mondrian conformal fix is the real contribution; the transformer not beating
  the LSTM is reported, explained, not hidden).
- **Format/font — must match the literature review PDF.** The reference
  document is `C:\Users\HP\Downloads\Literature Review Uncertainty-Aware
  Probabilistic Solar Flare Forecasting from M.pdf` (found via filesystem
  search, not in the repo — check it's still there, or ask the user for it
  again if not). It was inspected with `pdfplumber` (already installed in
  `.venv`) and measured as:
  - Page size: 612×792pt (US Letter). Margins: ~45pt.
  - Body text: `AnthropicSansPrint-Regular`, 12.0pt.
  - Headings: `AnthropicSerifPrint-Regular` — 24.0pt (title), 16.5pt (h1), 13.5pt
    (h2).
  - Footer/small text: `DejaVuSans`, 6.0pt.
  - Body line-to-line spacing: ~18pt (i.e. 1.5× the 12pt body font). Paragraph
    gaps: ~25–27pt.
  - **These exact fonts are Anthropic's own proprietary fonts and are NOT
    available to ReportLab.** The plan (not yet implemented) is to substitute a
    standard serif font (e.g. Times-Roman or a bundled TTF serif) for headings
    and a standard sans-serif (e.g. Helvetica) for body text, at the SAME sizes
    and the SAME line-spacing ratios measured above, so the visual rhythm
    matches even though the exact typeface can't. Document this substitution
    explicitly wherever the PDF is built or described (rule 3 — this is an
    approximation, flag it).
  - `src/sfx2/report_pdf.py` already exists with a very basic `build_pdf()` used
    only for Phase 0's dummy smoke test — it will need real work to match the
    above measurements and to support embedding matplotlib figures and
    reportlab `Table`/`TableStyle` objects, neither of which it currently does.

---

## 7. Anything else worth knowing

- This project directory is **not a git repository** — there is no commit
  history to check; `docs/EXPERIMENT_LOG.md` is the only changelog that matters.
- `~/.kaggle/credentials.json` already has valid Kaggle API credentials — don't
  need to set these up again.
- The user prefers plain, non-jargon-heavy explanations of what was done and why
  (a standing preference from their global Claude Code config, likely still
  worth honoring regardless of which assistant is doing the work).
- The user actively monitors progress and has asked for status checks
  frequently ("check", "check on it", "check again in 1 hour") — when a Kaggle
  job is running, it's reasonable to proactively check back periodically rather
  than requiring the user to ask every time, but don't poll so aggressively that
  you waste turns on "still queued" with nothing new to report.
- Two earlier Edit-tool parameter mistakes in this session (using a wrong kwarg
  name, immediately self-corrected) are not worth worrying about — just make
  sure whatever edit tool Gemini uses is used correctly; no lasting effect.

**In one sentence: Phase 4 is blocked on a real, confirmed, server-side JSOC
data bug (7 broken SHARP keywords in our self-built Cycle 25 pull); the fix is
to drop those 7 features (24→17) for both cycles, rebuild Cycle 25's data,
re-run Phase 3 at 17 features for a new comparable baseline, then re-run Phase 4
— all four of those steps are still to be done, in that order, before Phase 5
can start.**
