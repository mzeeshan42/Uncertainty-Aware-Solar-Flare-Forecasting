"""Builds .kaggle_push_phase3/phase3-transformer-batch.ipynb from
scripts/kaggle_04_phase3_transformer.py's CELL_1..CELL_4, patched to read Cycle24 data
from the Kaggle Dataset (/kaggle/input/swan-sf-cycle24-windows/) instead of
/kaggle/working/out/, for unattended batch execution via `kaggle kernels push`.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUSH_DIR = ROOT / ".kaggle_push_phase3"
PUSH_DIR.mkdir(exist_ok=True)

spec = importlib.util.spec_from_file_location("kaggle_04", ROOT / "scripts" / "kaggle_04_phase3_transformer.py")
cells = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cells)

cell1 = cells.CELL_1.replace(
    'OUT_DIR = "/kaggle/working/out"\n',
    'OUT_DIR = "/kaggle/working/out"\n'
    'IN_DIR = "/kaggle/input/swan-sf-cycle24-windows"\n'
    "import os as _os\n"
    "_os.makedirs(OUT_DIR, exist_ok=True)\n",
).replace(
    'meta_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_meta.parquet")\n'
    'ts_path = os.path.join(OUT_DIR, "swan_sf_cycle24_windows_timeseries.parquet")\n',
    'meta_path = os.path.join(IN_DIR, "swan_sf_cycle24_windows_meta.parquet")\n'
    'ts_path = os.path.join(IN_DIR, "swan_sf_cycle24_windows_timeseries.parquet")\n',
)

all_cells = [cell1, cells.CELL_2, cells.CELL_3, cells.CELL_4]

notebook = {
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True),
        }
        for src in all_cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = PUSH_DIR / "phase3-transformer-batch.ipynb"
out_path.write_text(json.dumps(notebook, indent=1))
print(f"built notebook with {len(all_cells)} cells -> {out_path}")
print("--- cell1 preview (first 15 lines) ---")
print("\n".join(cell1.splitlines()[:15]))
