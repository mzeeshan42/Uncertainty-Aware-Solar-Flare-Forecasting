"""Builds .kaggle_push_cycle25/cycle25-build-batch.ipynb from
scripts/kaggle_05_build_cycle25_batch.py's CELL_1..CELL_3, for unattended batch
execution via `kaggle kernels push` (needs internet: JSOC + HEK queries).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUSH_DIR = ROOT / ".kaggle_push_cycle25"
PUSH_DIR.mkdir(exist_ok=True)

spec = importlib.util.spec_from_file_location("kaggle_05", ROOT / "scripts" / "kaggle_05_build_cycle25_batch.py")
cells = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cells)

all_cells = [cells.CELL_1, cells.CELL_2, cells.CELL_3]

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

out_path = PUSH_DIR / "cycle25-build-batch.ipynb"
out_path.write_text(json.dumps(notebook, indent=1))
print(f"built notebook with {len(all_cells)} cells -> {out_path}")

metadata = {
    "id": "hamzaibrahim44/cycle25-build-batch",
    "title": "cycle25-build-batch",
    "code_file": "cycle25-build-batch.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": [],
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
}
(PUSH_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))
print("wrote kernel-metadata.json")
