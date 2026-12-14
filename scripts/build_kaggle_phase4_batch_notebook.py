"""Builds .kaggle_push_phase4/phase4-cross-cycle-batch.ipynb from
scripts/kaggle_06_phase4_cross_cycle.py's CELL_1..CELL_4, for unattended batch execution
via `kaggle kernels push` (reads both the Cycle24 and Cycle25 Kaggle Datasets).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUSH_DIR = ROOT / ".kaggle_push_phase4"
PUSH_DIR.mkdir(exist_ok=True)

spec = importlib.util.spec_from_file_location("kaggle_06", ROOT / "scripts" / "kaggle_06_phase4_cross_cycle.py")
cells = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cells)

all_cells = [cells.CELL_1, cells.CELL_2, cells.CELL_3, cells.CELL_4]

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

out_path = PUSH_DIR / "phase4-cross-cycle-batch.ipynb"
out_path.write_text(json.dumps(notebook, indent=1))
print(f"built notebook with {len(all_cells)} cells -> {out_path}")

metadata = {
    "id": "hamzaibrahim44/phase4-cross-cycle-batch",
    "title": "phase4-cross-cycle-batch",
    "code_file": "phase4-cross-cycle-batch.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": [],
    "dataset_sources": ["hamzaibrahim44/swan-sf-cycle24-windows", "hamzaibrahim44/swan-sf-cycle25-windows"],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
}
(PUSH_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))
print("wrote kernel-metadata.json")
