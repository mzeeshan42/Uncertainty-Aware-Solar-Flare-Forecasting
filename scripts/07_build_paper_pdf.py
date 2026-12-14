"""Builds the final PDF from the chapter markdown files in paper/ (methodology.md,
results.md, discussion.md), styled to match the literature review PDF.

Usage:
    python scripts/07_build_paper_pdf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2.report_pdf import build_pdf  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1] / "paper"

TITLE = "Uncertainty-Aware Solar Flare Forecasting from Multivariate Time Series"
BYLINE = "Methodology, Results and Discussion"

CHAPTER_FILES = [
    PAPER_DIR / "abstract.md",
    PAPER_DIR / "introduction.md",
    PAPER_DIR / "methodology.md",
    PAPER_DIR / "results.md",
    PAPER_DIR / "discussion.md",
    PAPER_DIR / "references.md",
]


def main():
    chapter_texts = []
    for path in CHAPTER_FILES:
        if not path.exists():
            print(f"  (skipping missing {path.name})")
            continue
        chapter_texts.append(path.read_text(encoding="utf-8"))

    out_name = sys.argv[1] if len(sys.argv) > 1 else "Uncertainty_Aware_Solar_Flare_Forecasting_Paper.pdf"
    out_path = build_pdf(
        PAPER_DIR / out_name,
        title=TITLE,
        byline=BYLINE,
        chapter_texts=chapter_texts,
        base_dir=PAPER_DIR,
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
