"""Phase 0: smoke-test the PDF build pipeline (src/sfx2/report_pdf.py, reportlab-based,
styled to match the literature review PDF) against dummy content, so we know the real
Phase 5 report build won't fail structurally. Output goes to results/, not paper/, so
it's never mistaken for the real chapters.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sfx2.report_pdf import build_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase0_dummy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DUMMY_CHAPTER = (
    "## 1. Methodology (dummy)\n\n"
    "This is placeholder text to check that headings, paragraphs and tables render "
    "correctly, with **bold** and *italic* markup.\n\n"
    "### 1.1 A subsection\n\n"
    "| Model | AP | Brier |\n"
    "|---|---|---|\n"
    "| lstm_baseline | 0.42 | 0.13 |\n"
    "| tiny_transformer | 0.41 | 0.14 |\n\n"
    "*Table 1. Dummy numbers, not a real result.*\n\n"
    "## 2. Results (dummy)\n\n"
    + ("Filler paragraph to push onto a second page so the footer page count is checked. " * 40)
)


def main():
    out_path = build_pdf(
        OUT_DIR / "pdf_style_smoke_test.pdf",
        title="Phase 0 PDF Pipeline Smoke Test",
        byline="Dec 11, 2026 · dummy content, not a real result",
        chapter_texts=[DUMMY_CHAPTER],
    )
    print(f"Wrote {out_path}")
    print("PHASE 0 PDF PIPELINE: OK")


if __name__ == "__main__":
    main()
