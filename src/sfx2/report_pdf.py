"""Builds the project's PDF chapters with reportlab (pure Python, no system
dependencies), styled to match the literature review PDF:
- US Letter (612 x 792 pt), margins left/right=54pt (table/header edge ~45pt), top/bottom=50pt
- Title: 24.0pt serif (leading 28.5pt); Byline: 9.0pt sans
- H1 (`##`): 16.5pt serif; H2 (`###`): 13.5pt serif; H3 (`####`): 12.0pt bold serif
- Body: 12.0pt sans, 18.0pt leading (1.5x line-spacing), paragraph gap ~11pt
- Header/Footer: 6.0pt DejaVuSans (running title top-left, "Page X of Y" bottom-right)
- Tables: warm gray (#e8e5dc) 0.75pt borders, #f7f6f2 header fill, proportional widths
- Figures: markdown `![caption](path)` embedded via reportlab Image + caption

Font-approximation note (flagged per project Rule 3): the reference literature-review
PDF uses Anthropic's proprietary `AnthropicSerifPrint-Regular` (headings) and
`AnthropicSansPrint-Regular` (body), which are unavailable to ReportLab. This module
substitutes `DejaVuSerif` (headings) and `DejaVuSans` (body, also matching the
reference PDF's footer font) bundled with matplotlib, preserving exact point sizes,
margins, and line-spacing ratios (falling back to Times-Roman / Helvetica if TTFs are
not found).
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PAGE_W, PAGE_H = LETTER  # 612 x 792 pt
MARGIN_LR = 54.0
MARGIN_TB = 50.0
CONTENT_W = PAGE_W - 2 * MARGIN_LR  # 504 pt


def _register_fonts() -> tuple[str, str, str]:
    """Register DejaVu Serif / Sans / Mono from matplotlib's font dir if available."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    required = {
        "DejaVuSerif": ttf_dir / "DejaVuSerif.ttf",
        "DejaVuSerif-Bold": ttf_dir / "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic": ttf_dir / "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic": ttf_dir / "DejaVuSerif-BoldItalic.ttf",
        "DejaVuSans": ttf_dir / "DejaVuSans.ttf",
        "DejaVuSans-Bold": ttf_dir / "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique": ttf_dir / "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique": ttf_dir / "DejaVuSans-BoldOblique.ttf",
        "DejaVuSansMono": ttf_dir / "DejaVuSansMono.ttf",
    }
    if all(p.exists() for p in required.values()):
        for name, path in required.items():
            pdfmetrics.registerFont(TTFont(name, str(path)))
        registerFontFamily(
            "DejaVuSerif",
            normal="DejaVuSerif",
            bold="DejaVuSerif",
            italic="DejaVuSerif-Italic",
            boldItalic="DejaVuSerif-Italic",
        )
        registerFontFamily(
            "DejaVuSans",
            normal="DejaVuSans",
            bold="DejaVuSans-Bold",
            italic="DejaVuSans-Oblique",
            boldItalic="DejaVuSans-BoldOblique",
        )
        return "DejaVuSerif", "DejaVuSans", "DejaVuSansMono"
    return "Times-Roman", "Helvetica", "Courier"


SERIF_FONT, SANS_FONT, MONO_FONT = _register_fonts()
SANS_BOLD = "DejaVuSans-Bold" if SANS_FONT == "DejaVuSans" else "Helvetica-Bold"
SANS_ITALIC = "DejaVuSans-Oblique" if SANS_FONT == "DejaVuSans" else "Helvetica-Oblique"
SERIF_BOLD = "DejaVuSerif-Bold" if SERIF_FONT == "DejaVuSerif" else "Times-Bold"
SERIF_ITALIC = "DejaVuSerif-Italic" if SERIF_FONT == "DejaVuSerif" else "Times-Italic"

_STYLES = getSampleStyleSheet()

TITLE_STYLE = ParagraphStyle(
    "DocTitle", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=24.0,
    leading=28.5, textColor=colors.HexColor("#1a1a1a"), spaceAfter=6,
)
BYLINE_STYLE = ParagraphStyle(
    "Byline", parent=_STYLES["Normal"], fontName=SANS_FONT, fontSize=9.0,
    leading=13.0, textColor=colors.HexColor("#6b6b6b"), spaceAfter=22,
)
H1_STYLE = ParagraphStyle(
    "H1", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=16.5,
    leading=21.0, textColor=colors.HexColor("#1a1a1a"), spaceBefore=20, spaceAfter=8,
    keepWithNext=True,
)
H2_STYLE = ParagraphStyle(
    "H2", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=13.5,
    leading=17.5, textColor=colors.HexColor("#1a1a1a"), spaceBefore=15, spaceAfter=6,
    keepWithNext=True,
)
H3_STYLE = ParagraphStyle(
    "H3", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=11.5,
    leading=15.5, textColor=colors.HexColor("#1a1a1a"), spaceBefore=12, spaceAfter=4,
    keepWithNext=True,
)
BODY_STYLE = ParagraphStyle(
    "Body", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=12.0,
    leading=18.0, textColor=colors.HexColor("#1f1f1f"), spaceAfter=11,
)
BULLET_STYLE = ParagraphStyle(
    "Bullet", parent=BODY_STYLE, leftIndent=18, firstLineIndent=-10, spaceAfter=5,
)
TABLE_HEADER_STYLE = ParagraphStyle(
    "TableHeader", parent=_STYLES["Normal"], fontName=SANS_BOLD, fontSize=8.0,
    leading=10.5, textColor=colors.HexColor("#1f1f1f"), wordWrap=None,
)
TABLE_CELL_STYLE = ParagraphStyle(
    "TableCell", parent=_STYLES["Normal"], fontName=SANS_FONT, fontSize=9.0,
    leading=12.5, textColor=colors.HexColor("#1f1f1f"),
)
CAPTION_STYLE = ParagraphStyle(
    "Caption", parent=_STYLES["Normal"], fontName=SERIF_ITALIC, fontSize=9.5,
    leading=13.0, textColor=colors.HexColor("#555555"), spaceAfter=14,
)
NOTE_STYLE = ParagraphStyle(
    "Note", parent=_STYLES["Normal"], fontName=SANS_FONT, fontSize=9.5,
    leading=13.5, textColor=colors.HexColor("#444444"), spaceAfter=10,
)
REFERENCE_STYLE = ParagraphStyle(
    "Reference", parent=_STYLES["Normal"], fontName=SERIF_FONT, fontSize=10.0,
    leading=13.5, textColor=colors.HexColor("#1f1f1f"), spaceAfter=9,
    leftIndent=18, firstLineIndent=-18,
)


def _inline_markup(text: str) -> str:
    """Escape XML entities then convert `code`, **bold**, *italic* -> reportlab tags."""
    code_spans: list[str] = []

    def _stash_code(match: re.Match) -> str:
        code_spans.append(html.escape(match.group(1)))
        return f"\x00CODE{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+?)`", _stash_code, text)
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*(?!\*)", r"<i>\1</i>", text)
    for idx, code_txt in enumerate(code_spans):
        text = text.replace(
            f"\x00CODE{idx}\x00",
            f'<font name="{MONO_FONT}" size="10">{code_txt}</font>',
        )
    return text


def _split_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _compute_col_widths(rows: list[list[str]], max_width: float) -> list[float]:
    """Sizes columns from DATA-row content (header cells wrap via Paragraph, so a long
    header like "Coverage Flare (Global)" must not balloon its column at the expense of
    a short-but-wide-valued column like "HSS" -- capped separately and much lower)."""
    n_cols = max(len(r) for r in rows)
    data_rows = rows[1:] if len(rows) > 1 else rows
    max_lens = [4] * n_cols
    for r in data_rows:
        for idx, cell in enumerate(r):
            plain = re.sub(r"[`*]", "", cell)
            max_lens[idx] = max(max_lens[idx], min(len(plain), 42))
    for idx, cell in enumerate(rows[0]):
        plain = re.sub(r"[`*]", "", cell)
        max_lens[idx] = max(max_lens[idx], min(len(plain), 14))
    total = sum(max_lens)
    widths = [max_width * (w / total) for w in max_lens]

    min_w = 46.0
    deficit = sum(max(0.0, min_w - w) for w in widths)
    if deficit > 0:
        surplus_total = sum(max(0.0, w - min_w) for w in widths) or 1.0
        widths = [
            min_w if w < min_w else w - deficit * ((w - min_w) / surplus_total)
            for w in widths
        ]
    return widths


def _resolve_image_path(raw_path: str, base_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or base_dir is None:
        return p
    if (base_dir / p).exists():
        return base_dir / p
    return base_dir.parent / p


def parse_markdown(text: str, base_dir: Path | None = None) -> list:
    """Returns a list of reportlab flowables for the given markdown-subset text."""
    flowables = []
    lines = text.splitlines()
    i = 0
    paragraph_buf: list[str] = []
    in_references = {"flag": False}

    def flush_paragraph():
        if paragraph_buf:
            joined = " ".join(paragraph_buf).strip()
            if joined:
                style = REFERENCE_STYLE if in_references["flag"] else BODY_STYLE
                flowables.append(Paragraph(_inline_markup(joined), style))
            paragraph_buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if stripped == "---":
            flush_paragraph()
            flowables.append(Spacer(1, 4))
            flowables.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#e8e5dc")))
            flowables.append(Spacer(1, 8))
            i += 1
            continue

        if stripped.startswith("#### "):
            flush_paragraph()
            heading_txt = stripped[5:]
            in_references["flag"] = heading_txt.strip().lower() == "references"
            flowables.append(Paragraph(_inline_markup(heading_txt), H3_STYLE))
            i += 1
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            heading_txt = stripped[4:]
            in_references["flag"] = heading_txt.strip().lower() == "references"
            flowables.append(Paragraph(_inline_markup(heading_txt), H2_STYLE))
            i += 1
            continue

        if stripped.startswith("## "):
            flush_paragraph()
            heading_txt = stripped[3:]
            in_references["flag"] = heading_txt.strip().lower() == "references"
            flowables.append(Paragraph(_inline_markup(heading_txt), H1_STYLE))
            i += 1
            continue

        if stripped.startswith("# "):
            flush_paragraph()
            heading_txt = stripped[2:]
            in_references["flag"] = heading_txt.strip().lower() == "references"
            flowables.append(Paragraph(_inline_markup(heading_txt), H1_STYLE))
            i += 1
            continue

        # Image: ![caption](path)
        img_match = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
        if img_match:
            flush_paragraph()
            caption_txt, raw_img_path = img_match.group(1), img_match.group(2)
            img_path = _resolve_image_path(raw_img_path, base_dir)
            if img_path.exists():
                with PILImage.open(img_path) as im:
                    iw, ih = im.size
                target_w = min(CONTENT_W, 470.0)
                target_h = target_w * (ih / iw)
                if target_h > 360.0:
                    target_h = 360.0
                    target_w = target_h * (iw / ih)
                img_flowable = Image(str(img_path), width=target_w, height=target_h)
                img_flowable.hAlign = "CENTER"
                block = [Spacer(1, 6), img_flowable, Spacer(1, 4)]
                if caption_txt:
                    block.append(Paragraph(_inline_markup(caption_txt), CAPTION_STYLE))
                flowables.append(KeepTogether(block))
            else:
                flowables.append(Paragraph(_inline_markup(f"[Missing figure: {raw_img_path}]"), NOTE_STYLE))
            i += 1
            continue

        if stripped.startswith("*") and stripped.endswith("*") and stripped.count("*") == 2 and not stripped.startswith("**"):
            flush_paragraph()
            flowables.append(Paragraph(_inline_markup(stripped), CAPTION_STYLE))
            i += 1
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            flush_paragraph()
            while i < len(lines) and (lines[i].strip().startswith("- ") or lines[i].strip().startswith("* ")):
                item = lines[i].strip()[2:]
                flowables.append(Paragraph("&bull;&nbsp;&nbsp;" + _inline_markup(item), BULLET_STYLE))
                i += 1
            continue

        num_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_match:
            flush_paragraph()
            while i < len(lines):
                nm = re.match(r"^(\d+)\.\s+(.*)$", lines[i].strip())
                if not nm:
                    break
                flowables.append(Paragraph(f"{nm.group(1)}.&nbsp;&nbsp;" + _inline_markup(nm.group(2)), BULLET_STYLE))
                i += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = [_split_table_row(r) for r in table_lines if not re.match(r"^\|[\s:|-]+\|$", r)]
            if rows:
                n_cols = max(len(r) for r in rows)
                norm_rows = [r + [""] * (n_cols - len(r)) for r in rows]
                col_widths = _compute_col_widths(norm_rows, CONTENT_W)
                wrapped_rows = []
                for r_idx, row in enumerate(norm_rows):
                    st = TABLE_HEADER_STYLE if r_idx == 0 else TABLE_CELL_STYLE
                    wrapped_rows.append([Paragraph(_inline_markup(cell), st) for cell in row])
                tbl = Table(wrapped_rows, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.75, colors.HexColor("#e8e5dc")),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f7f6f2")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                            ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ]
                    )
                )
                flowables.append(Spacer(1, 6))
                flowables.append(tbl)
                flowables.append(Spacer(1, 10))
            continue

        paragraph_buf.append(stripped)
        i += 1

    flush_paragraph()
    return flowables


class _HeaderFooterCanvas(canvas.Canvas):
    """Draws running title at top (y=776pt) and 'Page X of Y' at bottom-right (y=20pt)
    in 6.0pt DejaVuSans, matching the literature-review PDF."""

    def __init__(self, *args, doc_title: str = "", **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_states = []
        self.doc_title = doc_title

    def showPage(self):
        self._saved_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_states)
        for i, state in enumerate(self._saved_states):
            self.__dict__.update(state)
            self._draw_chrome(i + 1, total_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def _draw_chrome(self, page_num: int, total_pages: int):
        self.setFont(SANS_FONT, 6.0)
        self.setFillColor(colors.HexColor("#6b6b6b"))
        self.drawCentredString(PAGE_W / 2.0, PAGE_H - 18.0, self.doc_title)
        self.drawRightString(PAGE_W - 45.0, 20.0, f"Page {page_num} of {total_pages}")


def build_pdf(
    out_path: Path,
    title: str,
    byline: str,
    chapter_texts: list[str],
    base_dir: Path | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        topMargin=MARGIN_TB,
        bottomMargin=MARGIN_TB,
        leftMargin=MARGIN_LR,
        rightMargin=MARGIN_LR,
        title=title,
    )

    flowables = [Paragraph(_inline_markup(title), TITLE_STYLE), Paragraph(_inline_markup(byline), BYLINE_STYLE)]
    for chapter_text in chapter_texts:
        flowables.extend(parse_markdown(chapter_text, base_dir=base_dir))

    def make_canvas(*args, **kwargs):
        return _HeaderFooterCanvas(*args, doc_title=title, **kwargs)

    doc.build(flowables, canvasmaker=make_canvas)
    return out_path
