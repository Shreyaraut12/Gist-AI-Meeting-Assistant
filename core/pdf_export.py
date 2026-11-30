"""In-memory PDF exports for Gist meeting results."""
from __future__ import annotations

import html
import io
import re
from pathlib import Path

def _reportlab():
    """Load PDF dependencies only when an export is requested."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, HRFlowable
    except ImportError as exc:
        raise RuntimeError(
            "PDF export dependencies are missing. Install them with "
            "'.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
        ) from exc
    return colors, A4, ParagraphStyle, pdfmetrics, TTFont, Paragraph, SimpleDocTemplate, Spacer, HRFlowable


def _font_paths() -> tuple[Path, Path] | None:
    candidates = [
        (Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
         Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf")),
        (Path("C:/Windows/Fonts/Nirmala.ttf"), Path("C:/Windows/Fonts/NirmalaB.ttf")),
        (Path("C:/Windows/Fonts/Nirmala UI.ttf"), Path("C:/Windows/Fonts/Nirmala UI Bold.ttf")),
    ]
    for regular, bold in candidates:
        if regular.is_file():
            return regular, bold if bold.is_file() else regular
    return None


def _styles() -> dict[str, ParagraphStyle]:
    colors, _, ParagraphStyle, pdfmetrics, TTFont, *_ = _reportlab()
    orange = colors.HexColor("#F06A3D")
    ink = colors.HexColor("#202124")
    muted = colors.HexColor("#666A70")
    paths = _font_paths()
    if not paths:
        raise RuntimeError(
            "A Unicode font for Hindi is unavailable. Install Noto Sans Devanagari "
            "(Streamlit Cloud installs fonts-noto-core) or use a system Nirmala UI font."
        )
    regular_path, bold_path = paths
    if "GistUnicode" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("GistUnicode", str(regular_path)))
        pdfmetrics.registerFont(TTFont("GistUnicode-Bold", str(bold_path)))
        pdfmetrics.registerFontFamily(
            "GistUnicode", normal="GistUnicode", bold="GistUnicode-Bold",
            italic="GistUnicode", boldItalic="GistUnicode-Bold",
        )

    common = {"textColor": ink, "shaping": True}
    meta_common = {**common, "textColor": muted}
    section_common = {**common, "textColor": orange}
    return {
        "title": ParagraphStyle("GistTitle", **common, fontName="GistUnicode-Bold", fontSize=22, leading=29, spaceAfter=7),
        "meta": ParagraphStyle("GistMeta", **meta_common, fontName="GistUnicode", fontSize=9, leading=14, spaceAfter=3),
        "section": ParagraphStyle("GistSection", **section_common, fontName="GistUnicode-Bold", fontSize=13, leading=18, spaceBefore=14, spaceAfter=6, keepWithNext=True),
        "body": ParagraphStyle("GistBody", **common, fontName="GistUnicode", fontSize=9.5, leading=15, spaceAfter=6, wordWrap="CJK"),
        "bullet": ParagraphStyle("GistBullet", **common, fontName="GistUnicode", fontSize=9.5, leading=15, leftIndent=13, firstLineIndent=-9, spaceAfter=5, wordWrap="CJK"),
    }


def _clean_text(value: object) -> str:
    escaped = html.escape(str(value or "").strip(), quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", escaped)
    return escaped.replace("\n", "<br/> ")


def _is_empty_section(value: object) -> bool:
    text = str(value or "").strip()
    if not text:
        return True
    return bool(re.fullmatch(
        r"(?:no\s+(?:action items|key decisions|open questions|questions)\s+found\.?|none\.?|n/?a\.?|[-—])",
        text,
        flags=re.IGNORECASE,
    ))


def _append_text(story: list, text: str, styles: dict[str, ParagraphStyle]) -> None:
    """Render generated Markdown-like plain text as readable paragraphs and bullets."""
    _, _, _, _, _, Paragraph, _, Spacer, _ = _reportlab()
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 3))
            continue
        bullet = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)$", stripped)
        if bullet:
            story.append(Paragraph("• " + _clean_text(bullet.group(1)), styles["bullet"]))
        else:
            story.append(Paragraph(_clean_text(stripped), styles["body"]))


def _page_footer(canvas, doc) -> None:
    colors, A4, *_ = _reportlab()
    muted = colors.HexColor("#666A70")
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#E5E5E7"))
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, 34, width - doc.rightMargin, 34)
    canvas.setFont("GistUnicode", 8)
    canvas.setFillColor(muted)
    canvas.drawRightString(width - doc.rightMargin, 21, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(result: dict, *, full_report: bool) -> bytes:
    """Build a summary or full report PDF entirely in memory."""
    colors, A4, _, _, _, Paragraph, SimpleDocTemplate, Spacer, HRFlowable = _reportlab()
    styles = _styles()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=52, leftMargin=52,
        topMargin=52, bottomMargin=52,
        title=str(result.get("title") or "Gist Meeting Summary"),
        author="Gist AI Meeting Assistant",
    )
    story = [Paragraph(_clean_text(result.get("title") or "Meeting Summary"), styles["title"])]
    details = [
        ("Date", result.get("created", "")),
        ("Language", result.get("language", "")),
        ("Content source", result.get("content_source", "")),
        ("Transcript source", result.get("transcript_source", "")),
    ]
    for label, value in details:
        if str(value or "").strip():
            story.append(Paragraph(f"<b>{label}:</b> {_clean_text(value)}", styles["meta"]))
    story.extend([Spacer(1, 12), HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E5E7")), Spacer(1, 5)])

    sections = [("Summary", result.get("summary", ""))]
    if full_report:
        sections.extend([
            ("Action items", result.get("action_items", "")),
            ("Key decisions", result.get("key_decisions", "")),
            ("Open questions", result.get("open_questions", "")),
        ])
    for heading, content in sections:
        if _is_empty_section(content):
            continue
        story.append(Paragraph(heading, styles["section"]))
        _append_text(story, content, styles)

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return buffer.getvalue()


def make_filename(title: str, report_kind: str, date_text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(title or "meeting").lower()).strip("-")[:60] or "meeting"
    date = re.search(r"\d{1,2}\s+\w+\s+\d{4}", str(date_text or ""))
    safe_date = "-".join(date.group(0).lower().split()) if date else "session"
    return f"gist-{slug}-{safe_date}-{report_kind}.pdf"
