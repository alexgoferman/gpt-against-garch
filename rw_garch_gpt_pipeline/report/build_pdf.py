"""Build the study guide PDF from its markdown (a copy of P4v4/report/build_pdf.py; headings kept with what follows).
Supports: # / ## / ### headings, paragraphs, - and 1. lists, | tables |, ![caption](image), **bold**, `code`.
Usage (from study/): python build_study_pdf.py P4v4_study_guide.md P4v4_study_guide.pdf"""
import re
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "progress_report.md"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else SRC.with_suffix(".pdf")

# DejaVu ships with matplotlib (covers σ, ≤, ✓, ✗ ...), so this works on Windows and Colab
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                   ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf"),
                   ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

ACCENT = colors.HexColor("#1f4e79")
S = {
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=18, leading=22, textColor=ACCENT, spaceAfter=4),
    "sub": ParagraphStyle("sub", fontName="DV-I", fontSize=9.5, textColor=colors.grey, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="DV-B", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.5, leading=13, spaceAfter=5),
    "li": ParagraphStyle("li", fontName="DV", fontSize=9.5, leading=13, leftIndent=14, bulletIndent=3, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.3, leading=10.5),
    "head": ParagraphStyle("head", fontName="DV-B", fontSize=8.3, leading=10.5, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.5, textColor=colors.grey, alignment=1, spaceAfter=8),
}
WIDTH = letter[0] - 1.5 * inch


def inline(t):
    t = t.replace("\\|", "|").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)   # *italic*
    return re.sub(r"`(.+?)`", r'<font name="DVM">\1</font>', t)


def table(rows):
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-+:?", c) for c in r)]   # drop |---| row
    n = max(len(r) for r in cells)
    cells = [r + [""] * (n - len(r)) for r in cells]
    # column widths ~ text length, with a floor so short columns stay readable
    lens = [max(min(len(r[j]), 60) for r in cells) + 4 for j in range(n)]
    widths = [WIDTH * l / sum(lens) for l in lens]
    data = [[Paragraph(inline(c), S["head"] if i == 0 else S["cell"]) for c in r] for i, r in enumerate(cells)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0bfd0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return [KeepTogether([t]) if len(cells) <= 10 else t, Spacer(1, 6)]   # short tables never split over pages


def image(cap, path, full=False):
    p = (SRC.parent / path).resolve()
    if not p.exists():
        return [Paragraph(f"[Figure not found locally: {inline(path)}]", S["cap"])]
    w, h = ImageReader(str(p)).getSize()
    scale = min(WIDTH / w, (8.3 if full else 3.6) * inch / h)      # ![..](..){full}: up to a whole page
    return [KeepTogether([Image(str(p), w * scale, h * scale), Paragraph(inline(cap), S["cap"])])]


CODE_LABEL = {"ps": "PowerShell, on your computer", "gpu": "On the GPU machine (after you are connected)"}


def code(lang, block):
    """A ```lang fenced block: a label, then the commands in a shaded box (long lines wrap)."""
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if not lang:                                       # unlabelled block (e.g. a folder tree): keep its spacing
        esc = (lambda e: lambda t: e(t).replace(" ", "&nbsp;"))(esc)
    body = Paragraph("<br/>".join(esc(b) for b in block), ParagraphStyle(
        "code", fontName="DVM", fontSize=8.2, leading=11, wordWrap="CJK"))
    box = Table([[body]], colWidths=[WIDTH])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f2f2")),
                             ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8c8c8")),
                             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    label = CODE_LABEL.get(lang, lang)
    head = [Paragraph(label, ParagraphStyle("lab", fontName="DV-B", fontSize=7.8, textColor=ACCENT))] if label else []
    return [KeepTogether(head + [box]), Spacer(1, 6)]


def parse(md):
    story, para, lines, i = [], [], md.splitlines(), 0
    flush = lambda: (story.append(Paragraph(inline(" ".join(para)), S["body"])), para.clear()) if para else None
    first_para_is_sub = False
    while i < len(lines):
        l = lines[i].rstrip()
        if l.startswith("```"):
            flush(); lang, block, i = l[3:].strip(), [], i + 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i].rstrip()); i += 1
            story += code(lang, block)
        elif not l.strip():
            flush()
        elif l.startswith("# "):
            flush(); story.append(Paragraph(inline(l[2:]), S["title"])); first_para_is_sub = True
        elif l.startswith("## "):
            flush(); story.append(Paragraph(inline(l[3:]), S["h2"]))
        elif l.startswith("### "):
            flush(); story.append(Paragraph(inline(l[4:]), S["h3"]))
        elif l.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            story += table(rows); continue
        elif m := re.match(r"!\[(.*)\]\((.+?)\)(\{full\})?$", l.strip()):
            flush(); story += image(m[1], m[2], bool(m[3]))
        elif m := re.match(r"(\s*)(-|\d+\.)\s+(.*)", l):
            flush()
            story.append(Paragraph(inline(m[3]), S["li"], bulletText="•" if m[2] == "-" else m[2]))
        elif first_para_is_sub:
            story.append(Paragraph(inline(l), S["sub"])); first_para_is_sub = False
        else:
            para.append(l.strip())
        i += 1
    flush()
    return glue(story)


def glue(story):
    """Keep a heading on the same page as a following figure/code box (keepWithNext skips KeepTogether)."""
    out = []
    for f in story:
        while isinstance(f, KeepTogether) and out and getattr(out[-1], "style", None) in (S["h2"], S["h3"]):
            f = KeepTogether([out.pop()] + f._content)
        out.append(f)
    return out


MD = SRC.read_text(encoding="utf-8")
TITLE = next((l[2:].strip() for l in MD.splitlines() if l.startswith("# ")), SRC.stem)  # footer + metadata


def footer(c, doc):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey)
    c.drawString(0.75 * inch, 0.5 * inch, TITLE)
    c.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.75 * inch, title=TITLE, author="P4v1")
doc.build(parse(MD), onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
