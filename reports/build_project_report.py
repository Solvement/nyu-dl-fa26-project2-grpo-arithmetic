"""Build project_report.pdf from project_report.md and the P0 training plot."""
from __future__ import annotations

import html
import re
from pathlib import Path

import mistune
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "project_report.md"
OUTPUT = ROOT / "project_report.pdf"
PLOT = ROOT / "p0" / "training_curves.png"
PAGE_W, PAGE_H = letter
LEFT = RIGHT = 0.58 * inch
TOP = 0.58 * inch
BOTTOM = 0.55 * inch
WIDTH = PAGE_W - LEFT - RIGHT

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                          fontSize=21, leading=25, alignment=TA_CENTER, spaceAfter=9))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontSize=9.2, leading=12,
                          alignment=TA_CENTER, textColor=colors.HexColor("#536175"), spaceAfter=7))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontSize=14, leading=16,
                          textColor=colors.HexColor("#16345c"), spaceBefore=8, spaceAfter=5))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=10.5, leading=12,
                          textColor=colors.HexColor("#24527a"), spaceBefore=6, spaceAfter=3))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.5,
                          leading=11, spaceAfter=5))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=7.3, leading=9,
                          spaceAfter=3))
styles.add(ParagraphStyle(name="Cellx", parent=styles["BodyText"], fontSize=7, leading=8.5))
styles.add(ParagraphStyle(name="CellHeadx", parent=styles["BodyText"], fontName="Helvetica-Bold",
                          fontSize=7, leading=8.5, textColor=colors.white))

def inline(tokens):
    out = []
    for t in tokens or []:
        kind, text = t.get("type"), t.get("raw", "")
        if kind == "text":
            out.append(html.escape(text).replace("\n", " "))
        elif kind == "codespan":
            out.append('<font name="Courier">' + html.escape(text) + "</font>")
        elif kind in ("strong", "emphasis"):
            tag = "b" if kind == "strong" else "i"
            out.append(f"<{tag}>{inline(t.get('children'))}</{tag}>")
        elif kind == "link":
            label = inline(t.get("children"))
            url = html.escape(t.get("attrs", {}).get("url", ""), quote=True)
            out.append(f'<link href="{url}" color="#145ea8">{label}</link>')
        elif kind in ("softbreak", "linebreak"):
            out.append(" ")
        else:
            out.append(html.escape(text))
    return "".join(out)

def parse_table(raw_rows):
    rows = []
    header = raw_rows[0].get("children", [])
    body_rows = raw_rows[1].get("children", []) if len(raw_rows) > 1 else []
    normalized = [header] + [row.get("children", []) for row in body_rows]
    for idx, content in enumerate(normalized):
        vals = []
        for cell in content:
            val = Paragraph(inline(cell.get("children")), styles["CellHeadx" if idx == 0 else "Cellx"])
            vals.append(val)
        rows.append(vals)
    ncol = len(rows[0])
    if ncol == 5:
        widths = [2.05 * inch, 1.38 * inch, 0.95 * inch, 0.95 * inch, WIDTH - 5.33 * inch]
    elif ncol == 6:
        widths = [1.5 * inch] + [(WIDTH - 1.5 * inch) / 5] * 5
    else:
        widths = [WIDTH / ncol] * ncol
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18395d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c8d2df")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table

def build():
    md = mistune.create_markdown(renderer="ast", plugins=["table", "strikethrough"])
    ast = md(SOURCE.read_text(encoding="utf-8"))
    story = []
    first_heading = True
    for node in ast:
        kind = node.get("type")
        if kind == "heading":
            level = node.get("attrs", {}).get("level", 1)
            heading = inline(node.get("children"))
            if first_heading:
                story.append(Paragraph(heading, styles["ReportTitle"]))
                first_heading = False
            else:
                if heading in ("Results", "Training signal and qualitative analysis"):
                    story.append(PageBreak())
                story.append(Paragraph(heading, styles["H1x" if level == 2 else "H2x"]))
        elif kind == "paragraph":
            children = node.get("children", [])
            if len(children) == 1 and children[0].get("type") == "image":
                src = children[0].get("attrs", {}).get("url", "")
                imgpath = (ROOT / src).resolve()
                img = Image(str(imgpath))
                img._restrictSize(WIDTH, 2.7 * inch)
                story.extend([Spacer(1, 2), img, Spacer(1, 2)])
            else:
                story.append(Paragraph(inline(children), styles["Bodyx"]))
        elif kind == "table":
            story.extend([Spacer(1, 2), parse_table(node.get("children", [])), Spacer(1, 4)])
        elif kind == "list":
            for idx, item in enumerate(node.get("children", [])):
                text = "• " if not node.get("attrs", {}).get("ordered") else f"{idx+1}. "
                for child in item.get("children", []):
                    if child.get("type") == "block_text":
                        story.append(Paragraph(text + inline(child.get("children")), styles["Bodyx"]))
        elif kind == "thematic_break":
            story.append(Spacer(1, 3))
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=letter, leftMargin=LEFT, rightMargin=RIGHT,
                            topMargin=TOP, bottomMargin=BOTTOM, title="Can a 0.5B Language Model Learn Arithmetic by GRPO?",
                            author="NYU Deep Learning Project 2")
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d5dce5"))
        canvas.line(LEFT, 0.38 * inch, PAGE_W - RIGHT, 0.38 * inch)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#677489"))
        canvas.drawString(LEFT, 0.23 * inch, "NYU Deep Learning Project 2 · Fall 2026")
        canvas.drawRightString(PAGE_W - RIGHT, 0.23 * inch, f"{doc.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT}")

if __name__ == "__main__":
    build()
