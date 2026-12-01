# -*- coding: utf-8 -*-
"""把 markdown 稿排成 docx（中文论文版式：宋体正文、黑体标题）。"""
import re
import sys
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def set_font(run, name="宋体", size=10.5, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_runs(par, text, base="宋体", size=10.5):
    """处理 **粗体** 和 `代码`。"""
    for i, piece in enumerate(re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            r = par.add_run(piece[2:-2]); set_font(r, base, size, bold=True)
        elif piece.startswith("`") and piece.endswith("`"):
            r = par.add_run(piece[1:-1]); set_font(r, "Consolas", size - 0.5)
        else:
            r = par.add_run(piece); set_font(r, base, size)


def main(src, dst):
    lines = open(src, encoding="utf-8").read().split("\n")
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.4)

    i = 0
    in_code = False
    buf = []

    def flush_para(doc, buf):
        if not buf:
            return
        text = ""
        for piece in buf:
            if text and text[-1].isascii() and text[-1].strip() and piece[:1].isascii() and piece[:1].strip():
                text += " "          # 英文行之间补空格，中文行直接接
            text += piece
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        p.paragraph_format.space_after = Pt(3)
        add_runs(p, text, "宋体", 10.5)
        buf.clear()

    while i < len(lines):
        line = lines[i].rstrip("\n")
        if line.strip().startswith("```"):
            in_code = not in_code
            i += 1
            continue
        if in_code:
            p = doc.add_paragraph()
            r = p.add_run(line)
            set_font(r, "Consolas", 9)
            p.paragraph_format.space_after = Pt(0)
            i += 1
            continue
        if not line.strip():
            flush_para(doc, buf)
            i += 1
            continue
        is_special = (line.startswith("![") or line.startswith("#") or line.startswith("|") or line.startswith("---")
                      or line.startswith(">") or re.match(r"^\s*[-*]\s+", line)
                      or re.match(r"^\s*\d+\.\s+", line))
        if is_special:
            flush_para(doc, buf)
        if line.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if m:
                alt, path = m.group(1), m.group(2)
                try:
                    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(path, width=Cm(16.5))
                    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = cap.add_run(alt); set_font(r, "宋体", 9)
                except Exception as e:
                    pp = doc.add_paragraph(); add_runs(pp, "[图缺失: %s]" % e, "宋体", 9)
        elif line.startswith("# "):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, line[2:], "黑体", 17)
            r = p.runs[0]; r.bold = True
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            add_runs(p, line[3:], "黑体", 13)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            add_runs(p, line[4:], "黑体", 11.5)
        elif line.startswith("---"):
            pass
        elif line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                tbl_lines.append(lines[i]); i += 1
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in tbl_lines]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
            if rows:
                t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci, cell in enumerate(row[:len(rows[0])]):
                        cell_p = t.cell(ri, ci).paragraphs[0]
                        add_runs(cell_p, cell, "宋体", 9)
                        if ri == 0:
                            for run in cell_p.runs:
                                run.bold = True
            continue
        elif re.match(r"^\s*[-*]\s+", line):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, re.sub(r"^\s*[-*]\s+", "", line), "宋体", 10.5)
        elif re.match(r"^\s*\d+\.\s+", line):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\s*\d+\.\s+", "", line), "宋体", 10.5)
        elif line.startswith(">"):
            p = doc.add_paragraph()
            add_runs(p, line.lstrip("> ").strip(), "楷体", 10)
        else:
            buf.append(line.strip())
        i += 1

    flush_para(doc, buf)
    doc.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
