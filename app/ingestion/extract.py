"""Extract ordered, source-located text. Never treat images as extracted text."""

import re
from dataclasses import dataclass, field
from io import BytesIO
from itertools import chain

import pymupdf
from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from docx import Document as WordDocument
from docx.table import Table

from .notices import notice_body

HEADING = re.compile(r"^(?:[一二三四五六七八九十]+、|第[一二三四五六七八九十百]+章)")
CONTACT = re.compile(
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z\d.-]+\.[a-zA-Z]+|(?<!\d)(?:1[3-9]\d{9}|0\d{2,3}[- ]?\d{7,8}|\d{7,10})(?!\d)"
)


def mask_contact(match: re.Match) -> str:
    value = match.group()
    # Dates written YYYYMMDD must remain usable as evidence.
    if re.fullmatch(r"(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])", value):
        return value
    return "[联系方式已隐藏]"


def clean(text: str) -> str:
    text = " ".join(text.replace("\u200b", "").split())
    text = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff\d])|(?<=\d) +(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r" +(?=[，。；、：？！）])", "", text)
    return CONTACT.sub(mask_contact, text)


@dataclass
class Block:
    text: str
    locator: str
    kind: str = "paragraph"
    section: str | None = None
    page: int | None = None


@dataclass
class Extraction:
    blocks: list[Block] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    section: str | None = None

    def add(self, text: str, locator: str, kind: str = "paragraph", page: int | None = None):
        text = clean(text)
        if not text:
            return
        if kind == "paragraph" and HEADING.match(text) and len(text) <= 60:
            self.section = text
            kind = "heading"
        self.blocks.append(Block(text, locator, kind, self.section, page))

    def table(self, rows: list[list[str]], locator: str):
        if not rows:
            return
        header, *data = rows
        # Only infer column labels for simple, rectangular tables.
        if (
            not data or not all(header) or len(set(header)) != len(header)
            or any(len(row) != len(header) for row in data)
        ):
            self.warnings.append(f"{locator} 表头不明确，待复核")
            return
        for number, cells in enumerate(data, 2):
            pairs = [f"{key}：{value}" for key, value in zip(header, cells) if value]
            if pairs:
                self.add("，".join(pairs), f"{locator}/row:{number}", "table_row")


def html_items(node: Tag):
    """Inline spans may split a year or even a word. Only structural tags break lines."""
    if isinstance(node, Comment):
        return
    if isinstance(node, NavigableString):
        yield str(node)
    elif node.name == "table":
        yield node
    elif node.name not in {"style", "script", "noscript", "iframe", "template"}:
        boundary = node.name in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "section"}
        if boundary:
            yield None
        for child in node.children:
            yield from html_items(child)
        if boundary:
            yield None


def extract_html(data: bytes) -> Extraction:
    body = notice_body(BeautifulSoup(data, "html.parser"))
    result = Extraction()
    if images := len(body.select("img")):
        result.warnings.append(f"{images} 张网页图片未识别")
    parts = []
    paragraph = table = 0
    for item in chain(html_items(body), [None]):
        if isinstance(item, str):
            parts.append(item)
            continue
        if text := "".join(parts).strip():
            paragraph += 1
            result.add(text, f"paragraph:{paragraph}")
        parts.clear()
        if isinstance(item, Tag):
            table += 1
            if item.select_one("table, [rowspan], [colspan]"):
                result.warnings.append(f"table:{table} 嵌套或合并表格待复核")
                continue
            rows = [
                [clean(cell.get_text()) for cell in row.select("th, td")]
                for row in item.select("tr")
            ]
            result.table(rows, f"table:{table}")
    return result


def extract_docx(data: bytes) -> Extraction:
    doc = WordDocument(BytesIO(data))
    result = Extraction()
    paragraph = table = 0
    for item in doc.iter_inner_content():
        if isinstance(item, Table):
            table += 1
            if item._tbl.xpath(".//w:gridSpan | .//w:vMerge | .//w:tbl"):
                result.warnings.append(f"table:{table} 嵌套或合并表格待复核")
                continue
            rows = [[clean(cell.text) for cell in row.cells] for row in item.rows]
            result.table(rows, f"table:{table}")
        else:
            paragraph += 1
            result.add(item.text, f"paragraph:{paragraph}")
            if item._p.xpath(".//w:drawing | .//w:pict"):
                result.warnings.append(f"paragraph:{paragraph} 图片未识别")
    return result


def may_have_grid(page) -> bool:
    # A decorative header on the handbook's even pages has thousands of tiny
    # strokes. A ruled table also needs long straight edges on both axes.
    horizontal = vertical = 0
    for drawing in page.get_cdrawings():
        for item in drawing["items"]:
            shape = item[0]
            if shape == "re":
                box = pymupdf.Rect(item[1])
                horizontal += box.width > 12
                vertical += box.height > 12
            elif shape == "l":
                start, end = item[1:3]
                dx = abs(start[0] - end[0])
                dy = abs(start[1] - end[1])
                horizontal += dx > 12 and dy < 1
                vertical += dy > 12 and dx < 1
            if horizontal >= 2 and vertical >= 2:
                return True
    return False


def pdf_lines(page, result: Extraction):
    number = page.number + 1
    # Rule out plain text pages before the more expensive grid detection.
    grids = []
    if may_have_grid(page):
        grids = [pymupdf.Rect(t.bbox) for t in page.find_tables().tables]
    if grids:
        result.warnings.append(f"page:{number} 表格区域暂不提取")
    for x0, y0, x1, y1, text, _, kind in page.get_text("blocks", sort=True):
        if kind != 0:
            continue
        if any(grid.contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)) for grid in grids):
            continue
        if y1 < page.rect.height * 0.12 and text.strip() == "本科生学生手册":
            continue
        if y0 > page.rect.height * 0.86 and re.fullmatch(r"[\s—–-]*\d{1,4}[\s—–-]*", text):
            continue
        for line in text.splitlines():
            if line.strip():
                yield line.strip()


def extract_pdf(data: bytes) -> Extraction:
    result = Extraction()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF 需要密码")
        for page in pdf:
            number = page.number + 1
            result.section = None  # Do not carry a chapter into a new page or appendix.
            lines = list(pdf_lines(page, result))
            if not lines:
                hint = "疑似扫描件，待 OCR" if page.get_images() else "无可用正文，待检查"
                result.warnings.append(f"page:{number} {hint}")
                continue
            # Join soft wraps on the same page, preserving clauses and headings.
            paragraphs = []
            for line in lines:
                new_clause = re.match(r"^(?:填表说明|附件\d+|第[一二三四五六七八九十百]+[条章节]|（[一二三四五六七八九十]+）|\d+[、.])", line)
                if (
                    not paragraphs or new_clause or HEADING.match(line)
                    or HEADING.match(paragraphs[-1]) or paragraphs[-1].endswith(("。", "：", "；"))
                ):
                    paragraphs.append(line)
                else:
                    paragraphs[-1] += " " + line
            for n, text in enumerate(paragraphs, 1):
                result.add(text, f"page:{number}/paragraph:{n}", page=number)
    return result


def extract(data: bytes, kind: str) -> Extraction:
    readers = {"html": extract_html, "pdf": extract_pdf, "docx": extract_docx}
    if kind not in readers:
        raise ValueError(f"不支持的文件格式 {kind}")
    if not data.strip():
        raise ValueError("文件为空")
    return readers[kind](data)
