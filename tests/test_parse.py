from hashlib import sha256
from io import BytesIO

import pymupdf
import pytest
from docx import Document as WordDocument

from app.ingestion.collect import read_jsonl
from app.ingestion.extract import extract
from app.ingestion.parse import build, current_files, write_jsonl


def html(content):
    return f'<div class="v_news_content">{content}</div>'.encode()


def test_rows_keep_their_own_header_and_section():
    data = html("""
        <p>四、接收专业</p>
        <div><table><tr><td>专业名称</td><td>数量</td></tr>
        <tr><td>计算机科学与技术</td><td>单独编班</td></tr>
        <tr><td>人工智能</td><td>不超过21人</td></tr></table></div>
        <p>五、转入流程</p><p>截止时间为16:00</p>
    """)
    blocks = extract(data, "html").blocks
    assert [b.text for b in blocks[1:3]] == [
        "专业名称：计算机科学与技术，数量：单独编班",
        "专业名称：人工智能，数量：不超过21人",
    ]
    assert blocks[2].locator == "table:1/row:3"
    assert blocks[2].section == "四、接收专业"
    assert blocks[-1].section == "五、转入流程"


def test_nested_html_inline_date_and_contact():
    content = "<p>面向<span>202</span><span>5</span>级<br>联系abc@example.org</p>"
    data = b"nav" + html("header" + html(content).decode() + "<script>noise</script>")
    assert [b.text for b in extract(data, "html").blocks] == ["面向2025级", "联系[联系方式已隐藏]"]


def test_compact_date_is_not_a_contact_number():
    doc = extract(html("<p>截止日期20260521，联系电话13800000000</p>"), "html")
    assert doc.blocks[0].text == "截止日期20260521，联系电话[联系方式已隐藏]"


def test_merged_table_does_not_invent_columns():
    data = html('<table><tr><td colspan="2">复杂表头</td></tr></table>')
    result = extract(data, "html")
    assert not result.blocks
    assert "合并表格" in result.warnings[0]


def test_docx_keeps_paragraph_table_paragraph_order_and_image_location():
    doc = WordDocument()
    doc.add_paragraph("第一步")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("专业", "名额"), ("甲", "2人")]):
        for cell, text in zip(row.cells, values):
            cell.text = text
    doc.add_paragraph()
    doc.add_paragraph("第二步")
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
    image.clear_with(255)
    doc.add_picture(BytesIO(image.tobytes()))
    output = BytesIO()
    doc.save(output)
    result = extract(output.getvalue(), "docx")
    assert [b.text for b in result.blocks] == ["第一步", "专业：甲，名额：2人", "第二步"]
    assert result.blocks[-1].locator == "paragraph:3"
    assert result.warnings == ["paragraph:4 图片未识别"]


def test_pdf_locator_footer_and_scanned_page():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 120), "This is a long")
        page.insert_text((60, 140), "paragraph.")
        page.insert_text((60, 790), "1")
        page = pdf.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
        image.clear_with(255)
        page.insert_image(page.rect, pixmap=image)
        pdf.new_page().insert_text((60, 120), "Next page")
        result = extract(pdf.tobytes(), "pdf")
    assert [(b.page, b.text) for b in result.blocks] == [(1, "This is a long paragraph."), (3, "Next page")]
    assert result.warnings == ["page:2 疑似扫描件，待 OCR"]


@pytest.mark.parametrize("kind", ["html", "pdf", "docx"])
def test_empty_file(kind):
    with pytest.raises(ValueError, match="文件为空"):
        extract(b"   ", kind)


def test_invalid_markup_and_unknown_type():
    with pytest.raises(ValueError, match="正文"):
        extract(b"<html>error</html>", "html")
    with pytest.raises(ValueError, match="格式"):
        extract(b"test", "rar")


def test_pdf_grid_is_flagged_without_mixing_cells_into_paragraphs():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 60), "Form")
        for x in [50, 150, 250]:
            page.draw_line((x, 100), (x, 200))
        for y in [100, 150, 200]:
            page.draw_line((50, y), (250, y))
        for y in [125, 175]:
            page.insert_text((60, y), "a")
            page.insert_text((160, y), "b")
        result = extract(pdf.tobytes(), "pdf")
    assert [b.text for b in result.blocks] == ["Form"]
    assert result.warnings == ["page:1 表格区域暂不提取"]


def test_refresh_does_not_resurrect_old_attachment():
    source = {"id": "s", "url": "index.htm"}
    attachment = {"source_id": "s", "kind": "pdf", "url": "old.pdf", "status": "ok"}
    page = dict(attachment, kind="html", url="index.htm", links=[{"url": "old.pdf", "kind": "pdf"}])
    for last in [dict(page, links=[]), dict(page, status="error")]:
        records = list(current_files([source], [page, attachment, last]))
        assert [row for _, _, row in records] == [last]


def test_build_isolates_corruption_and_keeps_attachment_metadata(tmp_path):
    catalog = tmp_path / "sources.jsonl"
    output = tmp_path / "processed"
    source = {"id": "s", "title_hint": "流程", "url": "index.htm", "topic": "办事", "applicable_grade": 2025}
    write_jsonl(catalog, [source])
    page = dict(source_id="s", url="index.htm", kind="html", checked_at="2026-12-21",
                published_at="2026-07-06", status="ok", file="index.html", links=[])
    page_bytes = html('<a href="doc.pdf"></a>')
    page["sha256"] = sha256(page_bytes).hexdigest()
    (tmp_path / page["file"]).write_bytes(page_bytes)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((60, 120), "Step one")
        valid = pdf.tobytes()
    records = [page]
    for name, data in [("broken.pdf", b"bad"), ("doc.pdf", valid), ("tampered.pdf", valid)]:
        link = {"url": name, "kind": "pdf", "label": name}
        page["links"].append(link)
        digest = sha256(data).hexdigest() if name != "tampered.pdf" else "invalid"
        records.append(dict(link, source_id="s", file=name, checked_at="2026-12-21",
                            status="ok", parent_url="index.htm", sha256=digest))
        (tmp_path / name).write_bytes(data)
    write_jsonl(tmp_path / "manifest.jsonl", records)
    for _ in range(2):
        reports = build(catalog, tmp_path, output)
        assert [r["status"] for r in reports] == ["attachment_only", "error", "ok", "error"]
        docs = read_jsonl(output / "documents.jsonl")
        assert len(docs) == 1
        assert docs[0]["parent_url"] == "index.htm"
        assert docs[0]["notice_date"] == "2026-07-06"
        assert docs[0]["applicable_grade"] == 2025
        assert docs[0]["blocks"][0]["page"] == 1
        assert read_jsonl(output / "parse_report.jsonl") == reports
