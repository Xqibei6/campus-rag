from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

from app.ingestion.collect import CATALOG, Collector, read_jsonl
from app.ingestion.notices import check_attachment, inspect_notice

URL = "https://jwc.sdufe.edu.cn/info/1043/5525.htm"
SOURCE = {"id": "notice", "url": URL}
HTML = """
<title>转专业实施方案</title>
<div class="v_news_content"><span>26-07-06 08:37:25</span>
  <div class="v_news_content"><table><tr><th>专业</th><td>人工智能</td></tr></table>
  <p>申请截止到2026-08-24</p></div>
</div>
<a href="/system/_content/download.jsp?id=1">步骤.docx</a>
<a href="/system/_content/download.jsp?id=1#same">步骤.docx</a>
<a href="/system/_content/download.jsp?id=2">各学院.rar</a>
""".encode()


def docx_sample():
    contents = BytesIO()
    with ZipFile(contents, "w") as file:
        file.writestr("word/document.xml", "<document/>")
    return contents.getvalue()


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr("app.ingestion.collect.time.sleep", lambda seconds: None)


def test_notice_preserves_scope_and_finds_sibling_attachments():
    page = inspect_notice(HTML, URL)
    assert page["published_at"] == "2026-07-06"
    assert page["tables"] == 1
    assert [item["kind"] for item in page["links"]] == ["docx", "rar"]
    assert page["links"][0]["url"] == "https://jwc.sdufe.edu.cn/system/_content/download.jsp?id=1"


def test_attachment_only_and_unrecognized_pages():
    page = inspect_notice(b'<div class="v_news_content"></div><a href="rules.pdf">PDF</a>', URL)
    assert page["body_chars"] == 0
    assert page["links"][0]["kind"] == "pdf"
    assert page["published_at"] is None
    for content in (b"<html>error</html>", b'<div class="v_news_content"></div>'):
        with pytest.raises(ValueError):
            inspect_notice(content, URL)


def test_referer_cache_and_refresh(tmp_path):
    calls = []
    docx = docx_sample()

    def handler(request):
        calls.append(str(request.url))
        if str(request.url) == URL:
            return httpx.Response(200, content=HTML)
        assert request.headers["Referer"] == URL
        assert request.url.params["id"] == "1"
        return httpx.Response(200, content=docx)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = Collector(client, tmp_path).collect(SOURCE)
        assert [r["status"] for r in rows] == ["ok", "ok", "skipped"]
        assert (tmp_path / rows[0]["file"]).read_bytes() == HTML
        assert (tmp_path / rows[1]["file"]).read_bytes() == docx
        Collector(client, tmp_path).collect(SOURCE)
        assert len(calls) == 2
        (tmp_path / rows[1]["file"]).write_bytes(b"corrupt")
        Collector(client, tmp_path).collect(SOURCE)
        assert len(calls) == 3
        Collector(client, tmp_path, refresh=True).collect(SOURCE)
        assert len(calls) == 5
        assert len(list(tmp_path.glob("*.docx"))) == 1


def test_html_disguised_as_docx_is_recorded_and_retried(tmp_path):
    replies = iter([HTML, b"<!DOCTYPE html>", docx_sample()])
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=next(replies)))
    with httpx.Client(transport=transport) as client:
        rows = Collector(client, tmp_path).collect(SOURCE)
        assert rows[1]["status"] == "error"
        assert "DOCTYPE" in rows[1]["reason"]
        assert not list(tmp_path.glob("*.docx"))
        assert Collector(client, tmp_path).collect(SOURCE)[1]["status"] == "ok"
    attempts = [row for row in read_jsonl(tmp_path / "manifest.jsonl") if row["kind"] == "docx"]
    assert [r["status"] for r in attempts] == ["error", "ok"]


@pytest.mark.parametrize(("code", "expected_calls"), [(503, 3), (404, 1), (302, 1)])
def test_transient_only_retry(tmp_path, code, expected_calls):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(code, headers={"Location": "https://example.org/"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        row = Collector(client, tmp_path).collect(SOURCE)[0]
        assert row["status"] == "error" and row["http_status"] == code
        assert len(calls) == expected_calls


def test_offsite_link_not_requested(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(lambda req: pytest.fail("外站请求"))) as client:
        row = Collector(client, tmp_path).fetch("notice", "https://example.org/form.pdf", "pdf")
        assert row["status"] == "error"


def test_file_type_check():
    check_attachment(b"%PDF-1.6\n%%EOF", "pdf")
    with pytest.raises(ValueError):
        check_attachment(b"%PDF-1.6", "pdf")
    with pytest.raises(ValueError):
        check_attachment(b"<html>", "pdf")
    with pytest.raises(ValueError):
        check_attachment(b"PK\x03\x04", "docx")


def test_catalog_covers_seed_sources():
    sources = read_jsonl(CATALOG)
    urls = {s["url"] for s in sources}
    assert len({s["id"] for s in sources}) == len(urls) == len(sources)
    seen = set()
    for path in Path("evaluation/datasets").glob("sdufe_*seed.jsonl"):
        for case in read_jsonl(path):
            assert case["id"] not in seen
            seen.add(case["id"])
            assert case["expected_action"] in {"answer", "clarify", "insufficient"}
            assert case["question"] and case["expected_points"] and case["errors_to_avoid"]
            for ref in case["evidence"]:
                assert ref["url"] in urls and ref["section"]
    assert seen


def test_invalid_date_is_unknown_and_does_not_use_deadline():
    markup = HTML.replace(b"26-07-06 08:37:25", b"2026-02-31")
    assert inspect_notice(markup, URL)["published_at"] is None


def test_reextracts_date_without_network_or_duplicate_history(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=HTML))) as client:
        first = Collector(client, tmp_path).fetch("notice", URL, "html")
    path = tmp_path / "manifest.jsonl"
    path.write_text(path.read_text().replace('"2026-07-06"', "null"))
    with httpx.Client(transport=httpx.MockTransport(lambda req: pytest.fail("请求了网络"))) as client:
        for _ in range(2):
            assert Collector(client, tmp_path).fetch("notice", URL, "html") == first
    assert len(read_jsonl(path)) == 2


def test_timeout_then_success_and_changed_content(tmp_path):
    attempts = []
    pdf1, pdf2 = b"%PDF-1.5\nv1\n%%EOF", b"%PDF-1.5\nv2\n%%EOF"

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, content=pdf1 if len(attempts) == 2 else pdf2)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = Collector(client, tmp_path).fetch("notice", URL, "pdf")
        second = Collector(client, tmp_path, refresh=True).fetch("notice", URL, "pdf")
    assert first["sha256"] != second["sha256"]
    assert (tmp_path / first["file"]).read_bytes() == pdf1
    assert (tmp_path / second["file"]).read_bytes() == pdf2


def test_size_limit(monkeypatch, tmp_path):
    monkeypatch.setattr("app.ingestion.collect.MAX_BYTES", 5)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=HTML))
    with httpx.Client(transport=transport) as client:
        row = Collector(client, tmp_path).collect(SOURCE)[0]
    assert row["status"] == "error"
    assert not list(tmp_path.glob("*.html"))
