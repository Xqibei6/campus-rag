"""Identify SDUFE notices and attachment links. Keep the original HTML for parsing."""

import re
from datetime import date
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlsplit
from zipfile import BadZipFile, ZipFile

from bs4 import BeautifulSoup, Comment, Tag


def publication_date(body: Tag) -> str | None:
    # A date inside the notice may be a deadline or signature, not the page date.
    for text in body.find_all_previous(string=True):
        if isinstance(text, Comment) or text.parent.name in {"script", "style", "title"}:
            continue
        match = re.search(r"(20\d\d)[-年./](\d{1,2})[-月./](\d{1,2})", text)
        if match:
            year, month, day = map(int, match.groups())
        else:
            # The teaching affairs site displays e.g. 26-07-06 08:37:25.
            short = re.search(r"\b(\d{2})-(\d{2})-(\d{2})\s+\d{2}:\d{2}:\d{2}", text)
            if not short:
                continue
            year, month, day = map(int, short.groups())
            year += 2000
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def notice_body(soup: BeautifulSoup) -> Tag:
    # Some university pages wrap the headline and the real article in a second
    # .v_news_content. Taking the wrapper also counts the page layout as a table.
    body = soup.select_one(".v_news_content .v_news_content") or soup.select_one(".v_news_content")
    if body is None:
        raise ValueError("未找到通知正文容器 .v_news_content")

    return body


def inspect_notice(content: bytes, url: str) -> dict:
    soup = BeautifulSoup(content, "html.parser")
    body = notice_body(soup)
    # The download list can be a sibling of the article. Some links end in .jsp.
    links = {}
    for tag in soup.select("a[href]"):
        target = urljoin(url, tag["href"]).split("#")[0]
        path = urlsplit(target).path
        label = tag.get_text(strip=True)
        suffix = PurePosixPath(path).suffix.lower()
        if path.endswith("/download.jsp"):
            suffix = PurePosixPath(label).suffix.lower()
        elif suffix not in {".pdf", ".docx"}:
            continue
        links[target] = {"url": target, "label": label, "kind": suffix.lstrip(".")}

    text = body.get_text("\n", strip=True)
    if not text and not links:
        raise ValueError("正文为空且未找到附件")
    return {
        "title": soup.title.get_text(strip=True) if soup.title else None,
        "published_at": publication_date(body),
        "body_chars": len(text),
        "tables": len(body.select("table")),
        "links": list(links.values()),
    }


def check_attachment(content: bytes, kind: str) -> None:
    if kind == "pdf" and content.startswith(b"%PDF-") and b"%%EOF" in content[-1024:]:
        return
    if kind == "docx":
        try:
            with ZipFile(BytesIO(content)) as archive:
                if "word/document.xml" in archive.namelist():
                    return
        except BadZipFile:
            pass
    raise ValueError(f"内容不符合 {kind.upper()} 格式，开头为 {content[:12]!r}")
