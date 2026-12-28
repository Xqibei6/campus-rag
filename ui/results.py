"""Student-facing answers and cited school documents."""

from html import escape
import re
from urllib.parse import urlsplit

import httpx

HEADINGS = {"answer": "查询结果", "partial": "部分问题有明确规定",
            "clarify": "请补充信息", "insufficient": "暂时无法确认"}
ERRORS = {422: "请写明要咨询的事项，每次最多 500 字、5 个问题。",
          503: "现在有点忙，请稍后再试。",
          504: "查询时间较长，请稍后重试或分开提问。"}
UNAVAILABLE = "暂时无法查询，请稍后再试。"


def source(ref, number):
    title = escape(ref["title"])
    url = ref["url"]
    parsed = urlsplit(url)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        title = f'<a target="_blank" rel="noopener noreferrer" href="{escape(url)}">{title} ↗</a>'
    section = " / ".join(ref["sections"])
    label = f"查看原文摘录 · {escape(section)}" if section else "查看原文摘录"
    return f"""<div class="source"><div class="origin">[{number}] {title}</div>
      <details><summary>{label}</summary>
      <div class="quote">{escape(ref["text"])}</div></details></div>"""


def render_answer(question, data):
    action = data["action"]
    heading = HEADINGS[action]
    refs = data["citations"]
    # Search positions may be sparse. Number only the sources shown to the student.
    numbers = {ref["number"]: i for i, ref in enumerate(refs, 1)}
    answer = re.sub(r"\[(\d+)\](?=\s*$)", lambda m: f"[{numbers[int(m[1])]}]",
                    data["answer"], flags=re.MULTILINE)
    sources = "".join(source(ref, i) for i, ref in enumerate(refs, 1))
    if sources:
        sources = "<h3>校方文件</h3>" + sources
    hint = ""
    if action == "clarify":
        hint = "<p>请在上方原问题中补充信息，再点「查询政策」。</p>"
    elif action in ("partial", "insufficient"):
        hint = "<p>如仍有疑问，请向相关学院或负责办理的部门确认。</p>"
    return f"""<article class="report">
      <div class="asked">{escape(question)}</div>
      <div class="reply {action}"><b>{heading}</b>
      <div class="bodytext">{escape(answer)}</div>{hint}</div>{sources}</article>"""


def ask(question, client):
    question = question.strip()
    if not question or len(question) > 500:
        yield '<div class="note">请输入 1 到 500 字的问题。</div>'
        return
    yield '<div class="note" role="status">正在查阅学校文件，高峰时可能需要排队，请勿重复提交。</div>'
    try:
        response = client.post("/ask", json={"question": question})
        if response.is_success:
            yield render_answer(question, response.json())
            return
        message = ERRORS.get(response.status_code, UNAVAILABLE)
    except httpx.TimeoutException:
        message = ERRORS[504]
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
        message = UNAVAILABLE
    yield f'<div class="note" role="alert">{message}</div>'
