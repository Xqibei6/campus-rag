"""Clarify missing transfer deadline conditions before general answer generation."""

import re
import unicodedata

from langchain_core.runnables import RunnableBranch, RunnableLambda

from app.chains.versions import version_plan
from app.retrieval.transfer import COLLEGES, extract_transfer_scope


# Match a date attached to paper submission, never the first date in the chunk.
_DATE = r"(?P<date>\d{1,2}月\d{1,2}日)\)?(?P<time>\d{1,2}:\d{2})前"
_SUBMISSION = {
    "转入": re.compile(r"申请表[^。\n；]{0,45}?" + _DATE + r"\)?,?纸质版提交"),
    "转出": re.compile(_DATE + r",?将[“「]?申请表[”」]?提交"),
}


def _deadlines(hits, scope):
    """Return at most one cited deadline per grade. Discard conflicting values."""
    sources = {c["source_id"]: c for c in COLLEGES if c["name"] in scope.preferred}
    deadlines = {}
    for position, hit in enumerate(hits, 1):
        row = hit["entity"]
        college = sources.get(row.get("source_id"))
        grade = row.get("applicable_grade")
        if (not college or grade not in college["grades"]
                or row.get("publisher") != college["name"]
                or row.get("direction") != scope.direction):
            continue
        text = unicodedata.normalize("NFKC", row["text"]).replace(" ", "")
        for match in _SUBMISSION[scope.direction].finditer(text):
            deadline = f"{match['date']} {match['time']} 前"
            deadlines.setdefault(grade, {}).setdefault(deadline, position)
    return [(grade, *next(iter(values.items()))) for grade, values in deadlines.items()
            if len(values) == 1]


def clarify_submission(question: str, hits: list[dict]) -> dict | None:
    """Handle only transfer form deadlines. Leave other intents to the next stage."""
    scope = extract_transfer_scope(question)
    if not scope.college and not scope.preferred:
        return None
    if not re.search(r"申请表|交表", question) or not re.search(
            r"截止|最晚|哪天|几点|什么时候|何时|之前", question):
        return None
    if any(word in question for word in ("领取", "取回", "网报", "网上报名", "电子版")):
        return None

    missing = []
    if not scope.direction:
        missing.append("转入还是转出")
    if not scope.grades:
        missing.append("入学年级")
    if not missing:
        return None

    lines = []
    citations = []
    if scope.direction and not scope.grades:
        evidence = _deadlines(hits, scope)
        if len(evidence) >= 2:
            lines.append(f"目前查到的{scope.direction}纸质申请表提交期限如下。")
            for grade, deadline, position in evidence:
                lines.append(f"{grade}级：{deadline} [{position}]")
                citations.append(position)
            lines.append("其他年级请勿直接套用以上时间。")
    if not scope.direction:
        lines.append("请问你是想转入该学院，还是从该学院转出？")
    if not scope.grades:
        lines.append("请问你是哪一级入学的学生？")
    return {"action": "clarify", "missing": missing, "answer": "\n".join(lines),
            "citations": citations}


def clarify_scope(question, hits):
    deadline = clarify_submission(question, hits)
    if deadline:
        return deadline
    scope = extract_transfer_scope(question)
    if (not scope.grades and scope.direction and (scope.college or scope.preferred)
            and re.search(r"面试.*(?:占|权重|比例)", question)):
        grades = {h["entity"].get("applicable_grade") for h in hits
                  if h["entity"].get("topic") == "转专业"}
        if len(grades - {None}) > 1:
            return {"action": "clarify", "missing": ["入学年级"], "citations": [],
                    "answer": "检索到多个年级的转专业方案。请问你是哪一级入学的学生？"}

    return version_plan(question, hits).clarification


def build_transfer_chain(retrieve, generate):
    """Use ranked Day 7 style hits. Both live retrieval and fixed replay are supported."""
    def prepare(question):
        if not question.strip():
            raise ValueError("问题为空")
        hits = retrieve(question)
        return {"question": question, "hits": hits,
                "clarification": clarify_scope(question, hits)}

    def respond(item):
        return {**item, **item["clarification"]}

    def continue_qa(item):
        return {**item, **generate(item["question"], item["hits"])}

    return RunnableLambda(prepare) | RunnableBranch(
        (lambda item: item["clarification"] is not None, respond),
        continue_qa,
    )
