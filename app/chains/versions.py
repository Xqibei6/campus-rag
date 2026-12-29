"""Resolve document versions before generation. Original hit numbers remain stable."""
from dataclasses import dataclass
import re

from app.chains.citations import normalize
from app.chains.grounding import event_name, grams, sentences
from app.retrieval.transfer import extract_transfer_scope

_EDITION = re.compile(r"第([0-9]+|[零〇一二两三四五六七八九十百]+)届")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})年")
_GENERIC = re.compile(r"全国|全校|全省|国际|大学生|比赛|竞赛|大赛|通知|公告|报名|学校|关于|申请|活动|校园|学院|大学|高校|学生|校内|参加|举办|组织|及其|时间|截止|安排")
_DIGITS = dict(zip("零一二三四五六七八九", range(10)))
_DIGITS.update(〇=0, 两=2)


def _number(s):
    if s.isdigit():
        return int(s)
    if not set(s) & {"十", "百"}:
        return int("".join(str(_DIGITS[c]) for c in s))
    total = digit = 0
    for c in s:
        if c in "十百":
            total += (digit or 1) * (10 if c == "十" else 100)
            digit = 0
        else:
            digit = _DIGITS[c]
    return total + digit


def _editions(text):
    matches = list(_EDITION.finditer(text))
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        yield _number(match[1]), text[match.end():end]


def _terms(text):
    return grams(_GENERIC.sub(" ", _YEAR.sub(" ", _EDITION.sub(" ", text))))


@dataclass(frozen=True)
class VersionPlan:
    allowed: frozenset[int]
    clarification: dict | None = None


# Only show short complete clauses with one unambiguous requested field per version.
_FIELDS = (
    (r"截止|最后期限|最晚", r"截止|最后期限|最晚", r"月|日|时|点|:"),
    (r"占比|比例|百分之", r"比例|占比|占", r"%|百分之"),
    (r"费用|收费|多少钱", r"费|收费", r"元"),
    (r"名额|限额", r"名额|限额", r"人|名|个"),
)


def _conditional(question, groups, hits):
    fields = [(key, unit) for ask, key, unit in _FIELDS if re.search(ask, question)]
    if len(fields) != 1 or len(groups) > 3 or question.count("?") > 1:
        return []
    key, unit = fields[0]
    actions = set(re.findall("报名|缴费|投稿|提交|领取|公示|答辩|入场", question))
    result = []
    for title, indices in groups.items():
        candidates = {}
        for i in indices:
            for line in sentences(hits[i - 1]["entity"]["text"]):
                value = normalize(line)
                if not re.search(key, line) or any(word not in line for word in actions):
                    continue
                if re.search("原定|作废|更正|取消|延期|变更", line):
                    return []
                if (re.search(unit, value) and re.search(r"\d", value)
                        and len(line) <= 125 and line.endswith("。")):
                    candidates.setdefault(line, i)
        if len(candidates) != 1:
            return []
        line, i = candidates.popitem()
        label = re.split("通知-|公告-", title)[0]
        result.append((f"{label}：{line} [{i}]", i))
    return result


def version_plan(question, hits):
    q = normalize(question)
    event = event_name(q)
    requested = list(_editions(q))
    years = set(_YEAR.findall(q))
    terms = _terms(q)
    grades = extract_transfer_scope(question).grades
    groups = {}
    allowed = set()
    for i, hit in enumerate(hits, 1):
        row = hit["entity"]
        title = normalize(row.get("citation", {}).get("title", ""))
        if event and event not in title:
            continue
        editions = list(_editions(title))
        dates = set(_YEAR.findall(title))
        # Publication date is not a validity year.
        if years and dates and dates.isdisjoint(years):
            continue
        if requested:
            # Bind each named event to its own edition within a joint notice.
            if not any(n == m and (not event or event in name)
                       and (not _terms(subject) & _terms(title) or _terms(subject) & _terms(name))
                       for n, subject in requested for m, name in editions):
                continue
        allowed.add(i)
        if grades and row.get("applicable_grade") not in (None, *grades):
            continue
        if (editions or dates) and terms.intersection(_terms(title)):
            groups.setdefault(title, []).append(i)

    if len(years) == 1 and any(years & set(_YEAR.findall(t)) for t in groups):
        allowed = {i for t, ids in groups.items() if years & set(_YEAR.findall(t)) for i in ids}
        return VersionPlan(frozenset(allowed))
    if len(requested) == 1:
        if groups:
            allowed = {i for indices in groups.values() for i in indices}
        return VersionPlan(frozenset(allowed))
    # Distinct documents must share a subject with each other AND the user.
    relevant = {t: ids for t, ids in groups.items()
                if any(terms & _terms(t) & _terms(other) for other in groups if other != t)}
    versions = {(tuple(n for n, _ in _editions(t)), tuple(_YEAR.findall(t))) for t in relevant}
    numbers = {n for n, _ in requested}
    if len(numbers) > 1 or len(years) > 1:
        # A joint notice may contain all named activities under a single set
        # of rules. Do not force a cross-document comparison in that case.
        joint = {i for title, ids in groups.items() if len(numbers) > 1
                 and numbers <= {n for n, _ in _editions(title)} for i in ids}
        if joint and len(years) <= 1:
            return VersionPlan(frozenset(joint))
        # A comparison must cover every requested version exactly once.
        wanted = numbers if len(numbers) > 1 else years
        markers = [{n for n, _ in _editions(t)} if len(numbers) > 1 else set(_YEAR.findall(t))
                   for t in relevant]
        if (len(markers) == len(wanted) and all(len(m & wanted) == 1 for m in markers)
                and wanted <= set().union(*markers)):
            clauses = _conditional(q, relevant, hits)
            if clauses:
                return VersionPlan(frozenset(allowed), {
                    "action": "answer", "answer": "\n".join(line for line, _ in clauses),
                    "citations": [i for _, i in clauses], "route": "version_comparison"})
        return VersionPlan(frozenset(allowed), {
            "action": "insufficient", "citations": [],
            "answer": "现有资料无法逐一核实所问版本，暂不能可靠比较。", "route": "version_comparison"})
    if len(versions) < 2:
        return VersionPlan(frozenset(allowed))
    if len(years) == 1:
        # No title confirms the requested year. A publication date alone cannot
        # disambiguate two editions. Ask for an explicit identifier.
        clauses = []
    else:
        clauses = _conditional(q, relevant, hits)
    lines = [line for line, _ in clauses]
    lines.append("查到多个版本，请补充具体年份、届次或通知全名。")
    return VersionPlan(frozenset(allowed), {
        "action": "clarify", "missing": ["年份或届次"], "answer": "\n".join(lines),
        "citations": [i for _, i in clauses], "route": "version_clarification",
    })
