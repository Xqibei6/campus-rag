"""Conservative extractive route for paired, single-cohort transfer questions."""
import re

from app.retrieval.transfer import COLLEGES, extract_transfer_scope

# Match positive clauses rather than isolated numbers. Keep verbatim source spans.
CLAUSES = {
    "count": re.compile(r"转专业报名学生可以同时选择填报[一二两三四五六七八九十0-9]+个志愿专业。"),
    "weight": re.compile(r"面试成绩占[0-9]+(?:[.][0-9]+)?[%％]。"),
    "change": re.compile(r"转专业网上报名结束后，本人填报志愿一律不得修改。"),
    "record": re.compile(r"同时提供第[一二三四]学年学习成绩单。"),
}


def asks_weight(part):
    return ("面试" in part and not re.search("多少分|几分|各项|内部|单项|语言沟通|学业规划|专业认识|综合素质", part)
            and bool(re.search(r"面试(?:成绩)?的?(?:占(?!用)|权重|比例)|面试.*占总成绩", part)))


def paired_fields(question, parts):
    """Only route known unambiguous pairs. Never share scope across cohorts."""
    if len(parts) != 2:
        return ()
    scope = extract_transfer_scope(question)
    if (len(scope.grades) != 1 or
            re.search("转出|转回|转系|只看|仅|只根据|学院|保证|一定|不是|除了|分别|能否同时", question)):
        return ()
    fields = []
    for part in parts:
        intents = [
            ("count", bool(re.search(r"(?:几个|多少)(?:专业)?志愿|志愿数量", part))),
            ("weight", asks_weight(part)),
            ("change", bool(re.search(r"(?:网报|网上报名)结束.*改.*志愿", part))),
            ("record", bool(re.search(r"纸质.*成绩材料", part))),
        ]
        found = [name for name, present in intents if present]
        if len(found) != 1:
            return ()
        if found[0] in ("weight", "record") and not re.search(
                r"(?:转入?|报了?|申请|转专业|^)(?:人工智能|计科)", part):
            return ()
        fields.extend(found)
    if set(fields) in ({"count", "weight"}, {"change", "record"}):
        return tuple(fields)
    return ()


def clause(field, row, grade):
    if row.get("topic") != "转专业" or row.get("applicable_grade") != grade:
        return None
    if field in ("weight", "record"):
        if row.get("direction") != "转入" or not any(
                grade in c["grades"] and row.get("source_id") == c["source_id"]
                and "计算机" in c["name"] for c in COLLEGES):
            return None
    elif row.get("publisher") != "教务处":
        return None
    text = row["text"]
    if field == "weight" and "最终转专业成绩" not in text:
        return None
    if field == "record" and "转专业申请表" not in text:
        return None
    matches = CLAUSES[field].findall(text)
    if len(matches) == 1 and (field != "weight" or text.index("最终转专业成绩") < text.index(matches[0])):
        return matches[0]


def cover_fields(ranked, rows, fields, grade):
    """Reserve one slot per missing clause, preserving the order of existing hits."""
    needed = set()
    conflicts = set()
    for field in fields:
        matches = [(h["id"], clause(field, rows[h["id"]], grade)) for h in ranked]
        found = [(key, quote) for key, quote in matches if quote]
        if len({quote for _, quote in found}) > 1:
            conflicts.update(key for key, _ in found)
            continue
        if found:
            needed.add(found[0][0])
    ranked = [h for h in ranked if h["id"] not in conflicts]
    selected = list(ranked[:5])
    for hit in ranked[5:]:
        if hit["id"] in needed:
            index = max(i for i, old in enumerate(selected) if old["id"] not in needed)
            selected[index] = hit
    return selected


def extract(field, hits, grade):
    found = []
    for i, hit in enumerate(hits, 1):
        quote = clause(field, hit["entity"], grade)
        if quote:
            found.append((i, quote))
    if len({quote for _, quote in found}) != 1:
        return dict(supported=False, citation=0, answer="", quote="")
    index, quote = found[0]
    answer = quote
    if field == "weight":
        answer = "最终转专业成绩中，" + quote
    if field == "record":
        answer = "提交申请表时需" + quote
    return dict(supported=True, citation=index, answer=answer, quote=quote)
