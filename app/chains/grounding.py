"""Use complete source clauses when a free-form draft lacks a field verifier."""
from datetime import datetime
import re
import unicodedata

from app.chains.citations import normalize


def grams(text):
    return set(re.findall(r"(?=([一-鿿]{2}))", text))


def sentences(text):
    return [s.strip() for s in re.findall(r"[^。！？\n]+[。！？]?", text) if s.strip()]


def excerpt(text, quote):
    """Locate a unique continuous span, keeping actual source punctuation and offsets."""
    def compact(s):
        return normalize(s).translate(str.maketrans("‘’", "“”"))

    needle = compact(quote).rstrip("。")
    if needle.startswith("(") and needle.endswith(")."):
        needle = needle[:-1]
    if not needle:
        return None
    if needle.startswith("(") and needle.endswith(")"):
        needle = needle[1:-1]
    core = needle.rstrip("。,;!?")
    if not core or (len(core) < 6 and compact(quote) not in compact(text)):
        return None
    # Compare whole normalized strings, never numbers or negations in isolation.
    hay = compact(text)
    if hay.find(core) < 0 or hay.find(core) != hay.rfind(core):
        return None
    pos = hay.index(core)
    end = pos + len(core)
    if pos and core[0].isdigit() and hay[pos - 1].isdigit():
        return None
    if end < len(hay) and core[-1].isdigit() and hay[end].isdigit():
        return None
    if compact(quote) not in hay and end < len(hay) and hay[end] not in "。,;!?)":
        return None
    # Offsets are safe only when normalization preserves the compact length.
    offsets = []
    for i, char in enumerate(text):
        offsets.extend([i] * len(unicodedata.normalize("NFKC", char).strip()))
    if len(offsets) != len(hay):
        return None
    a, b = offsets[pos], offsets[end - 1] + 1
    left = max(text.rfind(c, 0, a) for c in "。！？\n") + 1
    right = re.search(r"[。！？\n]", text[b:])
    stop = b + right.end() if right else len(text)
    span = text[left:stop].strip()
    if core not in compact(span):
        return None
    return span


def _other_chunk(n, quote, hits, sources):
    """Only relocate intact quotes inside the cited document, never across policies."""
    doc = hits[n - 1]["entity"].get("doc_id")
    if not doc or len(normalize(quote)) < 12 or quote in sources[n]:
        return None
    matches = [(i, text) for i, text in sources.items()
               if hits[i - 1]["entity"].get("doc_id") == doc and quote in text]
    if len(matches) == 1:
        i, text = matches[0]
        span = excerpt(text, quote)
        if span:
            return i, span


# Match list markers only at the start of a line. Decimal values are content.
_MARKER = re.compile(r"^(?:\([一二三四五六七八九十0-9]+\)|\d+\.(?!\d))(?=[一-鿿])")


def _restore_lines(text, quote, question):
    """Restore a continuous original span. Never concatenate model-selected lines."""
    lines = text.splitlines(keepends=True)
    parts = [normalize(s) for s in quote.splitlines() if s.strip()]
    if not parts or (len(parts) == 1 and not _MARKER.match(parts[0])):
        return None
    positions = []
    for part in parts:
        matches = [i for i, line in enumerate(lines) if normalize(line) == part]
        if not matches:
            body = _MARKER.sub("", part)
            if re.search(r"第.{1,4}[条款项点]|编号|序号", question):
                return None
            if len(body) < 8 and not (len(parts) >= 2 and body.endswith(";")):
                return None
            if len(parts) == 1 and len(body) >= 16:
                # A numbered paragraph may contain layout breaks. The full
                # body must still match, starting just after a source marker.
                full = excerpt(text, _MARKER.sub("", quote.translate(
                    str.maketrans("（）", "()"))).strip())
                if full and "\n" in full and _MARKER.match(normalize(full)) and (
                        _MARKER.sub("", normalize(full)) == body and len(full) <= 400):
                    return full
            matches = [i for i, line in enumerate(lines)
                       if _MARKER.match(normalize(line))
                       and _MARKER.sub("", normalize(line)) == body]
        if len(matches) != 1 or (positions and matches[0] <= positions[-1]):
            return None
        positions.append(matches[0])
    start = positions[0]
    # A bare enumerated item can mean the opposite under a prohibitive heading.
    if _MARKER.match(normalize(lines[start])):
        header = start - 1
        while (header >= 0 and _MARKER.match(normalize(lines[header]))
               and not lines[header].rstrip().endswith(("：", ":"))):
            header -= 1
        if header >= 0 and lines[header].rstrip().endswith(("：", ":")):
            start = header
    span = "".join(lines[start:positions[-1] + 1]).strip()
    if len(span) <= 400:
        return span


def _restore_sentences(text, quote):
    """Require every sentence verbatim and in order, including all intervening text."""
    parts = sentences(quote)
    if len(parts) < 2 or any(len(p) < 8 or not p.endswith("。") for p in parts):
        return None
    original = sentences(text)
    if any(original.count(p) != 1 or text.count(p) != 1 for p in parts):
        return None
    starts = [text.index(p) for p in parts]
    if starts != sorted(set(starts)):
        return None
    span = text[starts[0]:starts[-1] + len(parts[-1])]
    if len(span) <= 400:
        return span


def select_sentence(part, answer, quote, text):
    """Use a unique sentence as a unit when the model paraphrased its citation.

    Require the complete proposed answer verbatim and an independent topical
    anchor in the cited text. The selected source, not the claim, is returned.
    """
    if len(answer) < 8 or text.count(answer) != 1 or not grams(part):
        return None
    candidates = [s for s in sentences(text) if answer in s and s.endswith("。")
                  and grams(part) & grams(s) and len(grams(s) & grams(quote)) >= 4]
    if len(candidates) != 1:
        return None
    sentence = candidates[0]
    # A mismatch in quantities, prohibitions or qualifications is not a layout error.
    facts = r"\d+(?:\.\d+)?%?|不得|不能|不允许|不超过|禁止|仅限|除外|必须|无需"
    if re.findall(facts, normalize(quote)) != re.findall(facts, normalize(sentence)):
        return None
    if _MARKER.match(normalize(sentence)) or re.search("第.{1,4}[条款项点]", part):
        return None
    return sentence


def grounded(part, draft, hits, sources, audit):
    """Return a source span, never a loosely matched model paraphrase."""
    n = draft["citation"]
    if (not draft["supported"] or type(n) is not int or n not in sources
            or not audit or audit["direction_conflict"] or not audit["scope_ok"]):
        return None
    quote = draft["quote"]
    answer = draft["answer"].strip().rstrip("。")
    if not answer or not quote.strip() or re.search("无法确定|无法确认|无法判断", answer):
        return None
    span = excerpt(sources[n], quote)
    if span is None and audit["quote_match"] == "mismatch":
        recovered = _other_chunk(n, quote, hits, sources)
        if recovered:
            n, span = recovered
        else:
            span = (_restore_lines(sources[n], quote, part)
                    or _restore_sentences(sources[n], quote))
    if span is None and audit["quote_match"] == "mismatch":
        span = select_sentence(part, answer, quote, sources[n])
    if span is None:
        # Rendered headings can replace a line break with a colon. Verify both
        # lines, including their adjacency, before extracting the body.
        header, sep, body = quote.partition("：")
        lines = sources[n].splitlines()
        positions = [i for i, line in enumerate(lines[:-1])
                     if sep and len(header) >= 3 and line.endswith(header)
                     and normalize(lines[i + 1]) == normalize(body)]
        if len(positions) != 1:
            return None
        span = lines[positions[0] + 1]
    # A template heading or signature can be genuine yet irrelevant. Require
    # a unique full sentence in the same document containing answer and query terms.
    doc = hits[n - 1]["entity"].get("doc_id")
    terms = grams(part)
    units = re.findall(r"(?:几|多少|[一二三四五六七八九十两0-9]+个?)([人天次份件名])", part)
    quantity = any(re.search(r"\d+(?:[-~至到]\d+)?" + unit, normalize(span))
                   for unit in units)
    # Short follow-ups often use different wording from the policy.
    shared = any(term in span for term in re.findall(r"(?=([一-鿿]{5}))", answer))
    values = re.findall(r"(?<![\d.])\d+(?:\.\d+)?[%分天人件次份名]", normalize(answer))
    numeric = ("多少" in part and values and
               all(re.search(r"(?<![\d.])" + re.escape(v), normalize(span)) for v in values))
    if (not terms.intersection(grams(span)) and normalize(answer) not in normalize(span)
            and not (quantity or shared or numeric)):
        if not doc or len(answer) < 5 or audit["quote_match"] == "mismatch":
            return None
        candidates = {(i, s) for i, text in sources.items()
                      if hits[i - 1]["entity"].get("doc_id") == doc
                      for s in sentences(text)
                      if answer in s and terms.intersection(grams(s)) and s.endswith("。")}
        if len(candidates) == 1:
            n, span = candidates.pop()
        else:
            return None
    if audit["quote_match"] == "mismatch" and not (terms.intersection(grams(span)) or shared):
        return None
    return n, span


def table_row(part, draft, text):
    """A skipped row is not a quote. Accept only a complete selected field row."""
    rows = text.splitlines()
    tail = draft["quote"].strip().splitlines()[-1:]
    if not tail or rows.count(tail[0]) != 1 or not draft["supported"]:
        return None
    fields = re.findall(r"(?:^|[，,])[^，,:：]+[:：]([^，,]+)", tail[0])
    if (len(fields) == 2 and len(fields[0]) >= 2 and fields[0] in part
            and fields[1] == draft["answer"].strip().rstrip("。")
            and re.search(r"\d", fields[1])):
        return tail[0]


# Compare two explicitly timed events only when both have unambiguous evidence.
_DATE_TIME = re.compile(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日(上午|下午|晚上)?(\d{1,2})[:：](\d{2})")
_END = re.compile("截止|结束|关闭|停止|终止|关门")
_START = re.compile("开放|开始|开启|开门|启动")


def comparison_sides(question):
    if not re.search(r"同一(?:个)?(?:时间|时刻)|时间(?:是否)?(?:相同|一样|一致)", question):
        return None
    sides = re.split(r"和|与|及", re.split(r"[，,]", question)[-1])
    if len(sides) != 2:
        return None
    if all(bool(_START.search(side)) != bool(_END.search(side)) for side in sides):
        return sides


def timed_pair(question, sources, hits):
    sides = comparison_sides(question)
    if not sides:
        return None
    events = []
    for side in sides:
        kind = _END if _END.search(side) else _START
        words = grams(kind.sub("", side)) - grams("同一个时间时刻相同是否一样一致")
        matches = {}
        for i, text in sources.items():
            doc = hits[i - 1]["entity"].get("doc_id")
            if not doc:
                continue
            for line in sentences(text):
                stamps = _DATE_TIME.findall(line)
                if not kind.search(line) or not words.intersection(grams(line)):
                    continue
                if len(stamps) > 1:
                    return None
                if not stamps or (_START if kind is _END else _END).search(line):
                    continue
                year, month, day, period, hour, minute = stamps[0]
                h = int(hour)
                if period == "上午" and h >= 12:
                    return None
                if period in ("下午", "晚上") and h < 12:
                    h += 12
                if h > 23 or int(minute) > 59 or re.search("原定|取消|暂缓|变更|推迟", line):
                    return None
                try:
                    stamp = (year, datetime(int(year or 2000), int(month), int(day), h, int(minute)))
                except ValueError:
                    return None
                matches.setdefault((doc, line), (i, stamp, words & grams(line)))
        # Reject ties. A generic subject may occur in both clauses, so retain
        # only matches that are not strict subsets of a more specific one.
        matches = {k: v for k, v in matches.items()
                   if not any(v[2] < other[2] for other in matches.values())}
        if len(matches) != 1:
            return None
        (doc, line), (i, stamp, _) = matches.popitem()
        events.append((doc, line, i, stamp))
    a, b = events
    if a[0] != b[0] or a[1] == b[1] or a[3][0] != b[3][0]:
        return None
    verdict = "时间相同。" if a[3] == b[3] else "时间不同。"
    return {"action": "answer", "route": "time_comparison",
            "answer": verdict + "\n" + "\n".join(f"{line} [{i}]" for _, line, i, _ in events),
            "citations": list(dict.fromkeys(e[2] for e in events)),
            "parts": [dict(text=line, citation=i, supported=True, reason="dated_event")
                      for _, line, i, _ in events]}


def event_name(question):
    """Restrict an explicitly named event, never infer an event from a generic topic."""
    names = set(re.findall(
        r"(?:全国|全省|全校|国际)[一-鿿]{3,24}?(?:竞赛|大赛|比赛)", question
    ))
    if len(names) == 1:
        return names.pop()


def ambiguous_limit(part, span):
    """Two adjacent inclusive bands can assign different rules to the same endpoint."""
    for number, unit in re.findall(r"(?<![\d.])(\d+)(天|人|次|小时|分|件)", normalize(part)):
        value = re.escape(number + unit)
        left = rf"(?<![\d.]){value}(?:以内|以下|及以下)[,:]([^;。]+)"
        right = rf"(?<![\d.]){number}(?:{unit})?[-~至到]\d+{unit}[,:]([^;。]+)"
        text = normalize(span)
        a, b = re.search(left, text), re.search(right, text)
        if a and b and a[1] != b[1]:
            return True
    return False
