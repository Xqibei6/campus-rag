"""Audit a model's proposed citation against the original, one-based hit list."""

import re
import unicodedata

from app.chains.transfer_facts import asks_weight
from app.retrieval.transfer import extract_transfer_scope


def normalize(text):
    """Ignore layout breaks and width variants without joining separate numbers."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"(?<!\d) | (?!\d)", "", " ".join(text.split()))


def _direction_conflict(question, part, quote):
    direction = extract_transfer_scope(part).direction or extract_transfer_scope(question).direction
    if not direction:
        return False
    opposite = "转出" if direction == "转入" else "转入"
    return opposite in quote and direction not in quote


_COUNT = re.compile(r"([一二两三四五六七八九十]+|\d+)(?:个|项)?(?:专业)?志愿")
_DIGITS = dict(zip("一二两三四五六七八九十", "1 2 2 3 4 5 6 7 8 9 10".split(), strict=True))


def _count(text):
    values = _COUNT.findall(text)
    if len(values) == 1:
        return _DIGITS.get(values[0], values[0])


def _check_fact(part, quote, answer):
    """Compare narrowly specified fields. A match is not whole-answer entailment."""
    if asks_weight(part):
        weights = re.findall(r"面试(?:成绩)?占(?:总成绩的?)?(\d+(?:\.\d+)?%)", quote)
        if len(weights) == 1 and re.findall(r"\d+(?:\.\d+)?%", answer) == weights:
            return "weight_match"
        return "weight_mismatch"
    if "志愿" in part and re.search("几个|多少|几项|数量", part):
        value = _count(quote)
        # A short answer is allowed only for this field, never for the quote.
        short = re.fullmatch(r"([一二两三四五六七八九十]|[0-9]+)个[。.]?", answer)
        claimed = _DIGITS.get(short[1], short[1]) if short else _count(answer)
        return "count_match" if value and value == claimed else "count_mismatch"
    if "会议号" in part:
        numbers = re.findall(r"会议号(?:为|是|:)?(\d{3,})", quote)
        if numbers:
            return ("number_match" if len(numbers) == 1 and
                    re.findall(r"\d{3,}", answer) == numbers else "number_mismatch")
        if "通过QQ群通知" in quote and "通过QQ群通知" in answer:
            return "channel_only"
    return "review"


def audit_citation(question, part, draft, hits, sources):
    """Inspect the draft independently of any safer replacement the chain produces."""
    number = draft["citation"]
    present = type(number) is int and 1 <= number <= len(hits)
    check = {"id_exists": present, "quote_match": "unavailable",
             "scope_ok": None, "direction_conflict": None, "fact_check": "unverified"}
    if not present:
        return check

    original = hits[number - 1]["entity"]["text"]
    raw = draft["quote"]
    quote = normalize(raw)
    check["scope_ok"] = number in sources
    if not quote:
        check["quote_match"] = "missing"
    elif raw in original:
        check["quote_match"] = "exact"
    elif quote in normalize(original):
        check["quote_match"] = "normalized"
    else:
        check["quote_match"] = "mismatch"
    if check["quote_match"] in ("exact", "normalized"):
        check["direction_conflict"] = _direction_conflict(question, part, quote)
        if not check["scope_ok"] or check["direction_conflict"]:
            check["fact_check"] = "out_of_scope"
        else:
            check["fact_check"] = _check_fact(part, quote, normalize(draft["answer"]))
    return check
