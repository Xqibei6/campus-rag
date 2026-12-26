"""Explicitly scoped to transfer questions. A publisher is only a proxy for scope."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

CONFIG = json.loads((Path(__file__).resolve().parents[2] / "configs/transfer_colleges.json")
                    .read_text(encoding="utf-8"))
GENERAL = tuple(CONFIG["general_publishers"])
COLLEGES = CONFIG["colleges"]
GRADE_GROUP = re.compile(r"(?<!\d)(?:20\d{2}[、和与及,或/])*20\d{2}级")
DIRECTIONS = {"转入": ("转入", "转进", "转到"), "转出": ("转出",)}


@dataclass(frozen=True)
class TransferScope:
    grades: tuple[int, ...] = ()
    direction: str | None = None
    college: str | None = None
    preferred: tuple[str, ...] = ()

    def conditions(self):
        if self.grades:
            yield "applicable_grade", self.grades
        if self.direction:
            yield "direction", (self.direction,)
        if self.college:
            yield "publisher", (self.college, *GENERAL)

    def matches(self, row):
        return all(row.get(field) is None or row[field] in values
                   for field, values in self.conditions())

    def expression(self):
        parts, params = [], {}
        for field, values in self.conditions():
            parts.append(f"({field} in {{{field}}} or {field} is null)")
            params[field] = list(values)
        return " and ".join(parts), params


def extract_transfer_scope(question: str) -> TransferScope:
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    if not text:
        raise ValueError("问题为空")
    grades = tuple(sorted({int(year) for group in GRADE_GROUP.findall(text)
                           for year in re.findall(r"20\d{2}", group)}))
    directions = [key for key, words in DIRECTIONS.items() if any(w in text for w in words)]
    direction = directions[0] if len(directions) == 1 else None
    # Avoid imposing one direction on a return transfer or a negated question.
    if any(w in text for w in ("不是", "并非", "不想", "除了")):
        return TransferScope()
    ambiguous = "转回" in text or text.count("学院") > 1
    if ambiguous:
        direction = None
    exact = [c for c in COLLEGES if c["name"] in text]
    # Multiple colleges or unverified historical names must not exclude evidence.
    if (len(exact) == 1 and text.count("学院") == 1 and not ambiguous
            and len(grades) == 1 and grades[0] in exact[0]["grades"]):
        return TransferScope(grades, direction, exact[0]["name"])
    hints = tuple(c["name"] for c in COLLEGES
                  if c["name"] in text or any(alias in text for alias in c["hints"]))
    return TransferScope(grades, direction, preferred=hints)


def prefer_college(ranked, rows, scope, *, bonus=0.25):
    """Trial logit bonus for a plausible college. Never penalize missing labels."""
    adjusted = []
    for h in ranked:
        row = rows[h["id"]]
        boost = bonus if row.get("publisher") in scope.preferred else 0
        adjusted.append(dict(h, scope_score=h["rerank_score"] + boost))
    adjusted.sort(key=lambda h: -h["scope_score"])
    return adjusted


def select_transfer_hits(ranked, rows, scope, *, top_k=5, fallback=None):
    """Filter after ranking. If short, retry with a constrained search, never pad."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k 必须为正整数")
    valid = [h for h in ranked if scope.matches(rows[h["id"]])]
    retried = len(valid) < top_k and fallback is not None
    if retried:
        retry = [h for h in fallback() if scope.matches(rows[h["id"]])]
        if len(retry) > len(valid):
            valid = retry
    return {"hits": prefer_college(valid, rows, scope)[:top_k], "retried": retried}
