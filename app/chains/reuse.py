"""Conservative use of already verified evidence across adjacent subquestions."""
import re

from app.chains.citations import audit_citation, normalize
from app.chains.grounding import grams

_PROCEDURE = re.compile(
    r"(?:那|请问|具体|那么|应该|要|该)*(?:(?:怎么|如何)(?:办|做|操作|办理|申请|处理)"
    r"|(?:具体)?(?:流程|步骤)(?:是什么|有哪些))(?:呢|呀|啊)?[?？]?"
)
_SEQUENCE = re.compile(r"(?:首先|先|第一步).{2,90}?(?:然后|接着|再|之后|第二步).{2,90}")


def reconcile(question, parts, hits, sources):
    """Do not use a restriction on one alternative to settle a combined case."""
    for part in parts:
        if (part["reason"] == "source_excerpt"
                and re.search("同时|二者兼|两者都|一并", part["question"])
                and re.match(r"^(?:仅|只)(?!需|要)", part["text"])
                and not re.search("同时|兼|一并", part["text"])):
            part.update(supported=False, citation=0, reason="different_condition",
                        text="该条款只说明单一情形，无法核实合并情形。")
    share_evidence(question, parts, hits, sources)


def _missing_ref(part, draft, source, n, sources):
    """A missing pointer can reuse only the immediately preceding verified clause."""
    quote = draft["quote"].strip()
    answer = draft["answer"].strip().rstrip("。")
    if (len(source) < 12 or source not in quote or len(answer) < 2
            or re.search(r"另一个|其他|不同|改为|换成|如果|假如|第.{1,4}届|\d", part)):
        return False
    if [i for i, text in sources.items() if quote in text] != [n] or sources[n].count(quote) != 1:
        return False
    # Require an exact claim anchored to the question, or an exact shared clause
    # and a common multi-character subject. Only the source is displayed.
    if len(answer) >= 8 and answer in source and grams(answer) & grams(part):
        return True
    return quote == source and any(word in source and word in answer
                                   for word in re.findall(r"(?=([一-鿿]{4}))", part))


def share_evidence(question, parts, hits, sources):
    for previous, item in zip(parts, parts[1:]):
        if previous["reason"] != "source_excerpt" or item["reason"] != "unverified_quote":
            continue
        source, n = previous["text"], previous["citation"]
        draft = item["draft"]
        if not draft["supported"]:
            continue
        if draft["citation"] == 0:
            if not _missing_ref(item["question"], draft, source, n, sources):
                continue
            reason = "shared_clause"
        else:
            if (draft["citation"] != n or item["draft_audit"]["quote_match"] != "mismatch"
                    or not _PROCEDURE.fullmatch(item["question"])
                    or not grams(previous["question"]).intersection(grams(source))):
                continue
            steps = _SEQUENCE.findall(normalize(source))
            if len(steps) != 1 or len(steps[0]) < 12 or steps[0].rstrip("。") not in normalize(draft["quote"]):
                continue
            reason = "shared_steps"
        checked = audit_citation(question, item["question"],
                                 dict(draft, quote=source, answer=source, citation=n), hits, sources)
        if checked["quote_match"] == "exact" and checked["fact_check"] == "review":
            item.update(supported=True, citation=n, text=source, source_audit=checked,
                        reason=reason)


def render_parts(parts):
    """Merge duplicate excerpts only if a single displayed span contains all of them."""
    lines, refs = [], []
    for part in parts:
        prefix = part["question"] + "\n" if len(parts) > 1 else ""
        ref = part["citation"]
        if ref:
            refs.append(ref)
        lines.append(prefix + part["text"] + (f" [{ref}]" if ref else ""))
    if (len(parts) > 1 and all(p["reason"] in {"source_excerpt", "shared_steps", "shared_clause"} for p in parts)
            and len(set(refs)) == 1):
        longest = max((p["text"] for p in parts), key=len)
        if all(p["text"] in longest for p in parts):
            lines = [f"{longest} [{refs[0]}]"]
    return "\n".join(lines), list(dict.fromkeys(refs))
