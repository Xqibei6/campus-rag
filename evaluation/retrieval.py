"""Evidence-level retrieval evaluation with character offsets in normalized documents."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import unicodedata

ROOT = Path("evaluation/datasets")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def by_id(rows, field="id"):
    index = {row[field]: row for row in rows}
    if not index or len(index) != len(rows):
        raise ValueError(f"空数据或重复 {field}")
    return index


def development(root=ROOT):
    """Only development files can enter the tuning loop."""
    base = by_id([q for path in sorted(root.glob("sdufe_*seed.jsonl")) for q in read(path)])
    gold = by_id(read(root / "day8_gold.jsonl"))
    if base.keys() != gold.keys():
        raise ValueError("开发题与证据标注不匹配")
    return [{**base[qid], **gold[qid]} for qid in sorted(base)]


def check_split(dev, reserved):
    """Offline manifest audit only. Never pass held-out questions to a retriever."""
    def keys(rows):
        result = set()
        for row in rows:
            text = unicodedata.normalize("NFKC", row["question"]).casefold()
            result.add(("question", "".join(c for c in text if c.isalnum())))
            result.add(("group", row["group"]))
            result.update(("source", s["source_id"]) for s in row["spans"])
            result.update(("url", s["url"]) for s in row["evidence"])
        return result

    by_id(dev + reserved)
    if not dev or not reserved or keys(dev) & keys(reserved):
        raise ValueError("划分为空或来源、意图组、问法跨集合重复")


def check_annotations(cases, documents):
    docs = by_id(documents, "doc_id")
    texts = normalized_texts(documents)
    for q in cases:
        spans = q["spans"]
        if not spans or not q["group"] or q["expected_action"] not in {"answer", "clarify", "insufficient"}:
            raise ValueError(f"{q['id']} 缺少标注或动作无效")
        keys = {(s["doc_id"], s["start"], s["end"]) for s in spans}
        if len(keys) != len(spans):
            raise ValueError(f"{q['id']} 重复证据")
        urls = set()
        for s in spans:
            doc = docs.get(s["doc_id"])
            if not doc or doc["source_id"] != s["source_id"]:
                raise ValueError(f"{q['id']} 来源不一致")
            urls.add(doc["url"])
            text = texts[s["doc_id"]]
            lo, hi = s["start"], s["end"]
            if not (0 <= lo < hi <= len(text)) or sha256(text[lo:hi].encode()).hexdigest() != s["span_sha256"]:
                raise ValueError(f"{q['id']} 原文或坐标变化，请复核标注")
        if urls != {ref["url"] for ref in q["evidence"]}:
            raise ValueError(f"{q['id']} 参考链接与标注文档不一致")


def normalized_texts(documents):
    return {key: "\n".join(b["text"] for b in d["blocks"])
            for key, d in by_id(documents, "doc_id").items()}


def first_ranks(spans, ranked):
    """First 1-based rank fully containing each distinct required evidence span."""
    if not spans:
        raise ValueError("无正证据的题应单独评估")
    ranks = []
    for s in spans:
        ranks.append(next((
            i for i, c in enumerate(ranked, 1)
            if c["doc_id"] == s["doc_id"] and c["start"] <= s["start"] and c["end"] >= s["end"]
        ), None))
    return ranks


def other_occurrences(spans, ranked, texts):
    """Diagnostic only. A literal match at another location may have a different scope."""
    matches = []
    for i, span in enumerate(spans, 1):
        fragment = texts[span["doc_id"]][span["start"]:span["end"]]
        for rank, chunk in enumerate(ranked, 1):
            if fragment in chunk["text"] and first_ranks([span], [chunk]) == [None]:
                matches.append({"evidence": i, "rank": rank})
    return matches


def score(ranks, k):
    if type(k) is not int or k < 1 or not ranks:
        raise ValueError("需要正整数 K 和非空证据列表")
    found = [r for r in ranks if r is not None and r <= k]
    return {"hit": int(bool(found)), "recall": len(found) / len(ranks),
            "rr": 1 / min(found) if found else 0}


def summarize(results, ks=(1, 3, 5, 20)):
    by_id(results)
    direct = [item for item in results if item["action"] == "answer"]
    if not direct:
        raise ValueError("缺少可直接回答的样本")
    report = {"actions": dict(Counter(item["action"] for item in results)), "metrics": {}}
    for k in ks:
        scores = [score(item["ranks"], k) for item in direct]
        report["metrics"][str(k)] = {
            "hit_rate": mean(s["hit"] for s in scores),
            "recall": mean(s["recall"] for s in scores),
            "mrr": mean(s["rr"] for s in scores),
            "complete": sum(s["recall"] == 1 for s in scores),
        }
    return report
