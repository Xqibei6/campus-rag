"""Compare manually supplied transfer-policy filters on fixed Day 5 queries."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient

from app.ingestion.import_snapshot import active_collection, load_rows
from app.retrieval.milvus_store import LIVE, METRIC, URI
from app.retrieval.search import MetadataFilter, search_chunks

DATA = Path("data/processed")
TOPIC = "转专业"
K = 5
# Evidence labels are checked after ranking. No target IDs enter a search.
EVIDENCE = {
    "转入25": ("cs-transfer-2025", "8月24日16:00前"),
    "转出25": ("cs-transfer-2025", "8月24日）12:00前"),
    "电子版": ("cs-transfer-2025", "成绩单电子版材料"),
    "转入23": ("cs-transfer-2023", "8月27日16:00前"),
    "网报23": ("cs-transfer-2023", "7月7日23：59分"),
    "修改志愿": ("jwc-transfer-2025", "一律不得修改"),
    "成绩材料": ("cs-transfer-2025", "第一学年学习成绩单"),
}
CASES = {
    "T01": ((2025,), "转入", ["转入25"]),
    "T02": ((2025,), "转出", ["转出25"]),
    "T07": ((2025,), "转入", ["电子版"]),
    "T08": ((2023, 2025), "转入", ["转入23", "转入25"]),
    "T09": ((2025,), "转入", ["修改志愿", "成绩材料"]),
    "T12": ((2023,), "转入", ["网报23"]),
}


def evidence_ids(rows):
    targets = {}
    for label, (source, marker) in EVIDENCE.items():
        ids = [r["chunk_id"] for r in rows if r["source_id"] == source and marker in r["text"]]
        if len(ids) != 1:
            raise ValueError(f"{label} 匹配 {len(ids)} 块，请复核标注")
        targets[label] = ids[0]
    return targets


def eligible(row, f):
    return (
        (not f.topic or row["topic"] == f.topic)
        and (not f.direction or row["direction"] == f.direction)
        and (not f.publisher or row["publisher"] == f.publisher)
        and (not f.grades or row["applicable_grade"] is None
             or row["applicable_grade"] in f.grades)
    )


def compare(client, query, rows, targets, filters, k=K):
    # Build the candidate set independently of the server expression.
    allowed = {r["chunk_id"]: r for r in rows if eligible(r, filters)}
    hits = search_chunks(client, query, k, filters=filters)
    ids = [h["id"] for h in hits]
    if len(ids) != min(k, len(allowed)) or len(set(ids)) != len(ids):
        raise ValueError("返回数量异常或出现重复主键")
    if not set(ids) <= allowed.keys():
        raise ValueError("命中不符合指定条件的片段")
    scores = {key: float(np.dot(row["embedding"], query)) for key, row in allowed.items()}
    expected = sorted(scores.values(), reverse=True)[:k]
    for hit, score in zip(hits, expected, strict=True):
        np.testing.assert_allclose(
            [hit["distance"], scores[hit["id"]]], score, atol=1e-5, rtol=0
        )
    ranks = {label: ids.index(key) + 1 if key in ids else None for label, key in targets.items()}
    return {
        "k": k, "filters": asdict(filters), "eligible": len(allowed), "ranks": ranks,
        "excluded": [label for label, key in targets.items() if key not in allowed],
        "hits": [{"id": h["id"], "score": h["distance"],
                  "source": h["entity"]["source_id"]} for h in hits],
    }


def main():
    rows = load_rows()
    gold = evidence_ids(rows)
    with np.load(DATA / "day5_dense/vectors.npz", allow_pickle=False) as data:
        queries = dict(zip(data["query_ids"].tolist(), data["queries"], strict=True))
    client = MilvusClient(uri=URI, timeout=8)
    try:
        current = active_collection(client, LIVE)
        output = {"collection": current, "metric": METRIC, "k": K, "targets": gold, "cases": {}}
        for qid, (grades, direction, labels) in CASES.items():
            targets = {label: gold[label] for label in labels}
            variants = {
                "none": MetadataFilter(),
                "grade": MetadataFilter(grades=grades),
                "topic": MetadataFilter(topic=TOPIC),
                "both": MetadataFilter(topic=TOPIC, grades=grades),
                "strict_direction": MetadataFilter(topic=TOPIC, grades=grades, direction=direction),
            }
            if qid == "T08":
                variants["wrong_single_grade"] = MetadataFilter(topic=TOPIC, grades=(2025,))
            runs = {key: compare(client, queries[qid], rows, targets, f)
                    for key, f in variants.items()}
            if qid == "T09":
                for variant in ("none", "both", "strict_direction"):
                    runs[variant + "_k20"] = compare(
                        client, queries[qid], rows, targets, variants[variant], k=20
                    )
            output["cases"][qid] = runs
            print(qid, {key: (r["eligible"], r["ranks"], r["excluded"]) for key, r in runs.items()})
        if active_collection(client, LIVE) != current:
            raise RuntimeError("对照期间集合已切换，请重新运行")
    finally:
        client.close()
    (DATA / "day6_filters.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
