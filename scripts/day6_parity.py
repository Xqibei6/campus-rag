"""Read-only comparison of the live Milvus alias with the Day 5 NumPy snapshot."""

import json
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient

from app.ingestion.import_snapshot import active_collection, load_rows, matches
from app.retrieval.milvus_store import LIVE, URI
from app.retrieval.search import search_chunks

DENSE = Path("data/processed/day5_dense")
K = 5
ATOL = 1e-5


def compare_hits(reference, hits, rows):
    """Require the same IDs, with ordering differences only inside numerical ties."""
    expected = [r["chunk_id"] for r in reference]
    actual = [h["id"] for h in hits]
    if not expected or len(set(expected)) != len(expected) or sorted(expected) != sorted(actual):
        raise ValueError("候选 ID 集合不同或重复，请检查截断边界和漏召回")
    scores = {r["chunk_id"]: r["score"] for r in reference}
    errors = []
    swaps = []
    for rank, (key, hit) in enumerate(zip(expected, hits, strict=True), 1):
        found = hit["id"]
        row = rows[found]
        for field in ("text", "source_id", "citation"):
            if hit["entity"][field] != row[field]:
                raise ValueError(f"{found} 的 {field} 与原始记录不一致")
        error = abs(float(hit["distance"]) - scores[found])
        if not error <= ATOL:
            raise ValueError(f"{found} 的分数偏差过大")
        errors.append(error)
        if key != found:
            if abs(scores[key] - scores[found]) > ATOL:
                raise ValueError(f"第 {rank} 名出现非同分换位")
            swaps.append({"rank": rank, "same_text": rows[key]["text"] == row["text"]})
    return {"ids": actual, "scores": [float(h["distance"]) for h in hits],
            "swaps": swaps, "max_error": max(errors)}


def verify(client):
    rows = load_rows()
    collection = active_collection(client, LIVE)
    if not collection or not matches(client, LIVE, rows):
        raise RuntimeError("别名缺失或正式库与本地快照不一致")
    by_id = {r["chunk_id"]: r for r in rows}
    cases = json.loads((DENSE / "top5.json").read_text(encoding="utf-8"))
    with np.load(DENSE / "vectors.npz", allow_pickle=False) as data:
        qids, queries = data["query_ids"].tolist(), data["queries"]
    if not qids or qids != [c["id"] for c in cases] or len(qids) != len(set(qids)):
        raise ValueError("问题 ID 不匹配或重复")
    results = {}
    for case, query in zip(cases, queries, strict=True):
        if len(case["hits"]) != K:
            raise ValueError("Day 5 基线缺少候选")
        hits = search_chunks(client, query, K)
        try:
            results[case["id"]] = compare_hits(case["hits"], hits, by_id)
        except ValueError as exc:
            raise ValueError(f"{case['id']} 对照失败：{exc}") from exc
    if active_collection(client, LIVE) != collection:
        raise RuntimeError("读端别名在对照过程中发生变化")
    return {"collection": collection, "rows": len(rows), "queries": results}


def main():
    client = MilvusClient(uri=URI, timeout=8)
    try:
        report = verify(client)
    finally:
        client.close()
    cases = report["queries"]
    swaps = {qid: result["swaps"] for qid, result in cases.items() if result["swaps"]}
    print(report["collection"], report["rows"], "条，Top 5 集合一致", len(cases),
          "题，顺序一致", len(cases) - len(swaps), "题")
    print("换位", swaps, "按 ID 最大分差", max(r["max_error"] for r in cases.values()))
    Path("logs").mkdir(exist_ok=True)
    Path("logs/day6-parity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
