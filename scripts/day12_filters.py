"""Compare transfer filters on development queries, using read-only Milvus search."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from pymilvus import MilvusClient

from app.ingestion.import_snapshot import active_collection, load_rows, matches
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder
from app.retrieval.hybrid import build_hybrid
from app.retrieval.milvus_store import LIVE, URI
from app.retrieval.rerank import CrossEncoder, rerank
from app.retrieval.search import search_chunks
from app.retrieval.transfer import (
    COLLEGES, TransferScope, extract_transfer_scope, select_transfer_hits,
)
from evaluation.retrieval import by_id, check_annotations, development, first_ranks, read, summarize

DATA = Path("data/processed")


def retrieve(question, vector, scope, client, lexical, rows, scorer):
    allowed = {key for key, row in rows.items() if scope.matches(row)}
    chain = build_hybrid(
        lambda q, k: search_chunks(client, vector, k, filters=scope),
        lambda q, k: lexical.search(q, k, allowed_ids=allowed),
    )
    pool = chain.invoke(question)["candidates"]
    if any(h["id"] not in allowed for h in pool):
        raise RuntimeError("双路检索返回范围外候选")
    result = rerank(question, pool, rows, scorer, candidate_k=12)
    return pool, result["candidates"]


def evaluate(cases, client, rows, chunks):
    encoder, scorer = DenseEncoder(device="cuda"), CrossEncoder(device="cuda")
    lexical = BM25Index(rows.values())
    results = []
    for case in cases:
        q = case["question"]
        scope = extract_transfer_scope(q)
        vector = encoder.encode([q])[0]
        raw_pool, base = retrieve(q, vector, TransferScope(), client, lexical, rows, scorer)
        pool, pre = retrieve(q, vector, scope, client, lexical, rows, scorer)
        post = [h for h in base if scope.matches(rows[h["id"]])]
        combined = select_transfer_hits(pre, rows, scope)
        retry = select_transfer_hits(base, rows, scope, fallback=lambda: pre)
        variants = {"base": base, "post": post, "pre": pre, "combined": combined["hits"],
                    "post_retry": retry["hits"]}
        record = {"id": case["id"], "action": case["expected_action"],
                  "scope": asdict(scope), "retried": retry["retried"],
                  "base_pool": raw_pool, "filtered_pool": pool, "variants": {}}
        for name, hits in variants.items():
            ids = [h["id"] for h in hits[:5]]
            record["variants"][name] = {
                "ids": ids,
                "ranks": first_ranks(case["spans"], [chunks[key] for key in ids]),
                "conflicts": sum(not scope.matches(rows[key]) for key in ids),
            }
        results.append(record)
        print(case["id"], [v["ranks"] for v in record["variants"].values()],
              "retry" if retry["retried"] else "", flush=True)
    return results


def main():
    cases = [q for q in development() if q["id"].startswith("T")]
    check_annotations(cases, read(DATA / "documents.jsonl"))
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    rows = by_id(load_rows(), "chunk_id")
    for c in COLLEGES:
        if not any(r["source_id"] == c["source_id"] and r["publisher"] == c["name"]
                   and r["applicable_grade"] in c["grades"] for r in rows.values()):
            raise ValueError("学院映射与已核实来源不匹配")
    client = MilvusClient(uri=URI, timeout=8)
    try:
        collection = active_collection(client, LIVE)
        if not collection or not matches(client, LIVE, list(rows.values())):
            raise RuntimeError("Milvus 快照不一致")
        results = evaluate(cases, client, rows, chunks)
        if active_collection(client, LIVE) != collection:
            raise RuntimeError("评测期间集合变化")
    finally:
        client.close()
    summary = {}
    for name in results[0]["variants"]:
        items = [dict(id=r["id"], action=r["action"], **r["variants"][name]) for r in results]
        summary[name] = summarize(items, (1, 5))
        print(name, summary[name]["metrics"]["5"], "short", sum(len(x["ids"]) < 5 for x in items))
    folder = DATA / "day12"
    folder.mkdir(exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("filters_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x") as f:
        json.dump({"collection": collection, "summary": summary, "results": results},
                  f, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
