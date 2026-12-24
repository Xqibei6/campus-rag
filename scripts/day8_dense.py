"""Measure only the Day 8 development split. No generation or holdout inference."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from pymilvus import MilvusClient

from app.ingestion.import_snapshot import active_collection, load_rows, matches
from app.retrieval.embedding import DenseEncoder, REVISION
from app.retrieval.milvus_store import LIVE, URI
from app.retrieval.search import search_chunks
from evaluation.retrieval import (
    check_annotations, development, first_ranks, normalized_texts, other_occurrences, read, summarize,
)

DATA = Path("data/processed")
LIMIT = 20


def evaluate(client, encoder, cases, chunks, texts):
    results = []
    for q in cases:
        begin = perf_counter()
        vector = encoder.encode([q["question"]])[0]
        hits = search_chunks(client, vector, LIMIT)
        duration = (perf_counter() - begin) * 1000
        ids = [hit["id"] for hit in hits]
        if len(ids) != min(LIMIT, len(chunks)) or len(set(ids)) != len(ids):
            raise RuntimeError("基线候选数量异常或含重复主键")
        ranked = [chunks[key] for key in ids]
        results.append({
            "id": q["id"], "action": q["expected_action"], "elapsed_ms": duration,
            "ranks": first_ranks(q["spans"], ranked), "ids": ids,
            "other_occurrences": other_occurrences(q["spans"], ranked, texts),
            "scores": [h["distance"] for h in hits],
        })
    return results


def main():
    cases = development()
    documents = read(DATA / "documents.jsonl")
    check_annotations(cases, documents)
    rows = load_rows()
    chunks = {c["chunk_id"]: c for c in read(DATA / "chunks.jsonl")}
    client = MilvusClient(uri=URI, timeout=8)
    try:
        collection = active_collection(client, LIVE)
        if not collection or not matches(client, collection, rows):
            raise RuntimeError("在线集合与本地基线不一致")
        encoder = DenseEncoder()
        results = evaluate(client, encoder, cases, chunks, normalized_texts(documents))
        if active_collection(client, LIVE) != collection:
            raise RuntimeError("评估中集合变化，结果作废")
    finally:
        client.close()

    report = {
        "config": {"collection": collection, "encoder_revision": REVISION,
                   "device": encoder.device, "limit": LIMIT, "retrieval": "dense FLAT/IP",
                   "chunks_sha256": sha256((DATA / "chunks.jsonl").read_bytes()).hexdigest(),
                   "dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()},
        **summarize(results),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    folder = DATA / "day8"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("dense_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x", encoding="utf-8") as file:
        json.dump({**report, "results": results}, file, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
