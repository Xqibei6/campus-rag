"""Run parallel Dense + bigram BM25 and the E1 corpus controls on development data."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient

from app.ingestion.import_snapshot import active_collection, load_rows, matches
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder, REVISION
from app.retrieval.hybrid import build_hybrid
from app.retrieval.milvus_store import LIVE, URI
from app.retrieval.search import search_chunks
from evaluation.retrieval import (
    by_id, check_annotations, development, first_ranks, normalized_texts,
    other_occurrences, read, summarize,
)

DATA = Path("data/processed")
LIMIT, TOP_K, C = 20, 5, 60
E1_IDS = {"T01", "T02", "T07", "T08", "T12"}


def exact_search(rows):
    """Keep original snapshot order as secondary key for equal inner products."""
    matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)

    def search(vector, limit):
        scores = matrix @ vector
        return [{"id": rows[i]["chunk_id"], "distance": float(scores[i])}
                for i in np.argsort(-scores, kind="stable")[:limit]]

    return search


def e1_groups(rows):
    def source(name):
        return [r for r in rows if r["source_id"] == name]

    base = source("cs-transfer-2025")
    old = source("cs-transfer-2023")
    control = source("design-3d-2026")[:len(old)]
    if not base or not old or len(control) != len(old):
        raise ValueError("E1 缺少对照材料")
    return {"base": base, "unrelated": base + control, "other_year": base + old}


def evaluate(rows, cases, chunks, texts, encode, client=None):
    index = BM25Index(rows, mode="bigram")
    if client is None:
        search = exact_search(rows)
    else:
        def search(vector, limit):
            return search_chunks(client, vector, limit)

    chain = build_hybrid(lambda q, k: search(encode(q), k), index.search,
                         limit=LIMIT, top_k=TOP_K, c=C)
    results = []
    for case in cases:
        result = chain.invoke(case["question"])
        candidates = result["candidates"]
        if sum(h["dense"] is not None for h in candidates) != min(len(rows), LIMIT):
            raise RuntimeError("精确检索返回的唯一块数异常")
        ranks = {}
        for name in ("dense", "bm25", "rrf"):
            if name == "rrf":
                ordered = candidates
            else:
                ordered = sorted((h for h in candidates if h[name]),
                                 key=lambda h: h[name]["rank"])
            ranked = [chunks[h["id"]] for h in ordered]
            ranks[name] = first_ranks(case["spans"], ranked)
        results.append({
            "id": case["id"], "action": case["expected_action"], "ranks": ranks,
            "candidates": candidates, "top_ids": [h["id"] for h in result["hits"]],
            "other_occurrences": other_occurrences(
                case["spans"], [chunks[h["id"]] for h in candidates], texts),
        })
    metrics = {}
    for name in ("dense", "bm25", "rrf"):
        projected = [dict(r, ranks=r["ranks"][name]) for r in results]
        metrics[name] = summarize(projected)["metrics"]
    return {"size": len(rows), "metrics": metrics, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["milvus", "numpy"], default="milvus")
    args = parser.parse_args()
    cases = development()
    rows = load_rows()
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    documents = read(DATA / "documents.jsonl")
    check_annotations(cases, documents)
    texts = normalized_texts(documents)
    config = {
        "backend": args.backend, "revision": REVISION, "limit": LIMIT,
        "c": C, "top_k": TOP_K, "mode": "bigram",
        "chunks_sha256": sha256((DATA / "chunks.jsonl").read_bytes()).hexdigest(),
        "dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
    }
    client = MilvusClient(uri=URI, timeout=8) if args.backend == "milvus" else None
    try:
        if client is not None:
            collection = active_collection(client, LIVE)
            if not collection or not matches(client, collection, rows):
                raise RuntimeError("在线集合与本地快照不一致")
            config["collection"] = collection
        encoder = DenseEncoder()
        config["device"] = encoder.device
        vectors = {}

        def encode(question):
            if question not in vectors:
                vectors[question] = encoder.encode([question])[0]
            return vectors[question]

        full = evaluate(rows, cases, chunks, texts, encode, client)
        if client is not None and active_collection(client, LIVE) != collection:
            raise RuntimeError("评估期间集合发生变化")
    finally:
        if client is not None:
            client.close()

    controls = {}
    for name, subset in e1_groups(rows).items():
        # Only score questions with every required span present in this corpus.
        available = [chunks[r["chunk_id"]] for r in subset]
        eligible = [q for q in cases if q["id"] in E1_IDS
                    and None not in first_ranks(q["spans"], available)]
        controls[name] = evaluate(subset, eligible, chunks, texts, encode)
    folder = DATA / "day10"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("hybrid_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x", encoding="utf-8") as out:
        json.dump({"config": config, "full": full, "e1_numpy": controls}, out,
                  ensure_ascii=False, indent=2, allow_nan=False)
    for name, metrics in full["metrics"].items():
        print(name, metrics["5"], metrics["20"])
    print(path)


if __name__ == "__main__":
    main()
