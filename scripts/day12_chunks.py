"""Independent section-based chunk sweeps. Never write to the live index."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from app.ingestion.chunk import split_document
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder, REVISION as DENSE_REVISION
from app.retrieval.hybrid import build_hybrid
from app.retrieval.rerank import CrossEncoder, REVISION as RERANK_REVISION, rerank
from evaluation.retrieval import by_id, check_annotations, development, first_ranks, read, summarize

DATA = Path("data/processed")
BASE = (500, 50)
CONFIGS = tuple(dict.fromkeys([(s, 50) for s in (200, 500, 800, 1000)]
                              + [(500, o) for o in (0, 50, 100, 150)]))


def make_chunks(docs, size, overlap):
    return by_id([asdict(c) for d in docs for c in split_document(d, size, overlap, "section")],
                 "chunk_id")


def evaluate(cases, chunks, matrix, encoder, scorer):
    keys = list(chunks)
    lexical = BM25Index(chunks.values(), mode="bigram")

    def dense(question, k):
        scores = matrix @ encoder.encode([question])[0]
        return [{"id": keys[i], "distance": float(scores[i])}
                for i in np.argsort(-scores, kind="stable")[:k]]

    chain = build_hybrid(dense, lexical.search, limit=20, top_k=5, c=60)

    def query(q):
        pool = chain.invoke(q)["candidates"]
        result = rerank(q, pool, chunks, scorer, candidate_k=12, top_k=5)
        return pool, result["candidates"]

    query(cases[0]["question"])
    results = []
    for case in cases:
        start = perf_counter()
        pool, final = query(case["question"])
        ms = (perf_counter() - start) * 1000
        spans = case["spans"]
        rank = lambda hits: first_ranks(spans, [chunks[h["id"]] for h in hits])
        results.append({
            "id": case["id"], "action": case["expected_action"],
            "covered": [i is not None for i in first_ranks(spans, list(chunks.values()))],
            "union_ranks": rank(pool), "input_ranks": rank(pool[:12]),
            "ranks": rank(final[:5]), "elapsed_ms": ms,
            "input_ids": [h["id"] for h in pool[:12]],
            "top_ids": [h["id"] for h in final[:5]],
        })
    times = sorted(r["elapsed_ms"] for r in results)
    return {"metrics": summarize(results, (1, 5))["metrics"],
            "median_ms": median(times), "p95_ms": times[ceil(.95 * len(times)) - 1],
            "results": results}


def main():
    cases = development()
    docs = read(DATA / "documents.jsonl")
    check_annotations(cases, docs)
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    encoder = DenseEncoder(device="cuda")
    scorer = CrossEncoder(device="cuda", batch_size=4)
    folder = DATA / "day12" / datetime.now(timezone.utc).strftime("chunks_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    config = {"gpu": torch.cuda.get_device_name(0), "dense": DENSE_REVISION,
              "rerank": RERANK_REVISION, "embed_batch": 8, "rerank_batch": 4,
              "dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              "doc_sha256": sha256((DATA / "documents.jsonl").read_bytes()).hexdigest()}
    print(folder, config, flush=True)
    baseline = make_chunks(docs, *BASE)
    if list(baseline.values()) != read(DATA / "chunks.jsonl"):
        raise ValueError("500/50 基准与现有快照不一致")
    encoder.encode([c["text"] for c in list(baseline.values())[:8]])
    for size, overlap in CONFIGS:
        chunks = make_chunks(docs, size, overlap)
        texts = [c["text"] for c in chunks.values()]
        print(size, overlap, len(texts), "encoding", flush=True)
        start = perf_counter()
        matrix = encoder.encode(texts, batch_size=8)
        seconds = perf_counter() - start
        report = evaluate(cases, chunks, matrix, encoder, scorer)
        report.update(config=config, size=size, overlap=overlap, count=len(chunks),
                      chars=sum(map(len, texts)), embedding_s=seconds)
        with (folder / f"{size}_{overlap}.json").open("x") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False)
        print(size, overlap, round(seconds, 2), report["metrics"]["5"],
              round(report["p95_ms"], 1), flush=True)


if __name__ == "__main__":
    main()
