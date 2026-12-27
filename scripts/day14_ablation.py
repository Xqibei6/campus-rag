"""Day 14: compare frozen stages on development questions only, no live index writes."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from statistics import median
from time import perf_counter

import numpy as np
import torch

from app.ingestion.import_snapshot import load_rows
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder, REVISION as DENSE_REV
from app.retrieval.hybrid import fuse
from app.retrieval.rerank import CrossEncoder, REVISION as RERANK_REV, rerank
from app.retrieval.transfer import extract_transfer_scope, select_transfer_hits
from evaluation.retrieval import (
    ROOT, by_id, check_annotations, development, first_ranks, read, summarize,
)
from scripts.day12_chunks import DATA, make_chunks


def expanded(root=ROOT):
    """Preserve Day 8's 40-question cohort for historical scripts."""
    old = development(root)
    new = read(root / "day14_dev.jsonl")
    cases = old + new
    by_id(cases)
    if len({q["question"].strip() for q in cases}) != len(cases):
        raise ValueError("重复问句")
    return cases


def dense_top(keys, scores, allowed=None):
    order = np.argsort(-scores, kind="stable")
    return [{"id": keys[i], "distance": float(scores[i])}
            for i in order if allowed is None or keys[i] in allowed][:20]


def compare(query, keys, chunks, matrix, lexical, encoder, scorer, metadata=None):
    """Measure serial prefixes, excluding metric computation and model loading."""
    start = perf_counter()
    scope = extract_transfer_scope(query) if metadata is not None else None
    allowed = ({k for k in keys if scope.matches(metadata[k])} if scope else None)
    dense = dense_top(keys, matrix @ encoder.encode([query])[0], allowed)
    midpoint = perf_counter()
    sparse = lexical.search(query, 20, allowed_ids=allowed)
    merged_at = perf_counter()
    pool = fuse(dense, sparse, c=60)
    fused_at = perf_counter()
    ranked = rerank(query, pool, chunks, scorer, candidate_k=12)["candidates"]
    ranked_at = perf_counter()
    variants = {"dense": (dense, midpoint - start), "bm25": (sparse, merged_at - midpoint),
                "rrf": (pool, fused_at - start), "rerank": (ranked, ranked_at - start)}
    if scope:
        selected = select_transfer_hits(ranked, metadata, scope)["hits"]
        variants["combined"] = (selected, perf_counter() - start)
    return variants


def trace(case, chunks, hits, seconds):
    ids = [h["id"] for h in hits]
    return {"id": case["id"], "action": case["expected_action"], "ids": ids,
            "ranks": first_ranks(case["spans"], [chunks[k] for k in ids]), "ms": 1000 * seconds}


def statistics(rows):
    times = sorted(r["ms"] for r in rows)
    return {**summarize(rows, (1, 5)), "median_ms": median(times),
            "p95_ms": times[ceil(.95 * len(times)) - 1]}


def evaluate(cases, chunks, matrix, encoder, scorer, metadata=None):
    keys = list(chunks)
    lexical = BM25Index(chunks.values())
    if matrix.shape[0] != len(keys):
        raise ValueError("切块与向量行数不符")
    if metadata is not None and set(keys) != set(metadata):
        raise ValueError("元数据与基准快照不匹配")
    stages, unavailable = {}, {}
    args = (keys, chunks, matrix, lexical, encoder, scorer)
    compare(cases[0]["question"], *args, metadata)
    for case in cases:
        spans = case["spans"]
        missing = [i for i, r in enumerate(first_ranks(spans, list(chunks.values())), 1)
                   if r is None]
        if missing:
            unavailable[case["id"]] = missing
        for stage, (hits, seconds) in compare(case["question"], *args, metadata).items():
            stages.setdefault(stage, []).append(trace(case, chunks, hits, seconds))
    return {"uncovered": unavailable, "stages": stages,
            "summary": {s: statistics(rows) for s, rows in stages.items()}}


def main():
    cases = expanded()
    docs = read(DATA / "documents.jsonl")
    check_annotations(cases, docs)
    metadata = by_id(load_rows(), "chunk_id")
    folder = DATA / "day14" / datetime.now(timezone.utc).strftime("ablation_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    config = {"dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              "doc_sha256": sha256((DATA / "documents.jsonl").read_bytes()).hexdigest(),
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "dense": DENSE_REV, "reranker": RERANK_REV, "rerank_batch": 4, "embed_batch": 8}
    print(folder, config, flush=True)
    encoder = DenseEncoder(device="cuda")
    scorer = CrossEncoder(device="cuda", batch_size=4)
    for overlap in (50, 0, 25):
        chunks = make_chunks(docs, 500, overlap)
        if overlap == 50 and list(chunks.values()) != read(DATA / "chunks.jsonl"):
            raise ValueError("500/50 与本地快照不一致")
        texts = [c["text"] for c in chunks.values()]
        encoder.encode(texts[:8])
        start = perf_counter()
        matrix = encoder.encode(texts, batch_size=8)
        duration = perf_counter() - start
        print(overlap, len(chunks), duration, flush=True)
        transfer = [q for q in cases if q["id"].startswith("T")]
        runs = [("all", cases, None)]
        if overlap == 50:
            runs.append(("transfer", transfer, metadata))
        for name, subset, scope in runs:
            result = evaluate(subset, chunks, matrix, encoder, scorer, scope)
            result.update(config=config, count=len(chunks), overlap=overlap, embedding_s=duration)
            with (folder / f"{name}_500_{overlap}.json").open("x") as f:
                json.dump(result, f, ensure_ascii=False, allow_nan=False)
            print(name, result["uncovered"], result["summary"]["rerank"]["metrics"]["5"],
                  flush=True)


if __name__ == "__main__":
    main()
