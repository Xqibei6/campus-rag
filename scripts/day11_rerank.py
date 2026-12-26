"""E2. Fixed Day 10 pool for quality, live local retrieval for latency."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from app.ingestion.import_snapshot import load_rows
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder, REVISION as DENSE_REVISION
from app.retrieval.hybrid import build_hybrid, fuse
from app.retrieval.rerank import CrossEncoder, MODEL_DIR, REVISION, WEIGHTS_SHA256, rerank
from evaluation.retrieval import (
    by_id, check_annotations, development, first_ranks, read, summarize,
)
from scripts.day10_hybrid import DATA, exact_search

DEPTHS = (5, 10, 20, 30)
FINAL = 5
BATCH = 4


def validate(snapshot, cases, chunks, chunks_sha):
    config = snapshot["config"]
    expected = {"revision": DENSE_REVISION, "chunks_sha256": chunks_sha,
                "dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
                "limit": 20, "top_k": FINAL, "c": 60, "mode": "bigram"}
    for field, value in expected.items():
        if config[field] != value:
            raise ValueError(f"Day 10 快照不匹配: {field}")
    saved = by_id(snapshot["full"]["results"])
    if saved.keys() != by_id(cases).keys():
        raise ValueError("题集不一致")
    for case in cases:
        item = saved[case["id"]]
        pool = item["candidates"]
        ids = [h["id"] for h in pool]
        if (not ids or len(set(ids)) != len(ids) or not set(ids) <= chunks.keys()
                or item["top_ids"] != ids[:FINAL] or item["action"] != case["expected_action"]):
            raise ValueError("候选或标签异常")
        branches = {}
        for name, field in (("dense", "distance"), ("bm25", "score")):
            hits = sorted((h for h in pool if h[name]), key=lambda h: h[name]["rank"])
            if len(hits) > config["limit"] or (name == "dense" and len(hits) != config["limit"]):
                raise ValueError("单路候选数量异常")
            branches[name] = [{"id": h["id"], field: h[name]["score"]} for h in hits]
        if fuse(**branches, c=config["c"]) != pool:
            raise ValueError("融合轨迹不匹配")
        if item["ranks"]["rrf"] != first_ranks(case["spans"], [chunks[x] for x in ids]):
            raise ValueError("基线标注排名不一致")
    return saved


def diagnose(before, after, k):
    """Count spans, not queries. A reranker can only reorder its input."""
    labels = []
    for old, new in zip(before, after, strict=True):
        if old is None or old > k:
            if new is not None:
                raise ValueError("精排结果包含候选外证据")
            labels.append("absent" if old is None else "cut_before")
        elif new is None:
            raise ValueError("精排丢失候选")
        elif new > FINAL:
            labels.append("demoted" if old <= FINAL else "still_out")
        else:
            labels.append("rescued" if old > FINAL else "kept")
    return labels


def measure(case, pool, chunks, chain, scorer, k):
    q = case["question"]
    begin = perf_counter()
    live = chain.invoke(q)["candidates"]
    ready = perf_counter()
    result = rerank(q, live, chunks, scorer, candidate_k=k, top_k=FINAL)
    end = perf_counter()
    # Latency uses a live query. Quality always uses the frozen Day 10 IDs.
    identical = [h["id"] for h in live[:k]] == [h["id"] for h in pool[:k]]
    if not identical:
        result = rerank(q, pool, chunks, scorer, candidate_k=k, top_k=FINAL)
    ranked = result["candidates"]
    before = first_ranks(case["spans"], [chunks[h["id"]] for h in pool])
    after = first_ranks(case["spans"], [chunks[h["id"]] for h in ranked])
    return {
        "id": case["id"], "action": case["expected_action"],
        "n": len(ranked), "before": before, "ranks": after,
        "outcomes": diagnose(before, after, k),
        "rerank_ms": (end - ready) * 1000, "retrieval_ms": (ready - begin) * 1000,
        "total_ms": (end - begin) * 1000,
        "live_same_ids": identical,
        "order": [{key: h[key] for key in ("id", "rank", "rerank_rank", "rerank_score")}
                  for h in ranked],
        "top_ids": [h["id"] for h in result["hits"]],
    }


def stats(results, k):
    direct = [r for r in results if r["action"] == "answer"]
    before = [dict(r, ranks=r["before"]) for r in direct]
    outcomes = [label for r in direct for label in r["outcomes"]]
    # A multi-span question can gain one fact while losing another.
    complete_before = {r["id"] for r in before if all(i and i <= FINAL for i in r["ranks"])}
    complete_after = {r["id"] for r in direct if all(i and i <= FINAL for i in r["ranks"])}
    report = {
        "gained": sorted(complete_after - complete_before),
        "lost": sorted(complete_before - complete_after),
        "candidate": summarize(before, (k,))["metrics"][str(k)],
        "final": summarize(direct, (FINAL,))["metrics"][str(FINAL)],
        "outcomes": {label: outcomes.count(label) for label in sorted(set(outcomes))},
        "live_differences": [r["id"] for r in results if not r["live_same_ids"]],
        "pairs": sum(r["n"] for r in results),
        "short_pools": sum(r["n"] < k for r in results),
    }
    for field in ("retrieval_ms", "rerank_ms", "total_ms"):
        times = sorted(r[field] for r in results)
        report[field] = {"median": median(times), "p95": times[ceil(.95 * len(times)) - 1]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--smoke", action="store_true", help="只检查 T04 与 N05")
    parser.add_argument("--probe12", action="store_true", help="探索性对照 10、12、20 条")
    args = parser.parse_args()
    depths = (10, 12, 20) if args.probe12 else DEPTHS
    cases = development()
    check_annotations(cases, read(DATA / "documents.jsonl"))
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    raw = args.snapshot.read_bytes()
    snapshot = json.loads(raw)
    saved = validate(snapshot, cases, chunks, sha256((DATA / "chunks.jsonl").read_bytes()).hexdigest())
    if not torch.cuda.is_available():
        raise RuntimeError("E2 指定使用 GPU，当前 CUDA 不可用")
    with (MODEL_DIR / "model.safetensors").open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("精排权重与指定版本不匹配")
    rows = load_rows()
    search = exact_search(rows)
    lexical = BM25Index(rows, mode="bigram")
    encoder = DenseEncoder(device="cuda")
    scorer = CrossEncoder(device="cuda", batch_size=BATCH)
    chain = build_hybrid(lambda q, k: search(encoder.encode([q])[0], k), lexical.search,
                         limit=20, top_k=FINAL, c=60)
    config = {
        "snapshot_sha256": sha256(raw).hexdigest(), "revision": REVISION,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "dtype": str(scorer.model.dtype), "batch": BATCH, "top_k": FINAL,
        "warmup_each": 1, "depths": depths, "smoke": args.smoke,
    }
    if args.smoke:
        cases = [q for q in cases if q["id"] in {"T04", "N05"}]
    print(config, flush=True)
    for k in depths:
        measure(cases[0], saved[cases[0]["id"]]["candidates"], chunks, chain, scorer, k)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trials = {k: [] for k in depths}
    for i, case in enumerate(cases):
        shift = i % len(depths)
        for k in depths[shift:] + depths[:shift]:
            row = measure(case, saved[case["id"]]["candidates"], chunks, chain, scorer, k)
            trials[k].append(row)
        print(case["id"], [trials[k][-1]["ranks"] for k in depths], flush=True)
    config["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    summary = {k: stats(results, k) for k, results in trials.items()}
    folder = DATA / "day11"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "probe12" if args.probe12 else "e2"
    if args.smoke:
        prefix = "smoke_" + prefix
    path = folder / datetime.now(timezone.utc).strftime(prefix + "_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump({"config": config, "summary": summary, "trials": trials}, f,
                  ensure_ascii=False, indent=2, allow_nan=False)
    print("K | 候选 Recall | 最终 Recall@5 | MRR@5 | 找全题数 | 精排 P95 | 检索到返回 P95")
    for k, report in summary.items():
        final = report["final"]
        print(f"{k} | {report['candidate']['recall']:.2%} | {final['recall']:.2%} | "
              f"{final['mrr']:.4f} | {final['complete']} | {report['rerank_ms']['p95']:.1f} ms | "
              f"{report['total_ms']['p95']:.1f} ms")
    print(path)


if __name__ == "__main__":
    main()
