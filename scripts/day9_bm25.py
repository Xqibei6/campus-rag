"""Evaluate BM25 on development questions only, optionally paired with Day 8."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from app.retrieval.bm25 import BM25Index, tokenize
from evaluation.retrieval import (
    by_id, check_annotations, development, first_ranks, normalized_texts,
    other_occurrences, read, score, summarize,
)

DATA = Path("data/processed")
LIMIT = 20


def measure(index, question, chunks, spans):
    start = perf_counter()
    hits = index.search(question, LIMIT)
    elapsed_ms = (perf_counter() - start) * 1000
    ids = [h["id"] for h in hits]
    ranked = [chunks[key] for key in ids]
    return {
        "tokens": tokenize(question, index.mode),
        "ids": ids, "scores": [h["score"] for h in hits],
        "elapsed_ms": elapsed_ms, "ranks": first_ranks(spans, ranked),
    }


def probes(index, cases, chunks):
    """One-factor checks outside the metric denominator."""
    dev = by_id(cases)
    checks = []
    # T08 has both years' transfer-in deadlines, in reference order 2023, 2025.
    for year in ("", "2023级", "2025级"):
        text = year + "转入学院，纸质申请表最晚几点交？"
        checks.append({"id": "T08", "query": text,
                       **measure(index, text, chunks, dev["T08"]["spans"])})
    for qid, before, after in [
        ("N06", "寝室", "宿舍"), ("N07", "电脑端", "PC端"),
        ("T01", "纸质申请表", "纸质版申请表"), ("T02", "转出去", "转出"),
    ]:
        case = dev[qid]
        if before not in case["question"]:
            raise ValueError(f"{qid} 改写基准已变化")
        text = case["question"].replace(before, after)
        checks.append({"id": qid, "query": text, **measure(index, text, chunks, case["spans"])})
    for number in ["政教〔2018〕7号", "政教[2018]7号", "政教〔2018〕8号"]:
        hits = index.search(number, LIMIT)
        checks.append({"query": number, "tokens": tokenize(number, index.mode),
                       "ids": [h["id"] for h in hits], "scores": [h["score"] for h in hits]})
    return checks


def validate_dense(dense, config, cases, chunks):
    for field in ("limit", "dev_sha256", "chunks_sha256"):
        if dense["config"][field] != config[field]:
            raise ValueError(f"Dense 快照不匹配，检查 {field}")
    if dense["config"]["retrieval"] != "dense FLAT/IP":
        raise ValueError("需要 Day 8 纯向量基线")
    rows = by_id(dense["results"])
    if rows.keys() != by_id(cases).keys():
        raise ValueError("两次题号不匹配")
    for case in cases:
        row = rows[case["id"]]
        ids = row["ids"]
        if (row["action"] != case["expected_action"] or len(ids) != min(config["limit"], len(chunks))
                or len(set(ids)) != len(ids) or not set(ids) <= chunks.keys()):
            raise ValueError("基线动作或候选异常")
        if row["ranks"] != first_ranks(case["spans"], [chunks[key] for key in ids]):
            raise ValueError("基线证据排名异常")


def compare(dense_rows, lexical_rows, k=5):
    """Compare complete evidence coverage and per-question recall separately."""
    groups = {name: [] for name in ("both", "dense_only", "bm25_only", "neither")}
    changes = {"improved": [], "worse": [], "equal": []}
    dense = by_id(dense_rows)
    lexical = by_id(lexical_rows)
    if dense.keys() != lexical.keys():
        raise ValueError("两次题号不匹配")
    for key, row in dense.items():
        if row["action"] != lexical[key]["action"]:
            raise ValueError("动作标签不匹配")
        if row["action"] != "answer":
            continue
        a, b = (score(r["ranks"], k)["recall"] for r in (row, lexical[key]))
        group = {(True, True): "both", (True, False): "dense_only",
                 (False, True): "bm25_only", (False, False): "neither"}[a == 1, b == 1]
        groups[group].append(key)
        changes["improved" if b > a else "worse" if b < a else "equal"].append(key)
    return {"complete": groups, "recall": changes}


def run(mode, cases, chunks, texts):
    start = perf_counter()
    index = BM25Index(chunks.values(), mode=mode)
    build_ms = (perf_counter() - start) * 1000
    results = []
    for case in cases:
        result = measure(index, case["question"], chunks, case["spans"])
        ranked = [chunks[key] for key in result["ids"]]
        results.append({
            "id": case["id"], "action": case["expected_action"], **result,
            "other_occurrences": other_occurrences(case["spans"], ranked, texts),
        })
    times = sorted(row["elapsed_ms"] for row in results)
    return {
        "mode": mode, "k1": index.k1, "b": index.b, "terms": len(index.idf),
        "build_ms": build_ms, "median_ms": median(times), "p95_ms": times[ceil(.95 * len(times)) - 1],
        **summarize(results), "results": results, "probes": probes(index, cases, chunks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, help="可选，指定 Day 8 的原始 JSON 报告以逐题比较")
    args = parser.parse_args()
    cases = development()
    docs = read(DATA / "documents.jsonl")
    check_annotations(cases, docs)
    texts = normalized_texts(docs)
    path = DATA / "chunks.jsonl"
    raw = path.read_bytes()
    chunks = by_id([json.loads(line) for line in raw.splitlines() if line], "chunk_id")
    for c in chunks.values():
        if c["text"] != texts[c["doc_id"]][c["start"]:c["end"]]:
            raise ValueError("块内容与原文区间不符")
    config = {"dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              "chunks_sha256": sha256(raw).hexdigest(), "limit": LIMIT}
    report = {"config": config}
    if args.dense:
        saved = args.dense.read_bytes()
        dense = json.loads(saved)
        validate_dense(dense, config, cases, chunks)
        config["dense_sha256"] = sha256(saved).hexdigest()
        report["dense"] = summarize(dense["results"])
    for mode in ["bigram", "char"]:
        trial = run(mode, cases, chunks, texts)
        if args.dense:
            trial["vs_dense_at_5"] = compare(dense["results"], trial["results"])
        print(mode, trial["metrics"]["5"], trial.get("vs_dense_at_5", {}).get("complete", {}))
        report[mode] = trial
    folder = DATA / "day9"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("bm25_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
