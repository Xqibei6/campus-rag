"""Offline paired retrieval experiment for the Day 19 mixed failure."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

from app.chains.evidence import split_questions
from app.chains.transfer_qa import build_transfer_chain
from app.retrieval.transfer import extract_transfer_scope
from app.service import load_service
from scripts.day19_rag_bench import MIXED_QUESTIONS

QUESTION = MIXED_QUESTIONS[-1]
TARGETS = ("bd17d37a593a", "7ce36c861dab")


def queries(question):
    # Fixed fixture only. The inherited context is an explicit manual rewrite.
    if question != "2025级转专业能填几个志愿？转人工智能的面试占比是多少？":
        raise ValueError("请先复核题目和标注")
    first, second = split_questions(question)
    return {"whole": [question], "split": [first, second],
            "filtered": [first, second],
            "inherit": [first, "2025级转专业，" + second]}


def filter_scope(groups, question):
    scope = extract_transfer_scope(question)
    return [[hit for hit in group if hit["entity"].get("topic") == "转专业"
             and scope.matches(hit["entity"])] for group in groups]


def merge(groups):
    """Round-robin by rank, retaining a single global citation index."""
    hits = {}
    for rank in range(max(map(len, groups), default=0)):
        for group in groups:
            if rank < len(group):
                hit = group[rank]
                hits.setdefault(hit["id"], hit)
                if len(hits) == 5:
                    return list(hits.values())
    return list(hits.values())


def ranks(ids):
    return [next((i for i, key in enumerate(ids, 1) if key.startswith(prefix)), None)
            for prefix in TARGETS]


def run(service, mode, inputs):
    start = perf_counter()
    groups, traces = [], []
    for query in inputs:
        stages = []
        hits = service.retrieve(query, strategy="hybrid", stages=stages)
        groups.append(hits)
        traces.append({"query": query, "stages": stages,
                       "ranks": {s["name"]: ranks(s["ids"]) for s in stages},
                       "top": [h["id"] for h in hits]})
    if mode == "filtered":
        groups = filter_scope(groups, QUESTION)
    hits = merge(groups)
    ready = perf_counter()
    result = build_transfer_chain(lambda _: hits, service.generate).invoke(QUESTION)
    end = perf_counter()
    return {"mode": mode, "traces": traces, "result": result,
            "ranks": ranks([h["id"] for h in hits]),
            "retrieve_ms": (ready-start)*1000, "total_ms": (end-start)*1000}


def main():
    os.environ.update(CAMPUS_DENSE_BACKEND="snapshot", CAMPUS_LLM_BACKEND="ollama")
    variants = queries(QUESTION)
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=list(variants))
    modes = parser.parse_args().modes or list(variants)
    path = Path("logs") / f"day19-decompose-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.jsonl"
    path.parent.mkdir(exist_ok=True)
    service = load_service()
    service.paired_evidence = False
    try:
        for prefix in TARGETS:
            matches = [row for key, row in service.rows.items() if key.startswith(prefix)]
            if len(matches) != 1:
                raise ValueError(prefix)
            print(prefix, matches[0]["source_id"], flush=True)
        service.inspect_answer(QUESTION, "hybrid")
        with path.open("x", encoding="utf-8") as out:
            print(path, flush=True)
            for order in (modes, reversed(modes)):
                for mode in order:
                    row = run(service, mode, variants[mode])
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                    print(mode, row["ranks"], row["result"]["answer"], flush=True)
    finally:
        service.close()


if __name__ == "__main__":
    main()
