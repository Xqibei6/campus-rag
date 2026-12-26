"""Replay fixed Day 12 candidates without re-running retrieval or passing labels."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import httpx

from app.chains.evidence import build_evidence_chain
from app.ingestion.import_snapshot import load_rows
from app.llm.ollama import URL, model_info
from evaluation.retrieval import by_id, development, first_ranks, read

DATA = Path("data/processed")


def variants(cases, records, chunks):
    for qid in ("T03", "T04", "T06", "T10", "T11"):
        ids = records[qid]["variants"]["combined"]["ids"]
        if len(ids) != 5 or len(set(ids)) != 5:
            raise ValueError(f"{qid} 需要五条不同的原始候选")
        yield qid, cases[qid]["question"], ids
        if qid == "T04":
            def ranks(keys):
                return first_ranks(cases[qid]["spans"], [chunks[k] for k in keys])

            if ranks(ids) != [2, 1] or ranks(ids[1:]) != [1, None]:
                raise ValueError("T04 排名变化，请重新核对缺证变体")
            yield "T04-minus", cases[qid]["question"], ids[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filters", type=Path)
    args = parser.parse_args()
    records = by_id(json.loads(args.filters.read_text())["results"])
    cases = by_id(development())
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    rows = by_id(load_rows(), "chunk_id")
    outputs = {}
    with httpx.Client(base_url=URL, timeout=120) as client:
        config = model_info(client)
        for name, question, ids in variants(cases, records, chunks):
            hits = [{"id": k, "entity": rows[k]} for k in ids]
            chain = build_evidence_chain(lambda _q: hits, client)
            result = chain.invoke(question)
            result.pop("hits")
            outputs[name] = {**result, "ids": ids}
            print(name, result["action"], result["answer"], flush=True)
    folder = DATA / "day13"
    folder.mkdir(exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("evidence_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x") as f:
        json.dump({"config": config, "filters": args.filters.name, "outputs": outputs},
                  f, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
