"""Evaluate the frozen snapshot. Only the question string enters the QA service."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

from app.llm.ollama import model_info
from app.service import load_service
from evaluation.retrieval import (ROOT, by_id, check_annotations, check_split, first_ranks,
                                  read, summarize)
from scripts.day14_ablation import expanded

DATA = Path("data/processed")
LOCK = Path("evaluation/day20_freeze.json")


def case_sets():
    """Check the tracked questions without requiring a local document snapshot."""
    dev = expanded() + read(ROOT / "day20_dev.jsonl")
    final = read(ROOT / "holdout/final.jsonl")
    check_split(dev, final)
    if len({q["question"].strip() for q in dev}) != len(dev):
        raise ValueError("开发集问句重复")
    return dev, final


def datasets():
    """Scoring also requires every annotation to match the local sources."""
    dev, final = case_sets()
    check_annotations(dev + final, read(DATA / "documents.jsonl"))
    return dev, final


def manifest(client):
    files = sorted([*Path("app").rglob("*.py"), *ROOT.rglob("*.jsonl"),
                    Path("configs/transfer_colleges.json"), Path("uv.lock"),
                    DATA / "day5_dense/report.json", DATA / "day5_dense/vectors.npz"])
    info = model_info(client)
    return dict(baseline="87202d4", strategy="hybrid", backend="snapshot",
                model=info["model"]["name"], digest=info["model"]["digest"],
                options=info["options"], ollama=info["ollama"],
                hashes={str(p): sha256(p.read_bytes()).hexdigest() for p in files})


def measure(q, trace, chunks):
    result = trace["result"]
    ids = [h["id"] for h in result["hits"]]
    ranked = [chunks[k] for k in ids]
    refs = result["citations"]
    if any(type(n) is not int or not 1 <= n <= len(ids) for n in refs):
        raise ValueError("引用越界")
    cited = [ranked[n-1] for n in refs]
    return dict(id=q["id"], action=q["expected_action"], actual=result["action"],
                ranks=first_ranks(q["spans"], ranked),
                cited_ranks=first_ranks(q["spans"], cited),
                ids=ids, refs=refs, answer=result["answer"], ms=trace["total_ms"])


def evaluate(service, cases, chunks, path):
    rows = []
    with path.open("x", encoding="utf-8") as out:
        for q in cases:
            trace = service.inspect_answer(q["question"], "hybrid")
            row = measure(q, trace, chunks)
            print(json.dumps(dict(row=row, trace=trace), ensure_ascii=False), file=out, flush=True)
            print(row["id"], row["action"], row["actual"], row["ranks"], round(row["ms"]), flush=True)
            rows.append(row)
    print(summarize(rows, (5,)), "action_matches", sum(r["actual"] == r["action"] for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["audit", "new-dev", "final"])
    args = parser.parse_args()
    dev, final = datasets()
    print("development", len(dev), "reserved", len(final), flush=True)
    if args.split == "audit":
        return
    os.environ.update(CAMPUS_DENSE_BACKEND="snapshot", CAMPUS_LLM_BACKEND="ollama")
    path = Path("logs") / f"day20-{args.split}.jsonl"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError("保留原始记录，禁止覆盖或隐式重跑")
    service = load_service()
    try:
        if manifest(service.client) != json.loads(LOCK.read_text()):
            raise RuntimeError("冻结配置不匹配")
        chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
        cases = final if args.split == "final" else read(ROOT / "day20_dev.jsonl")
        print(datetime.now(timezone.utc).isoformat(), flush=True)
        evaluate(service, cases, chunks, path)
    finally:
        service.close()


if __name__ == "__main__":
    main()
