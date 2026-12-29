"""Replay saved retrieval; regenerate changed prompts and recheck the small probe live."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from app.chains.evidence import _eligible, assess, paired_fields, resolve, split_questions
from app.chains.grounding import event_name
from app.chains.transfer_qa import build_transfer_chain
from app.llm.backend import generation_client
from app.service import is_transfer
from evaluation.retrieval import ROOT, by_id, read
from scripts.day20_eval import DATA, datasets, measure


def run_case(saved, client, *, refresh=False, cached=False):
    question, hits = saved["question"], saved["hits"]
    mode = "branch"

    def generate(q, candidates):
        nonlocal mode
        transfer = is_transfer(q) or bool(paired_fields(q, split_questions(q)))
        eligible = set(dict(_eligible(q, candidates, transfer_only=transfer)))
        # Over-approximate old eligible IDs. Regenerate rather than use stale
        # drafts whenever a non-transfer scope could have changed.
        event = event_name(q)
        original = {n for n, h in enumerate(candidates, 1)
                    if not event or event in h["entity"]["citation"].get("title", "")}
        if not cached and (refresh or not saved.get("parts") or saved.get("route") == "time_comparison"
                or (not transfer and eligible != original)):
            mode = "assess"
            return assess(q, candidates, client, transfer_only=transfer)
        mode = "draft"
        return resolve(q, candidates, [p["draft"] for p in saved["parts"]], transfer_only=transfer)

    result = build_transfer_chain(lambda _: hits, generate).invoke(question)
    return mode, result


def main():
    parser = argparse.ArgumentParser()
    for name in ("dev", "retired", "probe", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--decisions", type=Path, help="Same hit lists and prompts, updated resolver only")
    args = parser.parse_args()
    cache = {v["row"]["id"]: v for v in read(args.decisions)} if args.decisions else {}
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    groups = [*datasets(), read(ROOT / "day20_5_probe.jsonl")]
    with (generation_client("ollama") as client, args.out.open("x") as out,
          args.out.with_suffix(".jsonl").open("x") as details):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["split", "id", "expected", "actual", "ranks", "refs", "cited_ranks", "mode"])
        for name, cases in zip(("dev", "retired", "probe"), groups, strict=True):
            counts = Counter()
            for case, entry in zip(cases, read(getattr(args, name)), strict=True):
                original = entry["trace"]["result"]
                if case["id"] != entry["row"]["id"] or case["question"] != original["question"]:
                    raise ValueError("题目不匹配")
                prior = cache.get(case["id"])
                if prior and prior["row"]["ids"] != [h["id"] for h in original["hits"]]:
                    raise ValueError("回放命中块已经改变")
                if prior and prior["parts"] and all("draft" in p for p in prior["parts"]):
                    original = dict(original, parts=prior["parts"])
                    mode, result = run_case(original, client, cached=True)
                else:
                    mode, result = run_case(original, client, refresh=name == "probe")
                row = measure(case, dict(result=result, total_ms=0), chunks)
                counts[mode] += 1
                counts["match"] += row["actual"] == row["action"]
                if row["action"] == "answer":
                    counts[row["actual"]] += 1
                    counts["covered_answer"] += row["actual"] == "answer" and None not in row["cited_ranks"]
                writer.writerow([name, row["id"], row["action"], row["actual"], row["ranks"],
                                 row["refs"], row["cited_ranks"], mode])
                print(json.dumps(dict(row=row, mode=mode, parts=result.get("parts")),
                                 ensure_ascii=False), file=details, flush=True)
            print(name, counts, flush=True)


if __name__ == "__main__":
    main()
