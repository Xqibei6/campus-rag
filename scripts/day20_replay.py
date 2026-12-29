"""Replay post-generation decisions without passing labels into the QA chain."""
import argparse
import csv
import json
from pathlib import Path

from app.chains import evidence
from app.chains.transfer_qa import clarify_scope
from app.service import is_transfer
from scripts.day20_eval import DATA, by_id, datasets, measure, read


def replay(result):
    question, hits = result["question"], result["hits"]
    clarification = clarify_scope(question, hits)
    if clarification:
        return clarification
    transfer = is_transfer(question) or bool(
        evidence.paired_fields(question, evidence.split_questions(question)))
    if result.get("route") == "time_comparison":
        return evidence.assess(question, hits, None, transfer_only=transfer)
    drafts = [p["draft"] for p in result["parts"]]
    return evidence.resolve(question, hits, drafts, transfer_only=transfer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("retired", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    rows = []
    for name, path, cases in zip(("dev", "retired"), (args.dev, args.retired), datasets(), strict=True):
        for case, entry in zip(cases, map(json.loads, path.read_text().splitlines()), strict=True):
            original = entry["trace"]["result"]
            if original["question"] != case["question"] or case["id"] != entry["row"]["id"]:
                raise ValueError("回放记录与题库不一致")
            output = replay(original)
            trace = dict(result=dict(output, hits=original["hits"]), total_ms=0)
            row = measure(case, trace, chunks)
            rows.append([name, row["id"], row["action"], row["actual"], row["ranks"],
                         row["refs"], row["cited_ranks"]])
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "id", "expected", "actual", "ranks", "refs", "cited_ranks"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
