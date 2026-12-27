"""Export Day 14 evidence ranks only. Never publish the underlying corpus or candidates."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from evaluation.retrieval import by_id
from scripts.day14_ablation import expanded, statistics

RUNS = ("all_500_50", "transfer_500_50", "all_500_0", "all_500_25")


def load_runs(folder, cases):
    digest = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    result = {}
    for name in RUNS:
        report = json.loads((folder / f"{name}.json").read_text())
        config = report["config"]
        if config["dev_sha256"] != digest or (result and config != result[RUNS[0]]["config"]):
            raise ValueError("题集或实验配置不一致")
        transfer = name.startswith("transfer")
        expected = {c["id"]: c for c in cases if not transfer or c["id"].startswith("T")}
        stages = {"dense", "bm25", "rrf", "rerank"}
        if transfer:
            stages.add("combined")
        if set(report["stages"]) != stages or report["overlap"] != int(name.split("_")[-1]):
            raise ValueError("阶段或切块参数不一致")
        for stage, rows in report["stages"].items():
            if by_id(rows).keys() != expected.keys():
                raise ValueError("缺少题目或包含非开发题")
            for row in rows:
                case = expected[row["id"]]
                if row["action"] != case["expected_action"] or len(row["ranks"]) != len(case["spans"]):
                    raise ValueError("动作或证据数不一致")
                if any(r is not None and not 1 <= r <= len(row["ids"]) for r in row["ranks"]):
                    raise ValueError("排名越界")
            if statistics(rows) != report["summary"][stage]:
                raise ValueError("原始排名复算与摘要不一致")
        result[name] = report
    return result


def export(runs, stream):
    base, transfer, zero, short = RUNS
    columns = [(base, s) for s in ("dense", "bm25", "rrf", "rerank")]
    columns += [(transfer, "rerank"), (transfer, "combined"), (zero, "rerank"), (short, "rerank")]
    index = [by_id(runs[name]["stages"][s]) for name, s in columns]
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["id", "action", "evidence", "dense20", "bm25_20", "rrf_union",
                     "rerank12", "pre12", "combined5", "zero12", "short12"])
    for qid, item in index[0].items():
        for i in range(len(item["ranks"])):
            ranks = [lookup[qid]["ranks"][i] if qid in lookup else "NA" for lookup in index]
            writer.writerow([qid, item["action"], i + 1, *ranks])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(load_runs(args.folder, expanded()), sys.stdout)


if __name__ == "__main__":
    main()
