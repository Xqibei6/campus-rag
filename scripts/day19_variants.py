"""Paired developer-set wording checks, with full local audit traces."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from app.service import load_service

VARIANTS = {
    "T04": [
        "2025级转专业能填几个志愿？转人工智能的面试占比是多少？",
        "2025级转专业想转人工智能，面试权重是多少？能填几个志愿？",
        "2025级转专业可以填几个志愿？转人工智能最终成绩里面试占多少？",
        "2025级转专业志愿数量和人工智能专业面试成绩占比是多少？",
    ],
    "T09": [
        "山财2025级转专业网报结束后还能改志愿吗？报计科交纸质表还要带什么成绩材料？",
        "山财2025级报计科，提交纸质申请表还要带什么成绩材料？网报结束还能修改志愿吗？",
    ],
    "T11": [
        "只看山财计算机与人工智能学院2025级转专业方案，均分85一定能转入人工智能吗？",
        "只根据山财计算机与人工智能学院2025级转专业实施方案，均分85能保证录取到人工智能吗？",
    ],
    "N11": [
        "山财2026年手机预报到申请绿色通道，填完信息还需要上传附件吗？",
        "2026年山财手机端预报到申请绿色通道，填写信息后还用上传材料吗？",
    ],
}


def cases():
    for filename in ("sdufe_rag_seed", "day14_dev"):
        path = Path(f"evaluation/datasets/{filename}.jsonl")
        for row in map(json.loads, path.read_text().splitlines()):
            key = row["id"]
            if key in VARIANTS:
                for index, question in enumerate([row["question"], *VARIANTS[key]]):
                    yield f"{key}-{index}", question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=["model", "after"])
    args = parser.parse_args()
    os.environ.update(CAMPUS_DENSE_BACKEND="snapshot", CAMPUS_LLM_BACKEND="ollama")
    path = Path("logs") / f"variants-{args.label}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"
    path.parent.mkdir(exist_ok=True)
    service = load_service()
    service.paired_evidence = args.label == "after"
    try:
        with path.open("x", encoding="utf-8") as out:
            print(path, flush=True)
            for key, question in cases():
                trace = service.inspect_answer(question, "hybrid")
                print(json.dumps(dict(case=key, **trace), ensure_ascii=False), file=out, flush=True)
                result = trace["result"]
                print(key, result.get("route", "branch"), result["action"], result["answer"], flush=True)
    finally:
        service.close()


if __name__ == "__main__":
    main()
