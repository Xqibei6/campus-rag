"""Recompute E4 generation summaries and match remote nvidia-smi wall times."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from scripts.day19_bench import summarize


def gpu_samples(lines, offset_hours):
    zone = timezone(timedelta(hours=offset_hours))
    for when, used, free, util in csv.reader(lines, skipinitialspace=True):
        stamp = datetime.strptime(when, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)
        yield stamp, int(used), int(free), int(util)


def verify(group, samples):
    rows = group["rows"]
    if len(rows) != group["concurrency"] * group["repeats"]:
        raise ValueError("样本数与并发及轮次不一致")
    for row in rows:
        if "error" not in row and (
            row["prompt"] != group["prompt_tokens"] or row["output"] != group["max_tokens"]
            or not 0 <= row["ttft_ms"] <= row["elapsed_ms"]
        ):
            raise ValueError("请求长度或计时不一致")
    stats = summarize(rows, group["summary"]["seconds"])
    if stats != group["summary"]:
        raise ValueError("汇总与原始样本不一致")
    start = datetime.fromisoformat(group["started_utc"])
    end = start + timedelta(seconds=stats["seconds"])
    window = [used for stamp, used, _, _ in samples if start <= stamp < end]
    if not window:
        raise ValueError("未匹配到显存采样，请核对 GPU 时间偏移")
    return dict(prompt=group["prompt_tokens"], concurrency=group["concurrency"],
                gpu_samples=len(window), peak_mib=max(window), **stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--offset-hours", type=int, required=True)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    samples = list(gpu_samples(args.gpu.read_text().splitlines(), args.offset_hours))
    for path in args.logs:
        for line in path.read_text().splitlines():
            print(json.dumps(verify(json.loads(line), samples)))


if __name__ == "__main__":
    main()
