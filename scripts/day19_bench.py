"""E4 closed-loop generation benchmark. No retrieval or student traffic."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

from app.llm.backend import generation_client
from app.llm.ollama import MODEL
from scripts.day18_compare import check_vllm

SUFFIX = "\n请从1开始连续列出1000个整数，只输出数字和逗号。"


def read_stream(lines, start):
    first = usage = reason = None
    for line in lines:
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            raise ValueError("unexpected SSE event")
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            content = choice.get("delta", {}).get("content")
            if first is None and isinstance(content, str) and content:
                first = perf_counter()
            if choice.get("finish_reason"):
                reason = choice["finish_reason"]
    else:
        raise ValueError("missing DONE")
    if first is None or reason not in ("length", "stop") or not usage:
        raise ValueError("incomplete stream")
    counts = usage["prompt_tokens"], usage["completion_tokens"]
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("invalid token counts")
    return dict(ttft_ms=(first - start) * 1000, prompt=counts[0], output=counts[1],
                finish=reason)


def request(client, prompt, output, expected=None):
    body = dict(model=getattr(client, "model", MODEL), stream=True, temperature=0,
                stream_options={"include_usage": True}, max_tokens=output,
                messages=[{"role": "user", "content": prompt}])
    start = perf_counter()
    try:
        with client.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            row = read_stream(response.iter_lines(), start)
        if row["output"] != output or (expected is not None and row["prompt"] != expected):
            row["error"] = "length_mismatch"
    except httpx.TimeoutException:
        row = {"error": "timeout"}
    except httpx.HTTPStatusError as exc:
        row = {"error": f"http_{exc.response.status_code}"}
    except httpx.HTTPError:
        row = {"error": "transport"}
    except (ValueError, TypeError, KeyError, AttributeError):
        row = {"error": "invalid_stream"}
    return {**row, "elapsed_ms": (perf_counter() - start) * 1000}


def calibrate(client, target):
    # Account for the serving model's chat template using actual usage.
    pad = 8
    for _ in range(4):
        prompt = " A" * pad + SUFFIX
        row = request(client, prompt, 1)
        if "error" in row:
            raise RuntimeError(f"校准失败 {row['error']}")
        if row["prompt"] == target:
            return prompt
        pad += target - row["prompt"]
        if pad < 0:
            break
    raise RuntimeError(f"无法精确构造 {target} tokens 输入")


def summarize(rows, seconds):
    good = [r for r in rows if "error" not in r]
    result = dict(requests=len(rows), success=len(good), seconds=seconds,
                  failure_rate=1 - len(good) / len(rows),
                  timeouts=sum(r.get("error") == "timeout" for r in rows),
                  tokens_s=sum(r["output"] for r in good) / seconds)
    for key in ("ttft_ms", "elapsed_ms"):
        values = sorted(r[key] for r in good)
        result[key] = {"median": median(values), "p95": values[ceil(.95 * len(values)) - 1]} if values else None
    return result


def run(client, prompt, target, output, concurrency, repeats):
    def one(_):
        return request(client, prompt, output, target)

    warmup = one(0)
    if "error" in warmup:
        raise RuntimeError(f"预热失败 {warmup}")
    started = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = perf_counter()
        rows = list(pool.map(one, range(concurrency * repeats)))
        seconds = perf_counter() - start
    return dict(started_utc=started, concurrency=concurrency, prompt_tokens=target,
                max_tokens=output, warmup=warmup, rows=rows, summary=summarize(rows, seconds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ollama", "vllm"], required=True)
    parser.add_argument("--concurrency", type=int, choices=[1, 2, 4, 8, 16, 32], nargs="+", default=[1])
    parser.add_argument("--inputs", type=int, choices=[256, 512, 1024, 2048, 4096], nargs="+", default=[256])
    parser.add_argument("--output", type=int, choices=[16, 32, 64, 128], default=32)
    parser.add_argument("--repeats", type=int, choices=range(1, 101), default=5, metavar="1..100")
    args = parser.parse_args()
    if len(args.inputs) > 1 and len(args.concurrency) > 1:
        parser.error("每轮只改变一个变量")
    if args.backend == "ollama" and max(args.inputs) + args.output > 4096:
        parser.error("本地实验限制输入与输出总计不超过 4096 tokens")
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path("logs") / f"day19-{args.backend}-{now}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with generation_client(args.backend) as client:
        if args.backend == "vllm":
            check_vllm(client)
        print(path, flush=True)
        with path.open("x", encoding="utf-8") as log:
            for target in args.inputs:
                prompt = calibrate(client, target)
                for c in args.concurrency:
                    report = run(client, prompt, target, args.output, c, args.repeats)
                    report.update(backend=args.backend, model=getattr(client, "model", MODEL),
                                  repeats=args.repeats, padding=prompt.count(" A"))
                    print(json.dumps(report), file=log, flush=True)
                    print(target, c, report["summary"], flush=True)
                    if report["summary"]["success"] != len(report["rows"]):
                        raise SystemExit("本组有失败请求，已保存样本，停止加压")


if __name__ == "__main__":
    main()
