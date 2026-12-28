"""Isolated local Ollama crossover. Never writes to the shared model directory."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from threading import Barrier
from time import perf_counter, sleep

import httpx

from scripts.day19_bench import calibrate, request, run


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def pair(client, prompt, pool):
    gate = Barrier(2, timeout=5)

    def send():
        gate.wait()
        start = perf_counter()
        row = request(client, prompt, 32, 256)
        return dict(row, start=start, end=perf_counter())

    tasks = [pool.submit(send) for _ in range(2)]
    return timeline([task.result() for task in tasks])


def timeline(rows):
    if len(rows) != 2 or any("error" in r for r in rows):
        raise ValueError("成对请求缺失或失败")
    origin = min(r["start"] for r in rows)
    starts = [(r["start"] - origin) * 1000 for r in rows]
    first = [s + r["ttft_ms"] for s, r in zip(starts, rows)]
    ends = [(r["end"] - origin) * 1000 for r in rows]
    return dict(start_ms=starts, first_ms=first, end_ms=ends,
                overlap_ms=min(ends) - max(first))


def trial(client, order):
    for _ in range(60):
        try:
            version = client.get("/api/version").raise_for_status().json()["version"]
            break
        except httpx.TransportError:
            sleep(.2)
    else:
        raise RuntimeError("测试服务未就绪")
    prompt = calibrate(client, 256)
    model = client.get("/api/ps").raise_for_status().json()["models"][0]
    if model["context_length"] != 4096 or model["size"] != model["size_vram"]:
        raise RuntimeError("上下文或 GPU 加载比例不一致")
    groups = []
    for concurrency in order:
        # Warm both slots before a concurrent measurement.
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair(client, prompt, pool)
        group = run(client, prompt, 256, 32, concurrency, 20 // concurrency)
        groups.append(group)
        print(concurrency, group["summary"], flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pairs = [pair(client, prompt, pool) for _ in range(5)]
    return dict(version=version, model=model, groups=groups, pairs=pairs)


def main():
    image = docker("inspect", "-f", "{{.Image}}", "campus-rag-ollama-1")
    models = Path("models/ollama").resolve(strict=True)
    path = Path("logs") / datetime.now(timezone.utc).strftime("parallel-%Y%m%dT%H%M%S%fZ")
    path.mkdir(parents=True)
    print(path, flush=True)
    for index, parallel in enumerate([1, 2, 2, 1], start=1):
        print("round", index, "parallel", parallel, flush=True)
        container = docker(
            "run", "--rm", "-d", "--gpus", "all", "--pull=never",
            "-p", "127.0.0.1:21434:11434", "-v", f"{models}:/root/.ollama/models:ro",
            "-e", f"OLLAMA_NUM_PARALLEL={parallel}", "-e", "OLLAMA_NOPRUNE=1",
            "-e", "OLLAMA_CONTEXT_LENGTH=4096", "-e", "OLLAMA_DEBUG=1",
            "-e", "OLLAMA_MAX_LOADED_MODELS=1", image)
        try:
            with httpx.Client(base_url="http://127.0.0.1:21434", trust_env=False,
                              timeout=45) as client:
                result = trial(client, [1, 2] if index <= 2 else [2, 1])
            with (path / f"{index}.log").open("w") as log:
                subprocess.run(["docker", "logs", container], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if f"runner.parallel={parallel} " not in (path / f"{index}.log").read_text():
                raise RuntimeError("服务端并行度未确认")
            result.update(image=image, parallel=parallel)
            (path / f"{index}.json").write_text(json.dumps(result, indent=2))
        finally:
            docker("stop", container)


if __name__ == "__main__":
    main()
