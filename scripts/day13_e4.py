"""E4: one isolated, local model placement per process. No changes to the live index."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import threading
from time import perf_counter, sleep

import httpx
import torch

from app.chains.dense_qa import render
from app.ingestion.import_snapshot import load_rows
from app.llm.ollama import MODEL, URL, ask, model_info
from app.retrieval.embedding import DenseEncoder, REVISION as DENSE_REV
from app.retrieval.rerank import CrossEncoder, REVISION as RERANK_REV
from evaluation.retrieval import by_id, development
from scripts.day13_e3 import BASIC

MODES = ("cpu", "gpu", "rerank", "llm", "mixed", "both")
MIB = 1024 ** 2
REPEATS = 3


def memory():
    out = subprocess.check_output([
        "nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True)
    used, free = map(int, out.strip().split(","))
    return {"used": used, "free": free}


def monitor(stop, samples, errors):
    while not stop.is_set():
        try:
            samples.append(memory()["used"])
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            errors.append(str(exc))
            return
        stop.wait(0.1)


def measure(fn, units=1):
    if units <= 0:
        raise ValueError("每次处理数量必须大于零")
    start = perf_counter()
    fn()
    warmup = perf_counter() - start
    elapsed, generations = [], []
    for _ in range(REPEATS):
        start = perf_counter()
        result = fn()
        elapsed.append(perf_counter() - start)
        if isinstance(result, dict) and "eval_count" in result:
            generations.append({k: result[k] for k in (
                "eval_count", "eval_duration", "prompt_eval_count", "done_reason")})
    report = {"warmup_s": warmup, "times_s": elapsed, "median_ms": median(elapsed) * 1000,
              "units_per_s": units * REPEATS / sum(elapsed)}
    if generations:
        report["generations"] = generations
        report["decode_tokens_s"] = (1e9 * sum(g["eval_count"] for g in generations)
                                     / sum(g["eval_duration"] for g in generations))
    return report


def inputs(filters):
    records = by_id(json.loads(filters.read_bytes())["results"])
    case = records["T04"]
    keys = [h["id"] for h in case["filtered_pool"][:12]]
    top = case["variants"]["combined"]["ids"]
    if len(set(keys)) != 12 or len(top) != 5 or not set(top).issubset(keys):
        raise ValueError("需要同一批候选的前 12 条和精排后的 5 条")
    rows = by_id(load_rows(), "chunk_id")
    questions = by_id(development())
    q = questions["T04"]["question"]
    batch = [questions[f"T{i:02}"]["question"] for i in range(1, 9)]
    texts = [rows[k]["text"] for k in keys]
    prompt = render(q, [{"entity": rows[k]} for k in top])
    return q, batch, texts, prompt


def current_models(client):
    return client.get("/api/ps").raise_for_status().json()["models"]


def unload(client):
    client.post("/api/generate", json={"model": MODEL, "keep_alive": 0}).raise_for_status()
    for _ in range(50):
        if not any(m["name"] == MODEL for m in current_models(client)):
            return
        sleep(0.2)
    raise RuntimeError("Ollama 模型未按时卸载")


def run(mode, data, client, report):
    q, batch, texts, prompt = data
    encoder = scorer = None
    if mode in ("cpu", "gpu", "mixed", "both"):
        device = "cpu" if mode in ("cpu", "mixed") else "cuda"
        encoder = DenseEncoder(device=device)
        report["encoder"] = [device, str(encoder.model.dtype)]
        if mode in ("cpu", "gpu"):
            for size in (1, 8):
                report[f"batch_{size}"] = measure(lambda: encoder.encode(batch, size), len(batch))
    if mode in ("rerank", "mixed", "both"):
        scorer = CrossEncoder(device="cuda", batch_size=4)
        report["reranker_dtype"] = str(scorer.model.dtype)
        report["rerank"] = measure(lambda: scorer.score(q, texts), len(texts))
    if mode not in ("llm", "mixed", "both"):
        return
    report["before_llm"] = memory()

    def generate():
        return ask(client, prompt, system=BASIC)

    try:
        report["llm"] = measure(generate)
        model = next(m for m in current_models(client) if m["name"] == MODEL)
        report["ollama_mib"] = {k: model[k] / MIB for k in ("size", "size_vram")}
        report["resident"] = memory()
        if encoder and scorer:
            def serial():
                encoder.encode([q])
                scorer.score(q, texts)
                return generate()

            report["serial"] = measure(serial)
            report["after_serial"] = memory()
    finally:
        unload(client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filters", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = inputs(args.filters)
    digest = sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()
    folder = Path("data/processed/day13")
    folder.mkdir(exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime(f"e4_{args.mode}_%Y%m%dT%H%M%S%fZ.json")
    samples, errors, stop = [], [], threading.Event()
    reader = threading.Thread(target=monitor, args=(stop, samples, errors), daemon=True)
    with httpx.Client(base_url=URL, timeout=120) as client:
        if current_models(client):
            raise RuntimeError("Ollama 有常驻模型，请等待空闲后测量")
        report = {"mode": args.mode, "input_sha256": digest, "torch": torch.__version__,
                  "threads": torch.get_num_threads(), "dense_revision": DENSE_REV,
                  "rerank_revision": RERANK_REV, "ollama": model_info(client), "idle": memory()}
        reader.start()
        try:
            run(args.mode, data, client, report)
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stop.set()
            reader.join()
            report["monitor_errors"] = errors
            report["samples"] = len(samples)
            report["peak_mib"] = max(samples, default=None)
            if torch.cuda.is_initialized():
                report["torch_peak_mib"] = torch.cuda.max_memory_allocated() / MIB
            with path.open("x") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(path, report["peak_mib"], report.get("error", ""))
        if errors or not samples:
            raise RuntimeError("显存采样不完整")


if __name__ == "__main__":
    main()
