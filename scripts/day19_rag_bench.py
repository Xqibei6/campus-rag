"""E4 end-to-end RAG benchmark via FastAPI /ask."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
from threading import Barrier, Event, Lock, Thread
from time import perf_counter
from urllib.parse import urlparse

from fastapi.testclient import TestClient
import httpx

from app.api import Answer, create_app
from app.llm.backend import generation_client
from app.service import load_service
from scripts.day18_compare import QUESTION, check_vllm

MIXED_QUESTIONS = (
    QUESTION,
    "山财2026年手机预报到时申请绿色通道，填写信息后还要传材料吗？",
    "我想转入山财计科，纸质申请表哪天之前交？",
    "2025级转专业能填几个志愿？转人工智能的面试占比是多少？",
)


def percentile_summary(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "median": median(ordered),
        "p95": ordered[ceil(0.95 * len(ordered)) - 1],
    }


def summarize(rows, seconds):
    if not rows or seconds <= 0:
        raise ValueError("需要正数的压测样本和总耗时")
    good = [r for r in rows if r.get("status") == 200 and "error" not in r]
    status_counts = Counter(str(r.get("status", "err")) for r in rows)
    actions = Counter(r["action"] for r in good if "action" in r)
    errors = Counter(r["error"] for r in rows if "error" in r)
    return {
        "requests": len(rows),
        "success": len(good),
        "seconds": seconds,
        "failure_rate": 1 - len(good) / len(rows),
        "http_503": status_counts.get("503", 0),
        "queue_full": errors["queue_full"],
        "upstream_unavailable": errors["upstream_unavailable"],
        "client_timeouts": errors["timeout"],
        "errors": dict(sorted(errors.items())),
        "timeouts_504": status_counts.get("504", 0),
        "status_counts": dict(sorted(status_counts.items())),
        "actions": dict(sorted(actions.items())),
        "req_s": len(good) / seconds,
        "elapsed_ms": percentile_summary([r["elapsed_ms"] for r in good]),
    }


def ask_once(client, question):
    start = perf_counter()
    try:
        response = client.post("/ask", json={"question": question})
    except httpx.TimeoutException:
        return {"question": question, "status": 0, "error": "timeout",
                "elapsed_ms": (perf_counter() - start) * 1000}
    except httpx.HTTPError:
        return {"question": question, "status": 0, "error": "transport",
                "elapsed_ms": (perf_counter() - start) * 1000}
    elapsed = (perf_counter() - start) * 1000
    row = {"question": question, "status": response.status_code, "elapsed_ms": elapsed}
    if response.status_code == 200:
        try:
            body = Answer.model_validate(response.json(), strict=True)
            if not body.answer.strip():
                raise ValueError("empty answer")
            row["action"] = body.action
            row["citations"] = len(body.citations)
            # Only retain answer text for the built-in public benchmark fixtures.
            if question in MIXED_QUESTIONS:
                row["answer"] = body.answer
                row["source_ids"] = [c.chunk_id for c in body.citations]
        except (ValueError, TypeError):
            row["error"] = "invalid_response"
    elif response.status_code == 503:
        # Preserve unknown 503s without logging potentially private response text.
        row["error"] = "http_503"
        try:
            detail = response.json().get("detail")
            if detail == "等待队列已满，请稍后重试":
                row["error"] = "queue_full"
            elif detail == "生成服务不可用":
                row["error"] = "upstream_unavailable"
        except (ValueError, AttributeError):
            pass
    else:
        row["error"] = f"http_{response.status_code}"
    return row


class StageRecorder:
    """Thread-safe timing wrapper for embedding, rerank and generation stages."""

    def __init__(self):
        self._lock = Lock()
        self._routes = Counter()
        self._samples = {"embedding_ms": [], "rerank_ms": [], "generation_ms": []}

    def reset(self):
        with self._lock:
            self._routes.clear()
            for values in self._samples.values():
                values.clear()

    def snapshot(self):
        with self._lock:
            timings = {name: percentile_summary(list(values))
                       for name, values in self._samples.items()}
            return {**timings, "routes": dict(self._routes)}

    def attach(self, service):
        ask = service.ask

        def tracked_ask(question):
            result = ask(question)
            with self._lock:
                self._routes[result.get("route", result["action"])] += 1
            return result

        service.ask = tracked_ask
        targets = (
            (service.encoder, "encode", "embedding_ms"),
            (service.scorer, "score", "rerank_ms"),
            (service.client, "post", "generation_ms"),
        )
        for obj, method, key in targets:
            original = getattr(obj, method)

            def wrapped(*args, _orig=original, _key=key, **kwargs):
                t0 = perf_counter()
                try:
                    return _orig(*args, **kwargs)
                finally:
                    dt = (perf_counter() - t0) * 1000
                    with self._lock:
                        self._samples[_key].append(dt)

            setattr(obj, method, wrapped)
        return service


def gpu_memory():
    out = subprocess.check_output([
        "nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=2)
    used, free = map(int, out.strip().split(","))
    return {"used": used, "free": free}


def _sample_gpu(stop, samples, errors):
    while not stop.is_set():
        try:
            samples.append(gpu_memory())
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
            return
        stop.wait(0.2)


def run_group(client, questions, concurrency, repeats, *, burst=False,
              recorder=None, sample_gpu=False):
    warmup = ask_once(client, questions[0])
    if warmup.get("status") != 200 or "error" in warmup:
        raise RuntimeError(f"预热失败 {warmup}")
    if recorder is not None:
        recorder.reset()
    total = concurrency if burst else concurrency * repeats
    gate = Barrier(concurrency, timeout=10) if burst else None

    def one(index):
        if gate is not None:
            gate.wait()
        return ask_once(client, questions[index % len(questions)])

    stop, samples, gpu_errors = Event(), [], []
    sampler = None
    if sample_gpu:
        sampler = Thread(target=_sample_gpu, args=(stop, samples, gpu_errors), daemon=True)
        sampler.start()
    started = datetime.now(timezone.utc).isoformat()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            start = perf_counter()
            rows = list(pool.map(one, range(total)))
            seconds = perf_counter() - start
    finally:
        if sampler is not None:
            stop.set()
            sampler.join(timeout=2)
    report = {
        "started_utc": started,
        "mode": "burst" if burst else "closed_loop",
        "concurrency": concurrency,
        "repeats": 1 if burst else repeats,
        "warmup": warmup,
        "rows": rows,
        "summary": summarize(rows, seconds),
    }
    if recorder is not None:
        report["stages"] = recorder.snapshot()
    if sample_gpu:
        report["gpu"] = {
            "samples": len(samples),
            "peak_used_mib": max((s["used"] for s in samples), default=None),
            "min_free_mib": min((s["free"] for s in samples), default=None),
            "errors": gpu_errors,
        }
    return report


def validate_local_url(url):
    parsed = urlparse(url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.params or parsed.query
            or parsed.fragment or parsed.port == 0):
        raise ValueError("--base-url 仅允许 http://127.0.0.1 或 http://localhost")
    port = f":{parsed.port}" if parsed.port else ""
    return f"http://{parsed.hostname}{port}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ollama", "vllm"])
    parser.add_argument("--base-url", default="")
    parser.add_argument("--concurrency", type=int, choices=[1, 2, 4, 5, 8], nargs="+", default=[1, 2])
    parser.add_argument("--repeats", type=int, choices=range(1, 51), metavar="1..50")
    parser.add_argument("--suite", choices=["single", "mixed"], default="single")
    parser.add_argument("--burst", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--queue-size", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--sample-gpu", action="store_true")
    args = parser.parse_args()

    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("超时须为正的有限秒数")
    if args.burst and args.repeats not in (None, 1):
        parser.error("突发测试只发一轮，不能同时指定多轮 repeats")
    args.repeats = args.repeats or (1 if args.burst else 3)
    if args.base_url and args.backend:
        parser.error("外部 API 的实际生成后端无法由客户端设置，请省略 --backend")
    args.backend = "external" if args.base_url else (args.backend or "ollama")
    questions = [QUESTION] if args.suite == "single" else list(MIXED_QUESTIONS)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path("logs") / f"day19-rag-{args.backend}-{now}.jsonl"
    path.parent.mkdir(exist_ok=True)

    if args.base_url:
        base_url = args.base_url = validate_local_url(args.base_url)
        with httpx.Client(base_url=base_url, timeout=args.timeout + 15,
                          trust_env=False, follow_redirects=False) as client:
            health = client.get("/health").raise_for_status().json()
            if health.get("status") != "ok":
                raise RuntimeError(f"健康检查异常: {health}")
            _execute_all(client, path, args, questions, recorder=None)
        return

    os.environ["CAMPUS_LLM_BACKEND"] = args.backend
    if args.backend == "vllm":
        with generation_client("vllm") as vllm:
            check_vllm(vllm)
        print("鉴权和模型名称检查通过", flush=True)

    recorder = StageRecorder()
    app = create_app(lambda: recorder.attach(load_service()),
                     timeout=args.timeout, workers=args.workers, queue_size=args.queue_size)
    with TestClient(app) as client:
        _execute_all(client, path, args, questions, recorder=recorder)


def _execute_all(client, path, args, questions, *, recorder):
    print(path, flush=True)
    with path.open("x", encoding="utf-8") as log:
        for c in args.concurrency:
            report = run_group(client, questions, c, args.repeats,
                               burst=args.burst, recorder=recorder,
                               sample_gpu=args.sample_gpu)
            report.update(
                backend=args.backend,
                dense_backend=None if args.base_url else os.getenv("CAMPUS_DENSE_BACKEND", "snapshot"),
                workers=None if args.base_url else args.workers,
                queue_size=None if args.base_url else args.queue_size,
                api_timeout_s=None if args.base_url else args.timeout,
                client_timeout_s=args.timeout + 15 if args.base_url else None,
                gpu_scope="client_host" if args.sample_gpu else None,
                suite=args.suite,
                base_url=args.base_url or "in-process",
            )
            print(json.dumps(report, ensure_ascii=False), file=log, flush=True)
            print(c, report["summary"], report.get("stages", {}),
                  report.get("gpu", {}), flush=True)
            # A timeout can leave inference running after the HTTP response.
            # Do not contaminate another group with outstanding work.
            if any(r["status"] in (0, 504) for r in report["rows"]):
                raise SystemExit("存在超时或传输失败，已保存本组并停止加压")


if __name__ == "__main__":
    main()
