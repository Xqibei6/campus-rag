import json

import httpx
import pytest

from scripts import day19_bench as bench


def stream():
    events = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"content": "第一段"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 256, "completion_tokens": 32}},
    ]
    return ["", ": heartbeat", *["data: " + json.dumps(e) for e in events], "data: [DONE]"]


def test_first_content_and_usage(monkeypatch):
    clock = iter([1.25])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    result = bench.read_stream(stream(), 1)
    assert result == dict(ttft_ms=250, output=32, prompt=256, finish="length")


@pytest.mark.parametrize("missing", [3, 4, 5, 6])
def test_incomplete_sse(missing):
    lines = stream()
    lines.pop(missing)
    with pytest.raises(ValueError):
        bench.read_stream(lines, 0)


@pytest.mark.parametrize("status,error", [(503, "http_503"), (408, "http_408"),
                                          (200, "length_mismatch"), (0, "timeout")])
def test_failures(status, error):
    def handler(request):
        if status == 0:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(status, text="\n\n".join(stream()))

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as c:
        assert bench.request(c, "q", 32, 512)["error"] == error


def test_stats_include_failures_in_denominator():
    rows = [dict(ttft_ms=i, elapsed_ms=i + 1, output=32) for i in range(1, 21)]
    rows.append({"error": "timeout"})
    result = bench.summarize(rows, 10)
    assert result["failure_rate"] == pytest.approx(1 / 21)
    assert result["tokens_s"] == 64
    assert result["ttft_ms"] == {"median": 10.5, "p95": 19}
    assert result["timeouts"] == 1
    assert bench.summarize(rows[-1:], 1)["elapsed_ms"] is None


def test_calibration_and_repeats(monkeypatch):
    def fake(client, prompt, output, expected=None):
        return dict(prompt=prompt.count(" A") + 55, output=output, ttft_ms=1, elapsed_ms=2)
    monkeypatch.setattr(bench, "request", fake)
    prompt = bench.calibrate(None, 256)
    assert prompt.count(" A") == 201
    result = bench.run(None, prompt, 256, 32, 2, 3)
    assert len(result["rows"]) == result["summary"]["success"] == 6
    with pytest.raises(RuntimeError):
        bench.calibrate(None, 8)


def test_partial_failure_saved_before_stopping(monkeypatch, tmp_path):
    import sys
    from contextlib import nullcontext

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["bench", "--backend", "ollama", "--concurrency", "1", "4"])
    monkeypatch.setattr(bench, "generation_client", lambda _: nullcontext(None))
    monkeypatch.setattr(bench, "calibrate", lambda *_: " A")
    seen = []

    def run(client, prompt, target, output, concurrency, repeats):
        seen.append(concurrency)
        rows = [dict(ttft_ms=10, elapsed_ms=20, output=32), {"error": "timeout"}]
        return dict(rows=rows, summary=bench.summarize(rows, 1))

    monkeypatch.setattr(bench, "run", run)
    with pytest.raises(SystemExit, match="停止加压"):
        bench.main()
    assert seen == [1]
    report = json.loads(next((tmp_path / "logs").glob("*.jsonl")).read_text())
    assert report["summary"]["timeouts"] == 1


def test_match_only_timed_gpu_window_and_check_lengths():
    from scripts.day19_report import gpu_samples, verify

    samples = list(gpu_samples([
        "2026/12/28 21:00:00.000, 12000, 12081, 10",
        "2026/12/28 21:00:01.000, 23000, 1081, 88",
    ], 8))
    rows = [dict(prompt=256, output=32, ttft_ms=5, elapsed_ms=100)]
    group = dict(rows=rows, concurrency=1, repeats=1, prompt_tokens=256, max_tokens=32,
                 started_utc="2026-12-28T13:00:00+00:00", summary=bench.summarize(rows, 1))
    assert verify(group, samples)["peak_mib"] == 12000
    with pytest.raises(ValueError, match="时间偏移"):
        verify(group, [])
    rows[0]["prompt"] = 128
    with pytest.raises(ValueError, match="长度"):
        verify(group, samples)
