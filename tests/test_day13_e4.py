from unittest.mock import Mock

import pytest

from scripts import day13_e4 as bench


def test_warmup_excluded_and_throughput_counts_all_units(monkeypatch):
    clock = iter([0, 10, 10, 11, 11, 14, 14, 16])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    fn = Mock(return_value=None)
    report = bench.measure(fn, units=8)
    assert fn.call_count == 4
    assert report["warmup_s"] == 10
    assert report["median_ms"] == 2000
    assert report["units_per_s"] == 4


def test_decode_uses_total_generated_tokens_and_decode_duration():
    fn = Mock(side_effect=[None] + [
        {"eval_count": n, "eval_duration": seconds * 10**9,
         "prompt_eval_count": 1000, "done_reason": "stop"}
        for n, seconds in [(10, 1), (15, 1), (5, 4)]
    ])
    result = bench.measure(fn)
    assert result["decode_tokens_s"] == 5
    assert len(result["generations"]) == bench.REPEATS


def test_reject_invalid_measurement_units():
    with pytest.raises(ValueError, match="大于零"):
        bench.measure(lambda: None, 0)


def test_memory_query_preserves_reported_free(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **k: "1250, 6680\n")
    assert bench.memory() == {"used": 1250, "free": 6680}


def test_monitor_reports_driver_failure(monkeypatch):
    monkeypatch.setattr(bench, "memory", Mock(side_effect=OSError("driver")))
    samples, errors = [], []
    bench.monitor(bench.threading.Event(), samples, errors)
    assert samples == [] and errors == ["driver"]


def test_generation_failure_releases_loaded_model(monkeypatch):
    unload = Mock()
    monkeypatch.setattr(bench, "unload", unload)
    monkeypatch.setattr(bench, "memory", lambda: {})
    monkeypatch.setattr(bench, "ask", Mock(side_effect=RuntimeError("模型失败")))
    client = Mock()
    with pytest.raises(RuntimeError, match="模型失败"):
        bench.run("llm", ("q", [], [], "prompt"), client, {})
    unload.assert_called_once_with(client)


def test_refuse_to_report_success_if_model_still_resident(monkeypatch):
    monkeypatch.setattr(bench, "sleep", lambda _: None)
    monkeypatch.setattr(bench, "current_models", lambda _: [{"name": bench.MODEL}])
    with pytest.raises(RuntimeError, match="卸载"):
        bench.unload(Mock())
