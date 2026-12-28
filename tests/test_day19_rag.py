import json

import httpx
from fastapi.testclient import TestClient
import numpy as np
import pytest
from unittest.mock import Mock

from app.api import create_app
from app.service import CampusService
from scripts import day19_rag_bench as rag


def _fake_service():
    rows = [{
        "chunk_id": "a", "embedding": [1., 0.], "topic": "迎新",
        "text": "需要上传材料附件。", "applicable_grade": 2026,
        "citation": {"title": "通知", "sections": ["报名"], "url": "https://example.org/n"},
    }]
    draft = {"supported": True, "quote": "上传材料附件", "citation": 1, "answer": "请上传附件。"}

    def chat(request):
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(draft)}})

    encoder = Mock()
    encoder.encode.return_value = np.array([[1., 0.]])
    scorer = Mock()
    scorer.score.side_effect = lambda q, texts: [1.0] * len(texts)
    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(chat))
    return CampusService(rows, encoder, scorer, client)


def test_summarize_counts_statuses_and_percentiles():
    rows = [
        {"status": 200, "action": "answer", "elapsed_ms": 100.0},
        {"status": 200, "action": "answer", "elapsed_ms": 200.0},
        {"status": 200, "action": "clarify", "elapsed_ms": 300.0},
        {"status": 503, "error": "http_503", "elapsed_ms": 5.0},
        {"status": 504, "error": "http_504", "elapsed_ms": 60000.0},
    ]
    summary = rag.summarize(rows, 2.0)
    assert summary["requests"] == 5
    assert summary["success"] == 3
    assert summary["failure_rate"] == pytest.approx(2 / 5)
    assert summary["http_503"] == 1
    assert summary["queue_full"] == 0
    assert summary["timeouts_504"] == 1
    assert summary["req_s"] == pytest.approx(1.5)
    assert summary["actions"] == {"answer": 2, "clarify": 1}
    assert summary["elapsed_ms"] == {"count": 3, "median": 200.0, "p95": 300.0}


def test_summarize_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        rag.summarize([], 1.0)
    with pytest.raises(ValueError):
        rag.summarize([{"status": 503, "elapsed_ms": 1.0}], 0)


def test_validate_local_url():
    assert rag.validate_local_url("http://127.0.0.1:18002/") == "http://127.0.0.1:18002"
    assert rag.validate_local_url("http://localhost:8000") == "http://localhost:8000"
    for bad in ("https://127.0.0.1:8000", "http://example.com:8000", "http://10.0.0.1:8000"):
        with pytest.raises(ValueError):
            rag.validate_local_url(bad)


def test_run_group_records_stages_and_handles_burst():
    recorder = rag.StageRecorder()
    app = create_app(lambda: recorder.attach(_fake_service()), workers=2, queue_size=2)
    with TestClient(app) as client:
        report = rag.run_group(client, ["2026级迎新要传材料吗？"], 2, 2, recorder=recorder)
        assert report["mode"] == "closed_loop"
        assert report["summary"]["requests"] == 4
        assert report["summary"]["success"] == 4
        assert report["stages"]["embedding_ms"]["count"] == 4
        assert report["stages"]["rerank_ms"]["count"] == 4
        assert report["stages"]["generation_ms"]["count"] == 4
        assert report["stages"]["routes"] == {"model": 4}

        burst = rag.run_group(client, ["2026级迎新要传材料吗？"], 5, 1, burst=True, recorder=recorder)
        assert burst["mode"] == "burst"
        assert burst["summary"]["requests"] == 5
        assert burst["summary"]["success"] <= 5


def test_ask_once_handles_http_errors():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with httpx.Client(base_url="http://127.0.0.1:8000",
                      transport=httpx.MockTransport(handler)) as client:
        row = rag.ask_once(client, "问题？")
    assert row["status"] == 0
    assert row["error"] == "timeout"


def test_gpu_sampling_records_peak_and_min_free(monkeypatch):
    readings = iter([{"used": 3000, "free": 5000}, {"used": 4500, "free": 3500}])
    monkeypatch.setattr(rag, "gpu_memory", lambda: next(readings, {"used": 4200, "free": 3800}))
    app = create_app(_fake_service, workers=2, queue_size=2)
    with TestClient(app) as client:
        report = rag.run_group(client, ["2026级迎新要传材料吗？"], 1, 1, sample_gpu=True)
    assert report["gpu"]["samples"] >= 1
    assert report["gpu"]["peak_used_mib"] >= 3000
    assert report["gpu"]["errors"] == []


@pytest.mark.parametrize("detail,reason", [
    ("等待队列已满，请稍后重试", "queue_full"),
    ("生成服务不可用", "upstream_unavailable"),
    ("内部消息", "http_503"),
])
def test_503_reasons(detail, reason):
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(
            lambda req: httpx.Response(503, json={"detail": detail}))) as client:
        row = rag.ask_once(client, "问题")
    assert row["error"] == reason
    assert detail not in str(row)
    s = rag.summarize([row], 1)
    assert s["http_503"] == 1 and s["queue_full"] == int(reason == "queue_full")


@pytest.mark.parametrize("body", [
    {"action": "answer", "citations": "abc"},
    {"action": [], "answer": "内容", "citations": [], "missing": []},
    {"action": "answer", "answer": " ", "citations": [], "missing": []},
])
def test_malformed_success_response(body):
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=body))) as client:
        row = rag.ask_once(client, "问题")
    assert row["error"] == "invalid_response"
    assert rag.summarize([row], 1)["success"] == 0


@pytest.mark.parametrize("bad", ["http://a:b@localhost", "http://localhost/?token=x",
                                 "http://localhost:0", "http://localhost/path"])
def test_url_cannot_store_secrets(bad):
    with pytest.raises(ValueError):
        rag.validate_local_url(bad)


def test_external_report_does_not_guess_server_configuration(tmp_path, monkeypatch):
    import sys
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["bench", "--base-url", "http://localhost:8080/",
                                     "--concurrency", "1", "--repeats", "1"])
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"action": "clarify", "citations": [],
                                         "answer": "请说明年级", "missing": ["grade"]})

    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(
        transport=httpx.MockTransport(handler), **kw))
    rag.main()
    report = json.loads(next((tmp_path / "logs").glob("*.jsonl")).read_text())
    assert report["backend"] == "external" and report["dense_backend"] is None
    assert report["workers"] is None and report["queue_size"] is None
    assert report["summary"]["actions"] == {"clarify": 1}


def test_timeout_report_saved_before_stopping(tmp_path, monkeypatch):
    from argparse import Namespace
    args = Namespace(concurrency=[1, 2], repeats=1, burst=False, sample_gpu=False,
                     backend="ollama", suite="single", base_url="", workers=2,
                     queue_size=2, timeout=5)

    calls = iter([{"status": 200}, {"status": 0, "error": "timeout", "elapsed_ms": 100}])
    monkeypatch.setattr(rag, "ask_once", lambda *a: next(calls))
    path = tmp_path / "timeout.jsonl"
    with pytest.raises(SystemExit, match="停止加压"):
        rag._execute_all(None, path, args, ["q"], recorder=None)
    summary = json.loads(path.read_text())["summary"]
    assert summary["client_timeouts"] == 1 and summary["success"] == 0


def test_only_fixture_answers_retained():
    def reply(request):
        return httpx.Response(200, json={"action": "clarify", "citations": [],
                                        "answer": "请说明年级", "missing": ["grade"]})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(reply)) as c:
        assert rag.ask_once(c, rag.MIXED_QUESTIONS[0])["answer"] == "请说明年级"
        assert "answer" not in rag.ask_once(c, "另一道题")
