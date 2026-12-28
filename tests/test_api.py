import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from app.api import create_app
from app.service import CampusService


def row(key, text, topic="迎新", grade=2026):
    return {"chunk_id": key, "embedding": [1., 0.], "topic": topic, "text": text,
            "applicable_grade": grade, "citation": {"title": "通知", "sections": ["报名"],
                                                   "url": "https://example.org/notice"}}


def service_with(rows, draft):
    def chat(request):
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(draft)}})

    encoder = Mock()
    encoder.encode.return_value = np.array([[1., 0.]])
    scorer = Mock()
    scorer.score.side_effect = lambda question, texts: [0.] * len(texts)
    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(chat))
    return CampusService(rows, encoder, scorer, client)


def test_reuse_real_chain_and_preserve_citation_number():
    rows = [row("a", "迎新系统通知"), row("b", "请上传附件")]
    service = service_with(rows, {"supported": True, "quote": "上传附件", "citation": 2,
                                  "answer": "请上传附件。"})
    factory = Mock(return_value=service)
    with TestClient(create_app(factory)) as client:
        assert client.get("/health").json() == {"status": "ok", "busy": False}
        query = {"question": "  需要什么材料？  "}
        hits = client.post("/retrieve", json=query).json()["hits"]
        assert [h["chunk_id"] for h in hits] == ["a", "b"]
        assert "embedding" not in hits[0]
        assert client.post("/ask", json=query).json() == {
            "action": "answer", "answer": "请上传附件。 [2]", "citations": [hits[1]], "missing": []}
        factory.assert_called_once_with()
        service.encoder.encode.assert_called_with(["需要什么材料？"])
        assert not service.client.is_closed
    assert service.client.is_closed


@pytest.mark.parametrize("query", [{}, {"question": "   "}, {"question": "？"},
                                   {"question": "题" * 501}, {"question": "问？" * 6},
                                   {"question": "问", "model": "other"}])
def test_invalid_input_never_runs_models(query):
    service = Mock()
    with TestClient(create_app(lambda: service)) as client:
        for path in ("/retrieve", "/ask"):
            assert client.post(path, json=query).status_code == 422
        assert not service.method_calls


def test_empty_results_skip_generation():
    service = service_with([row("a", "说明")], None)
    # Supply an empty retrieval at chain construction through the lexical and dense filters.
    with TestClient(create_app(lambda: service)) as client:
        query = {"question": "2025级转专业时间？"}
        assert client.post("/retrieve", json=query).json() == {"hits": []}
        result = client.post("/ask", json=query).json()
        assert result["action"] == "insufficient"
        assert result["citations"] == []
        assert result["answer"] == "未检索到相关资料。"


def test_clarify_does_not_need_ollama():
    service = service_with([row("a", "转专业申请表", "转专业")], None)
    with TestClient(create_app(lambda: service)) as client:
        r = client.post("/ask", json={"question": "我想转入山财计科，纸质申请表哪天之前交？"})
        assert r.json()["action"] == "clarify"
        assert r.json()["missing"] == ["入学年级"]


@pytest.mark.parametrize("grade,quote", [(2025, "上传附件"), (2026, "请交钱")])
def test_inapplicable_or_fabricated_citation(grade, quote):
    service = service_with([row("a", "上传附件", grade=grade)],
                           {"supported": True, "answer": quote, "quote": quote, "citation": 1})
    with TestClient(create_app(lambda: service)) as client:
        result = client.post("/ask", json={"question": "2026级迎新需要什么？"}).json()
        assert result["action"] == "insufficient"
        assert result["citations"] == []


@pytest.mark.parametrize("error,status", [(httpx.ReadTimeout("private"), 504),
                                           (httpx.ConnectError("private"), 503),
                                           (ValueError("private"), 502)])
def test_errors_do_not_disclose_backend_details(error, status):
    service = Mock()
    service.ask.side_effect = error
    with TestClient(create_app(lambda: service)) as client:
        response = client.post("/ask", json={"question": "问"})
        assert response.status_code == status
        assert "private" not in response.text


def test_timeout_keeps_worker_busy_and_health_responsive():
    started, release = Event(), Event()

    def block(question):
        started.set()
        release.wait(4)
        return []

    service = Mock()
    service.retrieve.side_effect = block
    query = {"question": "查资料"}
    with TestClient(create_app(lambda: service, timeout=.25, workers=1, queue_size=0)) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.post, "/retrieve", json=query)
            try:
                assert started.wait(2)
                assert client.get("/health").json()["busy"]
                assert pending.result(timeout=2).status_code == 504
                assert client.post("/ask", json=query).status_code == 503
                service.ask.assert_not_called()
            finally:
                release.set()
        deadline = monotonic() + 2
        while client.get("/health").json()["busy"]:
            assert monotonic() < deadline
            sleep(.01)
        assert client.post("/retrieve", json=query).status_code == 200
    service.close.assert_called_once()

def test_invalid_upstream_reference_never_indexes_from_end():
    service = Mock()
    service.ask.return_value = {"hits": [{"id": "a", "entity": row("a", "说明")}],
                                "action": "answer", "answer": "说明", "citations": [0]}
    with TestClient(create_app(lambda: service)) as client:
        response = client.post("/ask", json={"question": "说明？"})
        assert response.status_code == 502


def test_second_retrieval_can_progress_during_generation(monkeypatch):
    started, release = Event(), Event()
    service = service_with([row("a", "请上传附件")], {})

    def slow_generation(*args, **kwargs):
        assert service.generation_slot.locked()
        started.set()
        assert release.wait(5)
        return {"action": "answer", "answer": "请上传附件。", "citations": [1]}

    monkeypatch.setattr("app.service.assess", slow_generation)
    query = {"question": "需要什么材料？"}
    with TestClient(create_app(lambda: service)) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.post, "/ask", json=query)
            try:
                assert started.wait(2)
                assert client.post("/retrieve", json=query).status_code == 200
                assert not first.done()
            finally:
                release.set()
            assert first.result().status_code == 200
