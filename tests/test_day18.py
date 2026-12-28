import json

import httpx
import pytest

from app.chains.evidence import FORMAT, SYSTEM, _parse
from app.llm.backend import VLLMClient, ask, generation_client
from app.llm.ollama import OPTIONS


def test_default_and_explicit_backend(monkeypatch):
    monkeypatch.delenv("CAMPUS_LLM_BACKEND", raising=False)
    with generation_client() as client:
        assert not isinstance(client, VLLMClient)
        assert "authorization" not in client.headers
    monkeypatch.setenv("CAMPUS_LLM_BACKEND", "vllm")
    monkeypatch.setenv("CAMPUS_VLLM_MODEL", "campus")
    monkeypatch.setenv("CAMPUS_VLLM_API_KEY", "test-only")
    monkeypatch.setenv("CAMPUS_VLLM_PORT", "18001")
    with generation_client() as client:
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:18001"
    with pytest.raises(ValueError):
        generation_client("unknown")


@pytest.mark.parametrize("port,model,key", [
    ("0", "m", "k"), ("65536", "m", "k"), ("80@remote", "m", "k"),
    ("80", " ", "k"), ("80", "m", ""), ("80", "m", "a\nb"),
])
def test_invalid_config(port, model, key):
    with pytest.raises(ValueError):
        VLLMClient(port, model, key)


def call(reply):
    def handle(request):
        assert str(request.url) == "http://127.0.0.1:18001/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-only"
        data = json.loads(request.content)
        assert data["model"] == "campus"
        assert data["messages"] == [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": "问题"}]
        assert data["response_format"]["json_schema"]["schema"] == FORMAT
        assert data["max_tokens"] == OPTIONS["num_predict"]
        if isinstance(reply, Exception):
            raise reply
        return reply

    with VLLMClient("18001", "campus", "test-only",
                    transport=httpx.MockTransport(handle)) as client:
        return _parse(ask(client, "问题", system=SYSTEM, output_format=FORMAT))


def completion(content, reason="stop"):
    return httpx.Response(200, json={"choices": [
        {"message": {"content": content}, "finish_reason": reason}]})


def test_evidence_contract():
    draft = dict(supported=True, citation=1, quote="原文", answer="回答")
    assert call(completion(json.dumps(draft))) == draft


@pytest.mark.parametrize("reply", [
    completion(""), completion("{}"), completion("not json"),
    completion("{}", "length"), completion("{}", "content_filter"),
    httpx.Response(200, json={"choices": []}),
])
def test_reject_bad_draft(reply):
    with pytest.raises(ValueError):
        call(reply)


@pytest.mark.parametrize("status", [307, 401, 503])
def test_no_fallback_or_redirect(status):
    with pytest.raises(httpx.HTTPStatusError):
        call(httpx.Response(status, headers={"Location": "https://example.org"}))


def test_timeout_propagates():
    with pytest.raises(httpx.ReadTimeout):
        call(httpx.ReadTimeout("timeout"))


def test_replay_requires_joined_metadata(monkeypatch):
    from scripts import day18_compare as replay

    row = {"chunk_id": replay.CHUNK, "text": "可以同时选择填报二个志愿专业。"}
    monkeypatch.setattr(replay, "load_rows", lambda: [row])
    with pytest.raises(RuntimeError, match="元数据"):
        replay.fixed_hits()
    row.update(topic="转专业", applicable_grade=2024, citation={"title": "通知"})
    with pytest.raises(RuntimeError, match="适用范围"):
        replay.fixed_hits()
    row["applicable_grade"] = 2025
    assert replay.fixed_hits()[0]["entity"] == row


@pytest.mark.parametrize("anonymous,authorized,models,error", [
    (401, 200, [{"id": "campus"}], None),
    (200, 200, [], RuntimeError),
    (307, 200, [], RuntimeError),
    (401, 401, [], httpx.HTTPStatusError),
    (401, 200, [{"id": "other"}], RuntimeError),
    (401, 200, None, RuntimeError),
])
def test_cloud_preflight(anonymous, authorized, models, error):
    from scripts.day18_compare import check_vllm

    calls = []

    def handle(request):
        assert request.method == "GET" and request.url.path == "/v1/models"
        calls.append(request.headers.get("authorization"))
        return httpx.Response(anonymous if len(calls) == 1 else authorized,
                              json={"data": models})

    with VLLMClient("18001", "campus", "test-only",
                    transport=httpx.MockTransport(handle)) as client:
        if error:
            with pytest.raises(error):
                check_vllm(client)
        else:
            check_vllm(client)
    assert calls == ([None, "Bearer test-only"] if anonymous == 401 else [None])


@pytest.mark.parametrize("answer,expected", [
    ("可以填报二个志愿专业。 [1]", True), ("可以填报两个志愿 [1]", True),
    ("最多填报 2 个志愿。 [1]", True), ("可以填报12个志愿。 [1]", False),
    ("不能填报两个志愿。 [1]", False), ("可填三个志愿。 [1]", False),
])
def test_replay_checks_number_and_citation(answer, expected):
    from scripts.day18_compare import passed_case

    result = dict(answer=answer, action="answer", citations=[1])
    assert passed_case(result, "可以同时选择填报二个志愿专业。") is expected
    assert not passed_case(result, "没有相关材料")
    assert not passed_case(dict(result, citations=[]), "二个志愿专业")


def test_replay_preserves_partial_result_on_failure(tmp_path, monkeypatch):
    from scripts import day18_compare as replay

    path = tmp_path / "record.jsonl"
    monkeypatch.setattr(replay, "fixed_hits", lambda: [{"entity": {"text": "二个志愿专业"}}])
    monkeypatch.setattr(replay, "assess", lambda *a: dict(
        action="answer", citations=[1], answer="两个志愿 [1]"))
    monkeypatch.setenv("CAMPUS_VLLM_API_KEY", "test-secret")
    monkeypatch.setenv("CAMPUS_VLLM_MODEL", "campus")

    def fail(client):
        raise RuntimeError("test-secret")

    monkeypatch.setattr(replay, "check_vllm", fail)
    with pytest.raises(RuntimeError):
        replay.compare("vllm", path)
    text = path.read_text()
    assert "test-secret" not in text
    first, second = map(json.loads, text.splitlines())
    assert first["passed"] and not second["passed"]
    assert second["error"] == "RuntimeError"
