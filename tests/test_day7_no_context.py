import json

import httpx
import pytest

from app.llm.ollama import MODEL, OPTIONS, URL, ask


def test_no_labels_evidence_or_history():
    questions = ["申请表几点交？", "面试会议号是多少？"]
    seen = []

    def reply(request):
        assert request.url.path == "/api/chat"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"done": True, "message": {"content": "无法确定"}})

    with httpx.Client(base_url=URL, transport=httpx.MockTransport(reply)) as client:
        for q in questions:
            assert ask(client, q)["message"]["content"] == "无法确定"
    assert seen == [
        {"model": MODEL, "stream": False, "options": OPTIONS,
         "messages": [{"role": "user", "content": q}]} for q in questions
    ]


@pytest.mark.parametrize("payload", [
    {"done": False, "message": {"content": "部分输出"}},
    {"done": True, "message": {"content": "  "}},
    {"done": True},
])
def test_no_silent_success(payload):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    with httpx.Client(base_url=URL, transport=transport) as client:
        with pytest.raises(ValueError, match="未收到"):
            ask(client, "问题")


def test_empty_question_and_unavailable_model():
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    with httpx.Client(base_url=URL, transport=transport) as client:
        with pytest.raises(ValueError, match="问题为空"):
            ask(client, " ")
        with pytest.raises(httpx.HTTPStatusError):
            ask(client, "问题")
