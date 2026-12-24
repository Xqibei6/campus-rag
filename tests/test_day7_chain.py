import json
from unittest.mock import Mock

import httpx
import pytest

from app.chains import dense_qa
from app.llm.ollama import URL, model_info


def test_prompt_and_evidence_pass_through(monkeypatch):
    encoder = Mock()
    encoder.encode.return_value = ["query-vector"]
    hits = [{"id": str(i), "entity": {
        "text": f"正文{i}", "applicable_grade": year,
        "citation": {"title": "通知", "sections": ["转入"], "url": "local"},
    }} for i, year in enumerate([2023, 2025, None])]
    search = Mock(return_value=hits)
    monkeypatch.setattr(dense_qa, "search_chunks", search)

    def respond(request):
        messages = json.loads(request.content)["messages"]
        assert messages[0] == {"role": "system", "content": "测试用语 {保留}"}
        assert len(messages) == 2
        text = messages[1]["content"]
        assert text.startswith("学生问题\n什么时候？")
        assert text.index("[1]") < text.index("2023") < text.index("[2]") < text.index("2025")
        assert "正文2" in text and "null" in text
        return httpx.Response(200, json={"done": True, "message": {"content": "[2]"}})

    with httpx.Client(base_url=URL, transport=httpx.MockTransport(respond)) as client:
        chain = dense_qa.build_chain(encoder, "database", client, "测试用语 {保留}")
        record = chain.invoke("什么时候？")
    search.assert_called_once_with("database", "query-vector", 5)
    assert record["hits"] == hits
    assert record["response"]["message"]["content"] == "[2]"


def test_retrieval_failure_stops_generation(monkeypatch):
    monkeypatch.setattr(dense_qa, "search_chunks", Mock(side_effect=RuntimeError("检索失败")))
    ollama = Mock()
    encoder = Mock()
    encoder.encode.return_value = ["query"]
    with pytest.raises(RuntimeError, match="检索失败"):
        dense_qa.build_chain(encoder, None, ollama, "测试").invoke("问题")
    ollama.post.assert_not_called()


def test_empty_prompt_or_question():
    with pytest.raises(ValueError, match="提示词"):
        dense_qa.build_chain(None, None, None, " ")
    with pytest.raises(ValueError, match="问题为空"):
        dense_qa.build_chain(None, None, None, "测试").invoke(" ")


def test_missing_model():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"models": []}))
    with httpx.Client(base_url=URL, transport=transport) as client:
        with pytest.raises(RuntimeError, match="缺少"):
            model_info(client)


def test_dev_questions_exclude_labels_and_preserve_order():
    from scripts.day7_ask import select_questions

    questions = select_questions(["N02", "T03"])
    assert list(questions) == ["N02", "T03"]
    assert all(isinstance(q, str) for q in questions.values())


@pytest.mark.parametrize("ids", [[], ["T01", "T01"], ["unknown"]])
def test_invalid_selection(ids):
    from scripts.day7_ask import select_questions

    with pytest.raises(ValueError, match="开发题"):
        select_questions(ids)


def test_evidence_only_preserves_exact_same_input(monkeypatch):
    hits = [{"id": "a", "entity": {"citation": {"title": "标题", "sections": []},
                                  "applicable_grade": 2025, "text": "原始证据"}}]
    monkeypatch.setattr(dense_qa, "search_chunks", Mock(return_value=hits))
    encoder = Mock()
    encoder.encode.return_value = ["vector"]
    messages = []

    def capture(request):
        messages.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"done": True, "message": {"content": "测试"}})

    with httpx.Client(base_url=URL, transport=httpx.MockTransport(capture)) as client:
        for system in [None, "学生写的第一版"]:
            dense_qa.build_chain(encoder, None, client, system).invoke("同一问题")
    assert len(messages[0]) == 1
    assert messages[1] == [{"role": "system", "content": "学生写的第一版"}, *messages[0]]
    assert "原始证据" in messages[0][0]["content"]


def test_demo_displays_candidate_sources_and_warns_on_cutoff(capsys):
    from scripts.day7_ask import demo

    chain = Mock()
    chain.invoke.return_value = {
        "response": {"message": {"content": "答案 [1]"}, "done_reason": "length"},
        "hits": [{"entity": {"citation": {"title": "通知", "sections": ["转出流程"],
                                           "url": "https://example.org/a"}}}],
    }
    demo(chain, "  何时提交  ")
    chain.invoke.assert_called_once_with("何时提交")
    text = capsys.readouterr().out
    assert "答案 [1]" in text and "输出长度上限" in text
    assert "[1] 通知 转出流程" in text and "https://example.org/a" in text


def test_demo_rejects_blank_question():
    from scripts.day7_ask import demo

    chain = Mock()
    with pytest.raises(ValueError, match="问题为空"):
        demo(chain, " ")
    chain.invoke.assert_not_called()
