from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from app.api import create_app
from app.service import CampusService
from ui.results import ask, render_answer


def fixture_service():
    rows = [{"chunk_id": str(i), "text": f"迎新资料{i}", "embedding": [1., 0.],
             "topic": "迎新", "applicable_grade": None,
             "citation": {"title": "政策", "url": "https://example.org", "sections": []}}
            for i in range(16)]
    encoder, scorer = Mock(), Mock()
    encoder.encode.return_value = np.array([[1., 0.]])
    scorer.score.side_effect = lambda q, texts: list(range(len(texts)))
    return CampusService(rows, encoder, scorer, Mock())


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
def test_inspection_retrieves_once_and_preserves_rank(strategy):
    service = fixture_service()

    def generate(q, hits):
        return {"action": "answer", "answer": "有据 [2]", "citations": [2],
                "parts": [{"draft": "private"}]}

    service.generate = Mock(side_effect=generate)
    with TestClient(create_app(lambda: service)) as api:
        response = api.post("/inspect", json={"strategy": strategy, "question": "迎新资料"})
        assert response.status_code == 200
        assert "private" not in response.text and "embedding" not in response.text
        data = response.json()
        service.encoder.encode.assert_called_once()
        service.generate.assert_called_once()
        assert data["strategy"] == strategy and data["backend"] == "snapshot"
        assert data["citations"] == [data["hits"][1]]
        assert [h["chunk_id"] for h in data["hits"]] == data["stages"][-1]["ids"][:5]
        assert data["total_ms"] >= data["qa_ms"] >= 0
        assert all(s["ms"] >= 0 for s in data["stages"])
        stages = {s["name"]: s["ids"] for s in data["stages"]}
        if strategy == "dense":
            service.scorer.score.assert_not_called()
            assert list(stages) == ["dense"] and len(stages["dense"]) == 16
        else:
            assert list(stages) == ["dense", "bm25", "rrf", "rerank"]
            assert stages["rerank"] == stages["rrf"][:12][::-1]


def test_invalid_and_clarify():
    service = fixture_service()
    with TestClient(create_app(lambda: service)) as api:
        for payload in [{"question": "问题", "strategy": "other"}, {"question": ""}]:
            assert api.post("/inspect", json=payload).status_code == 422
        service.encoder.encode.assert_not_called()
        data = api.post("/inspect", json={"question": "转入山财计科申请表何时交？"}).json()
        assert data["strategy"] == "hybrid" and data["action"] == "clarify"
        assert data["stages"][-1]["name"] == "scope"
        service.client.post.assert_not_called()


def student_response():
    ref = {"number": 5, "chunk_id": "internal_id", "text": "<script>原文",
           "sections": ["<img>"], "title": "通知", "url": "https://student.sdufe.edu.cn/a"}
    return {"action": "answer", "answer": "请上传附件。 [5]", "citations": [ref],
            "hits": [{"text": "无关政策"}], "strategy": "hybrid", "total_ms": 1234}


def test_students_only_submit_a_question_and_see_cited_sources():
    client = Mock()
    client.post.return_value = httpx.Response(200, json=student_response())
    pending, result = list(ask(" <iframe> ", client))
    client.post.assert_called_once_with("/ask", json={"question": "<iframe>"})
    assert "正在查阅" in pending
    assert "请上传附件。 [1]" in result and "[5]" not in result
    assert "https://student.sdufe.edu.cn/a" in result and "&lt;script&gt;原文" in result
    for hidden in ("internal_id", "无关政策", "hybrid", "1234", "<script>", "<iframe>", "<img>"):
        assert hidden not in result


def test_clarification_keeps_two_distinct_references():
    data = student_response()
    data["citations"].append({**data["citations"][0], "number": 2, "url": "javascript:alert(1)"})
    data.update(action="clarify", answer="2025级 [5]\n2023级 [2]\n请问是哪一级？")
    html = render_answer("哪天交？", data)
    assert "2025级 [1]\n2023级 [2]" in html
    assert "上方原问题" in html and "javascript:" not in html


@pytest.mark.parametrize("error", [httpx.Response(503), httpx.Response(504),
                                   httpx.Response(422), httpx.Response(200, json={}),
                                   httpx.ConnectError("private")])
def test_student_errors_are_actionable(error):
    client = Mock()
    client.post.side_effect = [error]
    result = list(ask("迎新", client))[-1]
    assert 'role="alert"' in result
    assert all(word not in result for word in ("private", "FastAPI", "日志", "模型"))
    assert "请输入" in next(ask(" ", client))
    client.post.assert_called_once()


@pytest.mark.parametrize("action", ["partial", "insufficient"])
def test_missing_evidence_shows_help_without_unrelated_documents(action):
    data = student_response()
    data.update(action=action, citations=[], answer="未找到相关规定。")
    result = render_answer("怎么办？", data)
    assert "未找到相关规定" in result and "负责办理的部门" in result
    assert "无关政策" not in result and "校方文件" not in result
