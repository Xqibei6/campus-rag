from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from app.api import create_app
from app.service import CampusService
from ui.results import compare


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


def report(mode):
    hit = {"number": 1, "chunk_id": mode, "text": "<script>", "sections": ["<img>"],
           "title": "通知", "url": "javascript:alert(1)"}
    return {"action": "answer", "answer": "<script>", "citations": [hit], "hits": [hit],
            "strategy": mode, "backend": "milvus", "total_ms": 2, "qa_ms": 1,
            "stages": [{"name": "dense", "ids": ["dense", "hybrid"], "ms": 1}]}


def test_comparison_highlights_both_and_escapes_untrusted_text():
    client = Mock()
    client.post.side_effect = [httpx.Response(200, json=report(s)) for s in ["dense", "hybrid"]]
    output = list(compare(" <iframe> ", "compare", client))
    assert [c.kwargs["json"] for c in client.post.call_args_list] == [
        {"strategy": s, "question": "<iframe>"} for s in ["dense", "hybrid"]]
    rendered = output[-1]
    assert rendered.count('class="highlight"') == 4
    assert all(t not in rendered for t in ["<iframe>", "<script>", "<img>", "javascript:"])
    assert "&lt;script&gt;" in rendered


@pytest.mark.parametrize("error", [httpx.Response(503), httpx.Response(504),
                                   httpx.Response(422), httpx.Response(200, json={})])
def test_partial_failure_preserves_other_result(error):
    client = Mock()
    client.post.side_effect = [error, httpx.Response(200, json=report("hybrid"))]
    assert "已回答" in list(compare("迎新", "compare", client))[-1]
    assert "请输入" in next(compare(" ", "dense", client))
    assert client.post.call_count == 2
