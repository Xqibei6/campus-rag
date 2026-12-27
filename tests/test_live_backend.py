from unittest.mock import Mock

import numpy as np
import pytest

from app import service
from app.chains.evidence import resolve, propose


def test_milvus_used_with_scope_and_closed(monkeypatch):
    db = Mock()
    row = {"chunk_id": "abc", "text": "申请转入", "applicable_grade": 2025}
    encoder = Mock()
    vector = np.array([1.0])
    encoder.encode.return_value = [vector]
    search = Mock(return_value=[{"id": "abc", "distance": .9}])
    monkeypatch.setattr(service, "search_chunks", search)
    scorer = Mock()
    scorer.score.return_value = [1.]
    client = Mock()
    app = service.CampusService([row], encoder, scorer, client, milvus=db)
    assert app.retrieve("2025级转入计科")[0]["id"] == "abc"
    assert search.call_args.args == (db, vector, 20)
    scope = search.call_args.kwargs["filters"]
    assert scope.grades == (2025,) and scope.direction == "转入"
    search.return_value = [{"id": "other", "distance": .9}]
    with pytest.raises(RuntimeError, match="快照"):
        app.retrieve("查资料")
    search.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        app.retrieve("查资料")
    app.close()
    db.close.assert_called_once()
    client.close.assert_called_once()


def test_mismatched_snapshot_fails_closed(monkeypatch):
    db = Mock()
    monkeypatch.setenv("CAMPUS_DENSE_BACKEND", "milvus")
    monkeypatch.setattr(service, "load_rows", lambda: [])
    monkeypatch.setattr(service, "MilvusClient", Mock(return_value=db))
    monkeypatch.setattr(service, "matches", Mock(return_value=False))
    with pytest.raises(RuntimeError, match="快照"):
        service.load_service()
    db.close.assert_called_once()
    monkeypatch.setenv("CAMPUS_DENSE_BACKEND", "milvuss")
    with pytest.raises(ValueError, match="CAMPUS_DENSE_BACKEND"):
        service.load_service()


QUESTION = "手机预报到申请绿色通道还要传材料吗？"
QUOTE = "申请绿色通道选择“是”，需上传附件。"
DRAFT = {"supported": True, "answer": "模型概括", "citation": 1,
         "quote": "申请绿色通道选择‘是’，需上传附件。"}


def hit(text, section="移动端登录", doc="d", start=50):
    return {"entity": {"doc_id": doc, "text": text, "applicable_grade": None,
                       "citation": {"title": "说明", "sections": [section],
                                    "start": start, "end": start + 100}}}


def check(extra):
    hits = [hit("绿色通道", start=0), *extra]
    return resolve(QUESTION, hits, [DRAFT], transfer_only=False)


def test_n11_recover_exact_mobile_excerpt_only():
    result = check([hit(QUOTE, section="PC端登录"), hit(QUOTE)])
    assert result["answer"] == QUOTE + " [3]"
    assert result["citations"] == [3]
    assert result["parts"][0]["draft_audit"]["original_citation"] == 1
    assert result["parts"][0]["draft_audit"]["quote_match"] == "exact"


@pytest.mark.parametrize("extra", [[hit(QUOTE, section="PC端登录")],
                                   [hit(QUOTE, doc="other")],
                                   [hit(QUOTE, start=100)],
                                   [hit(QUOTE), hit(QUOTE)],
                                   [hit(QUOTE.replace("需", "无需"))]])
def test_do_not_reassign_unverified_quote(extra):
    assert check(extra)["action"] == "insufficient"


def test_prompt_excludes_conflicting_platform_without_renumbering(monkeypatch):
    ask = Mock(return_value={"message": {"content":
               '{"supported":false,"answer":"","citation":0,"quote":""}'}})
    monkeypatch.setattr("app.chains.evidence.ask", ask)
    hits = [hit("电脑资料", section="PC端登录"), hit(QUOTE)]
    propose(QUESTION, hits, None, transfer_only=False)
    prompt = ask.call_args.args[1]
    assert "电脑资料" not in prompt and "[2]" in prompt
    propose("电脑和手机有什么区别？", hits, None, transfer_only=False)
    assert "电脑资料" in ask.call_args.args[1]
