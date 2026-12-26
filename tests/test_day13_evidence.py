import json
from unittest.mock import Mock

import httpx
import pytest

from app.chains.evidence import FORMAT, assess, build_evidence_chain, split_questions
from app.llm.ollama import URL
from scripts.day13_evidence import variants


QUESTION = "2025级转专业可以填几个志愿？面试占总成绩多少？"
CHOICE = "（三）可以同时填报二个专业志愿。"
WEIGHT = "面试各项各占25%。面试成绩占20%。"


def hit(text, **changes):
    return {"entity": {"text": text, "topic": "转专业", "applicable_grade": 2025,
                       "publisher": "计算机与人工智能学院", "source_id": "cs-transfer-2025",
                       "citation": {"title": "实施方案", "sections": []}, **changes}}


def draft(answer, quote, citation, supported=True):
    return dict(answer=answer, quote=quote, citation=citation, supported=supported)


def client_with(*drafts):
    responses = iter(drafts)

    def reply(request):
        payload = json.loads(request.content)
        assert payload["format"] == FORMAT
        msg = payload["messages"][-1]["content"]
        assert "当前子问题：" in msg and "expected_action" not in msg
        return httpx.Response(200, json={"done": True, "message": {
            "content": json.dumps(next(responses), ensure_ascii=False)}})

    return httpx.Client(base_url=URL, transport=httpx.MockTransport(reply))


@pytest.mark.parametrize("complete", [True, False])
def test_compound_question_with_one_source_removed(complete):
    hits = [hit(WEIGHT), hit(CHOICE)] if complete else [hit(CHOICE)]
    first = draft("两个志愿", "(三)可以同时填报二个专业志愿。", len(hits))
    second = draft("占20%", "面试成绩占20%。", 1) if complete else draft("无法确定", "", 0)
    with client_with(first, second) as client:
        result = build_evidence_chain(lambda _: hits, client).invoke(QUESTION)
    assert result["action"] == ("answer" if complete else "partial")
    assert result["citations"] == ([2, 1] if complete else [1])
    assert [item["supported"] for item in result["parts"]] == [True, complete]
    assert ("20%" in result["answer"]) == complete
    assert ("缺少适用的成绩构成条款" in result["answer"]) != complete


def test_missing_first_part_does_not_suppress_second():
    with client_with(draft("无法确定", "", 0, False), draft("占20%", "面试成绩占20%。", 1)) as c:
        r = assess(QUESTION, [hit(WEIGHT)], c)
    assert r["action"] == "partial" and r["citations"] == [1]
    assert "占20%" in r["answer"]


@pytest.mark.parametrize("proposal", [
    draft("占25%", "面试各项各占25%。", 1),
    draft("占25%", WEIGHT, 1),
    draft("占30%", "面试成绩占30%。", 1),
    draft("占20%", WEIGHT, 0),
    draft("占20%", WEIGHT, 2),
    draft("无法确定", WEIGHT, 1),
    draft("占20%[2]", WEIGHT, 1),
])
def test_reject_inconsistent_drafts(proposal):
    with client_with(proposal) as c:
        r = assess("面试占总成绩多少？", [hit(WEIGHT)], c)
    assert r["action"] == "insufficient" and not r["citations"]
    assert "%" not in r["answer"]


def test_notification_channel_does_not_supply_number():
    channel = "面试会议号将通过QQ群通知。"
    with client_with(draft("会议号是123456", channel, 1)) as c:
        r = assess("具体面试会议号是多少？", [hit(channel)], c)
    assert r["action"] == "insufficient" and "123456" not in r["answer"]
    assert "QQ 群" in r["answer"] and r["citations"] == [1]


def test_actual_number_must_match_original_quote():
    text = "会议号为123456。"
    with client_with(draft(text, text, 1), draft("会议号为987654", text, 1)) as c:
        assert assess("会议号是多少？", [hit(text)], c)["action"] == "answer"
        assert assess("会议号是多少？", [hit(text)], c)["action"] == "insufficient"


def test_admission_promise_cannot_be_supported_by_other_document():
    other = "申请转出成绩优先。"
    hits = [hit(other, source_id="handbook"), hit("专业名称：人工智能，数量：不超过12人")]
    with client_with(draft("保证录取", other, 1)) as c:
        r = assess("只看计算机与人工智能学院2025级转专业方案，一定能转进人工智能吗？", hits, c)
    assert r["action"] == "insufficient" and r["citations"] == [2]
    audit = r["parts"][0]["draft_audit"]
    assert audit["id_exists"] and audit["quote_match"] == "exact"
    assert not audit["scope_ok"] and audit["direction_conflict"]
    assert audit["fact_check"] == "out_of_scope"
    assert "不超过12人" in r["answer"] and "转出" not in r["answer"]


@pytest.mark.parametrize("hits", [[], [hit(CHOICE, applicable_grade=2023)],
                                 [hit(CHOICE, topic="竞赛")]])
def test_no_applicable_material_does_not_call_model(hits):
    client = Mock()
    r = assess(QUESTION, hits, client)
    assert r["action"] == "insufficient" and not r["citations"]
    client.post.assert_not_called()


@pytest.mark.parametrize("bad", [{}, draft("答", "引", True), draft("答", "引", 1, "false")])
def test_malformed_model_result_is_not_a_policy_refusal(bad):
    with client_with(bad) as c, pytest.raises(ValueError, match="格式"):
        assess("限额？", [hit(CHOICE)], c)


def test_split_keeps_context_and_rejects_empty_input():
    assert split_questions("填几个? 权重多少？？") == ["填几个?", "权重多少？"]
    with pytest.raises(ValueError, match="问题为空"):
        split_questions("？")


def test_replay_requires_expected_evidence_order():
    chunks = {k: {"doc_id": k, "start": 0, "end": 10} for k in "abcde"}
    cases = {q: {"question": "q", "spans": [chunks["a"], chunks["b"]]} for q in ("T03", "T04")}
    records = {q: {"variants": {"combined": {"ids": list("abcde")}}} for q in cases}
    with pytest.raises(ValueError, match="T04 排名变化"):
        list(variants(cases, records, chunks))
