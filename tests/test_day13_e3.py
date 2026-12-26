import pytest

from app.chains.evidence import resolve
from scripts import day13_e3 as e3


def hits():
    return [{"id": "doc", "entity": {
        "text": "可填报两个志愿。", "topic": "转专业", "applicable_grade": 2025,
        "citation": {"title": "通知", "sections": []}}}]


def test_same_prompt_and_drafts_can_expose_a_citation_error(monkeypatch):
    calls = []

    def ask(client, prompt, *, system):
        calls.append((prompt, system))
        return {"message": {"content": "可以填两个志愿。[1]"}}

    drafts = []

    def propose(question, evidence, client):
        drafts.append({"answer": "可填报三个志愿。", "quote": "可填报两个志愿。",
                       "supported": True, "citation": 1})
        return drafts

    monkeypatch.setattr(e3, "ask", ask)
    monkeypatch.setattr(e3, "propose", propose)
    groups = e3.compare("转专业可填几个志愿？", hits(), None)["groups"]
    assert len(calls) == 2 and calls[0][0] == calls[1][0]
    assert calls[1][1].startswith(calls[0][1])
    assert len(drafts) == 1
    assert groups["C"]["parts"][0]["draft"] == groups["D"]["parts"][0]["draft"]
    assert groups["C"]["action"] == "answer"
    assert groups["D"]["action"] == "insufficient"
    assert groups["D"]["parts"][0]["reason"] == "wrong_count"
    assert resolve("转专业可填几个志愿？", hits(), drafts)["action"] == "insufficient"


def test_clarification_does_not_generate_new_drafts(monkeypatch):
    monkeypatch.setattr(e3, "ask", lambda *a, **kw: {"message": {"content": "回复"}})
    monkeypatch.setattr(e3, "propose", lambda *a: pytest.fail("不应生成"))
    groups = e3.compare("2025级计算机与人工智能学院申请表几点截止？", hits(), None)["groups"]
    assert groups["C"] == groups["D"]
    assert groups["D"]["action"] == "clarify"


def test_visible_ids_do_not_establish_entailment():
    assert e3.visible_refs("参见[1][2]和[0]。", 1) == {"ids": [1, 2, 0], "invalid": [2, 0]}
    assert e3.visible_refs("没有引用", 1)["ids"] == []


def test_draft_count_must_match_subquestions():
    with pytest.raises(ValueError):
        resolve("志愿数？还有呢？", hits(), [])
