"""Separate the evidence a model proposed from the final response."""

import json

import httpx
import pytest

from app.chains.citations import audit_citation, normalize
from app.chains.evidence import assess


def replay(question, text, answer, *, quote=None, number=1, **fields):
    row = {"topic": "转专业", "applicable_grade": 2025, "text": text,
           "citation": {"title": "实施方案", "sections": []}, **fields}
    proposal = {"supported": True, "answer": answer, "citation": number,
                "quote": text if quote is None else quote}

    def reply(request):
        return httpx.Response(200, json={"done": True, "message": {
            "content": json.dumps(proposal, ensure_ascii=False)}})

    with httpx.Client(base_url="http://local", transport=httpx.MockTransport(reply)) as client:
        return assess(question, [{"entity": row}], client)["parts"][0]


@pytest.mark.parametrize("number", [0, -1, 2, True])
def test_nonexistent_reference_cannot_index_the_last_hit(number):
    draft = {"citation": number, "quote": "原文", "answer": "回答"}
    check = audit_citation("转入条件？", "转入条件？", draft, [{"entity": {"text": "原文"}}], {})
    assert not check["id_exists"] and check["scope_ok"] is None
    assert check["quote_match"] == "unavailable"


@pytest.mark.parametrize(("quote", "status"), [
    ("（三）填报二个志愿。", "exact"), ("(三)填报二个志愿。", "normalized"),
    ("", "missing"), ("（三）填报三个志愿。", "mismatch"),
])
def test_quote_match_is_not_just_an_id_check(quote, status):
    p = replay("能填几个志愿？", "（三）填报二个志愿。", "可以填两个志愿。", quote=quote)
    assert p["draft_audit"]["id_exists"]
    assert p["draft_audit"]["quote_match"] == status
    assert p["supported"] == (status in ("exact", "normalized"))


def test_preserve_numeric_boundaries():
    assert normalize("６０％ 时，成绩高\n者优先") == "60%时,成绩高者优先"
    assert normalize("1 2") != normalize("12")


def test_exact_quote_cannot_reverse_transfer_direction_without_metadata():
    p = replay("申请转入有什么条件？", "申请转出需审核。", "申请转入需审核。")
    a = p["draft_audit"]
    assert a["scope_ok"] and a["direction_conflict"] and a["quote_match"] == "exact"
    assert not p["supported"] and p["citation"] == 0


def test_correct_number_wrong_claim():
    p = replay("能填几个志愿？", "允许填报两个专业志愿。", "可以填报三个志愿。")
    assert p["draft_audit"]["fact_check"] == "count_mismatch"
    assert not p["supported"]


def test_number_cannot_match_only_a_substring():
    p = replay("具体会议号是多少？", "会议号为123456。", "会议号为1234567。")
    assert p["draft_audit"]["fact_check"] == "number_mismatch"
    assert not p["supported"]


def test_channel_supported_but_question_unanswered():
    p = replay("具体会议号是多少？", "面试会议号将通过QQ群通知。", "通过 QQ 群通知。")
    assert p["draft_audit"]["fact_check"] == "channel_only"
    assert not p["supported"] and p["citation"] == 1


def test_unknown_semantics_are_flagged_for_review():
    p = replay("如何申请？", "请提交申请表。", "请提交申请表。")
    assert p["draft_audit"]["fact_check"] == "review"


@pytest.mark.parametrize(("answer", "ok"), [
    ("两个", True), ("2个。", True), ("三个", False), ("两个以上", False),
    ("两个名额", False), ("两个或三个", False),
])
def test_short_choice_count_still_requires_quoted_quantity(answer, ok):
    p = replay("能填几个志愿？", "可以同时选择填报二个志愿专业。", answer)
    assert p["supported"] is ok
    assert not replay("能填几个志愿？", "有两个名额。", answer)["supported"]
