"""Independent examples for document versioning and evidence reuse."""
import pytest

from app.chains.evidence import _eligible, build_evidence_chain, resolve
from app.chains.grounding import select_sentence
from app.chains.versions import version_plan


def hit(title, text="", **extra):
    return {"entity": {"text": text, "doc_id": title, "citation": {
        "title": title, "sections": [], **extra}}}


def draft(quote, citation=1, answer="按规定操作"):
    return dict(supported=True, quote=quote, citation=citation, answer=answer)


def allowed(question, hits):
    return dict(_eligible(question, hits, transfer_only=False))


def test_joint_notice_binds_edition_to_event_instead_of_matching_any_number():
    hits = [hit("第八届全国高校游泳比赛暨第七届全省高校游泳比赛", "旧"),
            hit("第九届全国高校游泳比赛暨第八届全省高校游泳比赛", "新")]
    q = "第8届全省高校游泳比赛何时举办？"
    assert allowed(q, hits) == {2: "新"}
    assert not allowed("第九届全省高校游泳比赛什么时候举办？", hits)


def test_year_does_not_come_from_publication_date():
    hits = [hit("2029年校园夜跑通知", "本年度", notice_date="2028-10-31"),
            hit("2028年校园夜跑通知", "旧规则")]
    assert allowed("2029年校园夜跑怎么参加？", hits) == {1: "本年度"}
    assert not allowed("2030年校园夜跑怎么参加？", hits)


def test_only_one_document_even_with_two_chunks():
    title = "第十一届校园夜跑通知"
    assert not version_plan("校园夜跑怎么参加？", [hit(title), hit(title)]).clarification


def test_conditional_answer_has_separate_original_references():
    hits = [hit("第四届校园夜跑", "报名截止时间为5月1日。"),
            hit("第四届校园夜跑", "报名截止时间为5月1日。"),
            hit("第五届校园夜跑", "报名截止时间为6月1日。")]
    chain = build_evidence_chain(lambda _: hits, None)
    result = chain.invoke("校园夜跑什么时候截止报名？")
    assert result["action"] == "clarify" and result["citations"] == [1, 3]
    assert "5月1日。 [1]" in result["answer"] and "6月1日。 [3]" in result["answer"]


@pytest.mark.parametrize("text", ["", "报名截止时间为8月1日。报名截止时间为6月1日。"])
def test_incomplete_or_conflicting_fields_prompt_without_guessing(text):
    hits = [hit("第十届艺术展", "报名截止时间为5月1日。"), hit("第十一届艺术展", text)]
    result = version_plan("艺术展什么时候截止报名？", hits).clarification
    assert result["action"] == "clarify" and result["citations"] == []


def test_unrelated_documents_do_not_trigger_ambiguous_version():
    hits = [hit("第八届艺术展"), hit("第九届书法展")]
    assert version_plan("艺术展报名费用？", hits).clarification is None


def test_wrong_version_cannot_be_used_by_resolver():
    text = "校园夜跑报名须提交体检表。"
    hits = [hit("第四届校园夜跑", text), hit("第五届校园夜跑", "材料另行通知。")]
    result = resolve("第5届校园夜跑报名材料？", hits, [draft(text)], transfer_only=False)
    assert result["action"] == "insufficient" and not result["citations"]


def test_procedural_followup_reuses_one_audited_span():
    text = "礼堂预约须先在服务台登记姓名，然后领取座位号码。"
    result = resolve("礼堂预约要登记吗？具体怎么操作？", [hit("场地", text)],
                     [draft(text), draft(text.replace("礼堂预约", "礼堂申请"))], transfer_only=False)
    assert result["action"] == "answer" and result["answer"] == text + " [1]"
    assert result["parts"][1]["reason"] == "shared_steps"
    assert result["parts"][1]["draft_audit"]["quote_match"] == "mismatch"


@pytest.mark.parametrize("followup,quote", [
    ("预约费用是多少？", "礼堂申请须先在服务台登记姓名，然后领取座位号码。"),
    ("具体怎么操作？", "先在服务台登记姓名，然后提交身份证。"),
    ("具体怎么操作？", "另外提交证件。"),
])
def test_do_not_share_evidence_for_another_fact(followup, quote):
    text = "礼堂预约须先在服务台登记姓名，然后领取座位号码。"
    result = resolve("礼堂预约要登记吗？" + followup, [hit("场地", text)],
                     [draft(text), draft(quote)], transfer_only=False)
    assert result["action"] == "partial"


def test_sentence_selector_requires_exact_unique_claim_and_preserves_constraints():
    text = "露营活动仅限本校师生使用西区营地。"
    answer = "本校师生使用西区营地"
    quote = "露营仅限本校师生使用西区营地。"
    assert select_sentence("露营活动场地？", answer, quote, text) == text
    for invalid in (quote.replace("仅限", ""), quote + "3人", quote.replace("仅限", "禁止")):
        assert not select_sentence("露营活动场地？", answer, invalid, text)
    assert not select_sentence("露营活动场地？", answer, quote, text * 2)


def test_shared_organization_alone_is_not_the_activity():
    hits = [hit("第八届校园夜跑"), hit("第九届校园艺术展")]
    assert not version_plan("校园夜跑如何报名？", hits).clarification


def test_wrong_deadline_type_is_never_presented():
    hits = [hit("第八届校园夜跑", "缴费截止时间为7月8日。"),
            hit("第九届校园夜跑", "报名截止时间为6月2日。")]
    result = version_plan("校园夜跑报名截止时间？", hits).clarification
    assert result and not result["citations"]


def test_two_events_in_one_title_cannot_exchange_edition_numbers():
    hits = [hit("第七届夜跑暨第八届艺术展")]
    assert not allowed("第七届艺术展报名时间？", hits)
    assert allowed("第八届艺术展报名时间？", hits) == {1: ""}


def test_comparison_requires_evidence_for_both_requested_versions():
    hits = [hit("第八届校园夜跑", "报名截止时间为7月8日。"),
            hit("第九届校园夜跑", "报名截止时间为6月2日。")]
    question = "第八届和第九届校园夜跑报名分别什么时候截止？"
    result = version_plan(question, hits).clarification
    assert result["action"] == "answer" and result["citations"] == [1, 2]
    assert version_plan(question, hits[:1]).clarification["action"] == "insufficient"


def test_joint_document_for_two_activities_keeps_normal_reader():
    hits = [hit("第三届摄影展暨第五届绘画展", "两项展览统一使用线上登记表。"),
            hit("第三届摄影展", "旧表。")]
    q = "第三届摄影展和第五届绘画展用一张登记表吗？"
    assert not version_plan(q, hits).clarification
    assert list(allowed(q, hits)) == [1]


def test_exclusive_pass_does_not_prove_combined_access():
    text = "仅使用泳池的学生在北门登记。"
    q = "同时使用泳池和健身房在哪里登记？只使用泳池呢？"
    r = resolve(q, [hit("场馆", text)], [draft(text), draft(text)], transfer_only=False)
    assert r["action"] == "partial" and r["parts"][0]["reason"] == "different_condition"
    assert r["parts"][1]["supported"]


def test_second_draft_without_pointer_requires_unique_previously_verified_clause():
    text = "借用相机须在服务台登记，归还时须出示有效借阅证。"
    q = "借用相机在哪里登记？归还时出示什么？"
    drafts = [draft(text), draft(text, 0, "归还时须出示有效借阅证。")]
    result = resolve(q, [hit("器材", text)], drafts, transfer_only=False)
    assert result["answer"] == text + " [1]"
    assert result["parts"][1]["reason"] == "shared_clause"
    assert result["parts"][1]["draft"]["citation"] == 0
    for hits in ([hit("器材", text), hit("附件", text)], [hit("器材", text * 2)]):
        assert resolve(q, hits, drafts, transfer_only=False)["action"] != "answer"


def test_no_reuse_for_unsupported_fact_or_changed_condition():
    text = "借用相机须在服务台登记，归还时须出示有效借阅证。"
    for q in ("费用多少？", "换成其他器材归还时出示什么？"):
        result = resolve("借用相机在哪里登记？" + q, [hit("器材", text)],
                         [draft(text), draft(text, 0, "归还时须出示有效借阅证。")],
                         transfer_only=False)
        assert result["action"] == "partial"
