"""Synthetic counterexamples. No retired question, source or answer is a fixture."""
import pytest

from app.chains.evidence import resolve
from app.chains.grounding import excerpt, table_row, timed_pair


def hit(text, doc="a", grade=None):
    return {"entity": {"text": text, "doc_id": doc, "applicable_grade": grade,
                       "citation": {"sections": []}}}


def answer(question, text, quote, claim, *extra):
    draft = dict(answer=claim, quote=quote, citation=1, supported=True)
    return resolve(question, [hit(text), *extra], [draft], transfer_only=False)


def test_true_quote_wrong_list_returns_evidence_not_invented_item():
    text = "实验课须携带护目镜、手套和记录本。"
    r = answer("实验课要携带什么？", text, text, "围巾、手套和记录本")
    assert r["answer"] == text + " [1]"
    assert r["parts"][0]["draft"]["answer"].startswith("围巾")
    assert r["parts"][0]["source_audit"]["quote_match"] == "exact"


@pytest.mark.parametrize("quote", ["借阅证可以延期。", "（借阅证可以延期，）", "借阅证可以延期"])
def test_restore_conditions(quote):
    text = "请注意。借阅证可以延期，但须在到期前办理。详情另告。"
    r = answer("借阅证可以延期吗？", text, quote, "可以")
    assert r["answer"] == "借阅证可以延期，但须在到期前办理。 [1]"


def test_restore_negation():
    text = "未登记者不得领取器材。"
    assert excerpt(text, "领取器材。") == text


@pytest.mark.parametrize("q", ["可以借阅图书30天。", "不能借阅图书3天。", "借阅图书3。"])
def test_no_fuzzy_numbers_or_negation(q):
    assert excerpt("可以借阅图书3天。", q) is None


def test_repeated_ambiguous_excerpt():
    assert excerpt("可办理续借。不得办理续借。", "办理续借。") is None


def test_only_unique_same_document_sentence_can_replace_irrelevant_quote():
    text = "表格签字栏。"
    question = "结业后领取什么？"
    claim = "技能培训合格证书"
    right = "结业后领取技能培训合格证书。"
    result = answer(question, text, text, claim, hit(right))
    assert result["citations"] == [2] and result["answer"] == right + " [2]"
    for others in ([hit(right, "b")], [hit(right), hit(right)]):
        assert answer(question, text, text, claim, *others)["action"] == "insufficient"


def test_ignore_ineligible_sources():
    text = "表格签字栏。"
    r = answer("2025级结业后领取什么？", text, text, "技能培训合格证书",
               hit("结业后领取技能培训合格证书。", grade=2024))
    assert not r["citations"]


def test_table_requires_row_name_and_full_value():
    row = "场馆：音乐厅，容量：120人"
    text = "场馆：礼堂，容量：240人\n" + row
    draft = dict(answer="120人", quote="场馆清单\n" + row, supported=True)
    assert table_row("音乐厅容量？", draft, text) == row
    assert table_row("礼堂容量？", draft, text) is None
    assert table_row("音乐厅容量？", {**draft, "answer": "20人"}, text) is None


def test_compare_requires_distinct_unambiguous_events_same_document():
    q = "图书馆关门和食堂结束是同一时间吗？"
    left, right = "图书馆于9月2日晚上8:00关门。", "食堂供餐结束时间9月2日20:00。"
    sources = {1: left, 2: right}
    hits = [hit(left), hit(right)]
    result = timed_pair(q, sources, hits)
    assert result["answer"].startswith("时间相同") and result["citations"] == [1, 2]
    assert timed_pair(q, {1: left}, hits) is None
    assert timed_pair(q, sources, [hit(left), hit(right, "b")]) is None
    assert timed_pair(q, {1: left, 2: right + right.replace("20:", "21:")}, hits) is None


def test_shared_subject_and_distinct_times():
    q = "社区泳池关门和社区球场关闭时间一样吗？"
    a = "社区泳池7月1日19:00关门。"
    b = "社区球场7月1日20:00关闭。"
    assert timed_pair(q, {1:a, 2:b}, [hit(a), hit(b)])["answer"].startswith("时间不同")


@pytest.mark.parametrize("date", ["2月30日10:00", "1月1日25:00", "取消1月1日10:00"])
def test_uncertain_comparison_never_uses_single_model_claim(date):
    from app.chains.evidence import assess
    q = "泳池关门和球场关闭时间一样吗？"
    hits = [hit("泳池7月1日19:00关门。"), hit(f"球场{date}关闭。")]
    result = assess(q, hits, None, transfer_only=False)
    assert result["action"] == "insufficient" and not result["citations"]


def test_followup_restores_quantity_in_context():
    text = "每批限8人，统一入场。"
    r = answer("一批几人？", text, "统一入场。", "能有8人参加。")
    assert r["answer"] == text + " [1]"


def test_event_scope_filters_same_sport_with_other_organizer():
    from app.chains.evidence import _eligible
    hits = [hit("每队五人。"), hit("每队四人。", "other")]
    hits[0]["entity"]["citation"]["title"] = "关于全国高校游泳比赛的通知"
    hits[1]["entity"]["citation"]["title"] = "关于全省高校游泳比赛的通知"
    assert dict(_eligible("全国高校游泳比赛几人？", hits, transfer_only=False)) == {1: "每队五人。"}
    assert not list(_eligible("国际高校游泳比赛几人？", hits, transfer_only=False))
    assert len(list(_eligible("高校游泳比赛几人？", hits, transfer_only=False))) == 2


def test_single_excerpt_display_retains_both_decisions():
    text = "场馆开放至周五，仅限本校学生。"
    draft = dict(answer=text, quote=text, citation=1, supported=True)
    result = resolve("场馆开放到哪天？外校学生能进吗？", [hit(text)],
                     [draft, draft], transfer_only=False)
    assert len(result["parts"]) == 2
    assert result["answer"] == text + " [1]"


def test_overlapping_occurrences_are_ambiguous():
    assert excerpt("哈哈哈哈。", "哈哈哈") is None


@pytest.mark.parametrize("size,action", [(7, "answer"), (8, "insufficient"), (9, "answer")])
def test_conflicting_inclusive_endpoint(size, action):
    text = "场地分配：8人以内，使用小厅；8至12人，使用大厅。"
    r = answer(f"场地分配{size}人怎么安排？", text, text, "使用大厅")
    assert r["action"] == action and r["citations"] == [1]
    if size == 8:
        assert "区间" in r["answer"]


def test_multiple_competitions_require_shared_subject():
    from app.chains.transfer_qa import clarify_scope
    hits = [hit("通知"), hit("通知", "b")]
    for i, h in enumerate(hits):
        h["entity"]["citation"]["title"] = f"第{i+1}届机器人比赛"
    assert clarify_scope("机器人比赛怎么报名？", hits)["action"] == "clarify"
    assert clarify_scope("第一届机器人比赛怎么报名？", hits) is None
    assert clarify_scope("机器人比赛怎么报名？", hits[:1]) is None


def test_grade_dependent_weight_asks_before_generation():
    from app.chains.transfer_qa import clarify_scope
    hits = [hit("面试", grade=g) for g in (2022, 2024)]
    for h in hits:
        h["entity"]["topic"] = "转专业"
    q = "转入计算机科学与技术学院面试权重多少？"
    assert clarify_scope(q, hits)["missing"] == ["入学年级"]
    assert clarify_scope("2024级" + q, hits) is None


def test_wrong_chunk_relocated_only_inside_unique_eligible_document():
    quote = "实验室使用后须清点全部仪器。"
    unrelated = "场地安排另行通知。"
    args = ("实验室使用后做什么？", unrelated, quote, "清点全部仪器")
    result = answer(*args, hit(quote))
    part = result["parts"][0]
    assert result["citations"] == [2] and part["draft"]["citation"] == 1
    assert part["draft_audit"]["quote_match"] == "mismatch"
    assert part["source_audit"]["quote_match"] == "exact"
    for others in ([hit(quote, "b")], [hit(quote), hit(quote)]):
        assert answer(*args, *others)["action"] == "insufficient"


def test_relocated_quote_still_requires_direction_check():
    quote = "转出学院的申请材料须由负责人审核。"
    r = answer("转入学院的申请材料交给谁？", "通知。", quote, "负责人", hit(quote))
    assert r["action"] == "insufficient"


def test_recover_missing_condition_between_sentences():
    start = "可以申请借用设备。"
    end = "申请材料交至服务中心。"
    text = start + "但仅限本校全日制学生。" + end
    r = answer("借用设备怎么申请？", text, start + end, "直接申请")
    assert r["answer"] == text + " [1]"
    for bad in (end + start, start + end.replace("中心", "大厅")):
        assert answer("怎么申请？", text, bad, "直接申请")["action"] == "insufficient"


def test_numbered_list_carries_restrictive_heading():
    text = "（二）以下情况不得申请借用：\n1.设备未归还的；\n2.借阅证已失效的；\n3.逾期费用未缴清的；"
    quote = "借阅证已失效的；\n逾期费用未缴清的；"
    r = answer("借阅证已失效可申请借用吗？", text, quote, "可以")
    assert r["answer"] == text + " [1]"


@pytest.mark.parametrize("quote", ["（2）实验室限21人同时使用。", "（2）实验室不限12人同时使用。"])
def test_list_number_recovery_cannot_change_body(quote):
    text = "（1）实验室限12人同时使用。"
    assert answer("实验室限多少人？", text, quote, "21人")["action"] == "insufficient"


def test_do_not_relabel_when_user_asks_about_specific_item():
    text = "（1）实验室限12人同时使用。"
    r = answer("第2条实验室限多少人？", text, text.replace("（1）", "（2）"), "12人")
    assert r["action"] == "insufficient"
