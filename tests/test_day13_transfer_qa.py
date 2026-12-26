from unittest.mock import Mock

import pytest

from app.chains.transfer_qa import build_transfer_chain, clarify_submission


QUESTION = "我想转入山财计科，纸质申请表哪天之前交？"


def hit(grade, day, **changes):
    row = dict(
        source_id=f"cs-transfer-{grade}", applicable_grade=grade, direction="转入",
        publisher="计算机与人工智能学院" if grade == 2025 else "计算机科学与技术学院",
        text=f"7月24日23：59前网上报名。申请表（附件一），于第一周（8月{day}日16:00前），纸质版提交学院。",
    )
    return {"entity": {**row, **changes}}


def test_multiple_grades_answer_then_ask_without_generation():
    hits = [hit(2025, 24), hit(2025, 24), hit(2023, 27)]
    generate = Mock()
    result = build_transfer_chain(lambda _: hits, generate).invoke(QUESTION)
    generate.assert_not_called()
    assert result["action"] == "clarify"
    assert result["missing"] == ["入学年级"]
    assert result["citations"] == [1, 3]
    assert "2025级：8月24日 16:00 前 [1]" in result["answer"]
    assert "2023级：8月27日 16:00 前 [3]" in result["answer"]
    assert "7月" not in result["answer"]
    assert result["answer"].endswith("请问你是哪一级入学的学生？")


@pytest.mark.parametrize("hits", [
    [], [hit(2025, 24)], [hit(2023, 27), hit(2023, 27)],
    [hit(2025, 24), hit(2023, 27, text="申请表网上报名截止于7月24日23:59前。")],
    [hit(2025, 24), hit(2023, 27, direction="转出")],
    [hit(2025, 24), hit(2023, 27, publisher="其他学院")],
    [hit(2025, 24), hit(2023, 27, applicable_grade=None)],
    [hit(2025, 24), hit(2023, 27, source_id="other")],
    [hit(2025, 24), hit(2025, 26), hit(2023, 27)],
])
def test_insufficient_distinct_applicable_grades_ask_only(hits):
    result = clarify_submission(QUESTION, hits)
    assert result["answer"] == "请问你是哪一级入学的学生？"
    assert result["citations"] == []


def test_outgoing_collection_time_is_not_submission():
    hits = [hit(grade, day, direction="转出",
                text=f"于（8月{day}日）12:00前，将“申请表”提交到办公室。8月29日12:00前领取盖章表。")
            for grade, day in [(2025, 24), (2023, 26)]]
    result = clarify_submission("我想从计科转出，申请表几点交？", hits)
    assert result["citations"] == [1, 2]
    assert "12:00" in result["answer"] and "29日" not in result["answer"]


def test_missing_direction_prevents_unconditional_date():
    result = clarify_submission("2025级，计算机与人工智能学院转专业申请表几点截止？",
                                [hit(2025, 24)])
    assert result["missing"] == ["转入还是转出"]
    assert "转出" in result["answer"] and "16:00" not in result["answer"]


@pytest.mark.parametrize("question", [
    "2025级转入计科，纸质申请表几点交？",
    "2023级和2025级转入计科，纸质申请表哪天截止？",
    "山财计科，什么时候领取盖章的申请表？",
    "转入计科，网上报名什么时候截止？",
    "转入计科，面试占多少？",
])
def test_other_intents_and_complete_scope_continue(question):
    hits = [hit(2025, 24)]
    generate = Mock(return_value={"action": "next"})
    result = build_transfer_chain(lambda _: hits, generate).invoke(question)
    assert result["action"] == "next"
    generate.assert_called_once_with(question, hits)


def test_retrieval_failure_or_empty_question_does_not_generate():
    retrieve = Mock(side_effect=RuntimeError("检索失败"))
    generate = Mock()
    chain = build_transfer_chain(retrieve, generate)
    with pytest.raises(ValueError, match="问题为空"):
        chain.invoke(" ")
    retrieve.assert_not_called()
    with pytest.raises(RuntimeError, match="检索失败"):
        chain.invoke(QUESTION)
    generate.assert_not_called()
