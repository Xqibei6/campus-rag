from unittest.mock import Mock

import pytest

from app.chains.citations import _check_fact
from app.chains.evidence import assess, split_questions
from app.chains.transfer_facts import cover_fields, paired_fields
from scripts.day19_variants import VARIANTS, cases

Q = VARIANTS["T04"][0]
COUNT = "转专业报名学生可以同时选择填报三个志愿专业。"
WEIGHT = "最终转专业成绩包括面试。内部各占25%。面试成绩占35%。"


def row(text, grade=2025, **changes):
    college = "面试" in text
    return {"topic": "转专业", "applicable_grade": grade, "text": text,
            "publisher": "计算机与人工智能学院" if college else "教务处",
            "source_id": "cs-transfer-2025" if college else "jwc-transfer-2025",
            "direction": "转入" if college else None, **changes}


def answer(*rows):
    client = Mock()
    result = assess(Q, [{"entity": r} for r in rows], client)
    client.post.assert_not_called()
    return result


def test_clause_coverage_preserves_top_and_uses_original_numbers():
    rows = {i: row("") for i in range(7)}
    rows[0], rows[6] = row(COUNT), row(WEIGHT)
    ranked = [{"id": i} for i in rows]
    hits = cover_fields(ranked, rows, ("count", "weight"), 2025)
    assert [h["id"] for h in hits] == [0, 1, 2, 3, 6]
    result = answer(*(rows[h["id"]] for h in hits))
    assert result["citations"] == [1, 5] and result["route"] == "extractive"
    assert "三个" in result["answer"] and "35%" in result["answer"]
    assert "25%" not in result["answer"]
    assert [p["draft_audit"]["fact_check"] for p in result["parts"]] == ["count_match", "weight_match"]


@pytest.mark.parametrize("wrong", [row(WEIGHT, 2023), row(WEIGHT, direction="转出"),
                                    row(WEIGHT, source_id="different"), row("面试内部各占25%。")])
def test_missing_or_inapplicable_weight_keeps_first(wrong):
    result = answer(row(COUNT), wrong)
    assert result["action"] == "partial" and result["citations"] == [1]


def test_conflict_outside_top_five_abstains():
    rows = dict(enumerate([row(COUNT), row(WEIGHT), row(""), row(""), row(""),
                           row(WEIGHT.replace("35%", "30%"))]))
    selected = cover_fields([{"id": i} for i in rows], rows, ("count", "weight"), 2025)
    assert answer(*(rows[h["id"]] for h in selected))["action"] == "partial"


@pytest.mark.parametrize("question", ["面试占比是多少？", "面试权重是多少？", "最终成绩里面试占多少？"])
def test_weight_validates_the_actual_field(question):
    assert _check_fact(question, WEIGHT, "35%") == "weight_match"
    assert _check_fact(question, WEIGHT, "25%") == "weight_mismatch"
    assert _check_fact(question, "面试内部各占25%。", "25%") == "weight_mismatch"


def test_route_boundaries():
    for key, question in cases():
        assert bool(paired_fields(question, split_questions(question))) == key.startswith(("T04", "T09"))
    for question in ["2023级" + Q, "只看教务处" + Q, Q.replace("转人工智能", "转出人工智能"),
                     Q.replace("转人工智能", "转金融"), Q.replace("面试", "面试内部各项")]:
        assert not paired_fields(question, split_questions(question))
