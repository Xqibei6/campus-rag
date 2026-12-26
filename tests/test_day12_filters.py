from unittest.mock import Mock

import pytest

from app.retrieval.bm25 import BM25Index
from app.retrieval.transfer import TransferScope, extract_transfer_scope, select_transfer_hits

OLD = "计算机科学与技术学院"
NEW = "计算机与人工智能学院"


@pytest.mark.parametrize("word", ["2025年", "2025届", "2025年9月", "2025—2026学年"])
def test_dates_are_not_grades(word):
    assert not extract_transfer_scope(word + "转专业").grades


@pytest.mark.parametrize("grades", ["2023级和2025级", "2023、2025级"])
def test_t08_keep_both_publishers(grades):
    s = extract_transfer_scope(grades + "转入计算机相关学院")
    assert s.grades == (2023, 2025)
    assert not s.college and set(s.preferred) == {OLD, NEW}
    for grade, name in [(2023, OLD), (2025, NEW)]:
        assert s.matches(dict(applicable_grade=grade, publisher=name, direction="转入"))
    assert not s.matches(dict(direction="转出"))


def test_confirmed_and_general_documents():
    s = extract_transfer_scope("2025级想转进" + NEW)
    assert s.college == NEW
    assert s.matches(dict(publisher="教务处", direction=None))
    assert s.matches(dict(publisher=None, applicable_grade=None))
    assert not s.matches(dict(publisher="金融学院"))
    assert not s.matches(dict(applicable_grade=2023))
    expr, params = s.expression()
    assert NEW not in expr and NEW in params["publisher"]
    assert "direction is null" in expr and "publisher is null" in expr


def test_uncertain_or_multiple_roles():
    for q in ["2025级转入计算机学院", "转入" + NEW, "2023级转入" + NEW]:
        s = extract_transfer_scope(q)
        assert s.college is None and s.preferred
    for q in ["转入和转出", "已转入能转回吗", "不是转入", "从金融学院转到" + NEW]:
        assert extract_transfer_scope(q).direction is None
    assert extract_transfer_scope("从计算机学院转出去").direction == "转出"
    with pytest.raises(ValueError):
        extract_transfer_scope(" ")


def test_bm25_masks_before_limit_preserving_idf():
    index = BM25Index([{"chunk_id": "a", "text": "转入转入"},
                       {"chunk_id": "b", "text": "转入流程"}])
    all_hits = index.search("转入", 2)
    assert index.search("转入", 1, allowed_ids={"b"}) == [all_hits[1]]
    assert index.search("转入", allowed_ids=set()) == []


def test_soft_match_does_not_mutate_scores_or_discard_general_rule():
    rows = {"a": {"publisher": "教务处"}, "b": {"publisher": NEW}}
    hits = [{"id": "a", "rerank_score": 1}, {"id": "b", "rerank_score": .9}]
    scope = extract_transfer_scope("转入计算机学院")
    fallback = Mock()
    result = select_transfer_hits(hits, rows, scope, top_k=2, fallback=fallback)
    assert [h["id"] for h in result["hits"]] == ["b", "a"]
    assert result["hits"][1]["scope_score"] == 1
    assert "scope_score" not in hits[0]
    fallback.assert_not_called()


def test_retry_never_relaxes_constraints_or_discards_all_on_empty():
    rows = {"a": {}, "b": {"applicable_grade": 2025}, "c": {"applicable_grade": 2023}}
    hits = [{"id": key, "rerank_score": 1} for key in rows]
    scope = TransferScope(grades=(2025,))
    result = select_transfer_hits(hits[:1], rows, scope, fallback=lambda: hits)
    assert result["retried"] and [h["id"] for h in result["hits"]] == ["a", "b"]
    assert len(select_transfer_hits(hits, rows, scope, fallback=lambda: [])["hits"]) == 2
