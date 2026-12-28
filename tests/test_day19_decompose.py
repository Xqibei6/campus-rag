import pytest

from scripts.day19_decompose import QUESTION, TARGETS, filter_scope, merge, queries, ranks


def hit(key, grade=2025):
    return {"id": key, "entity": {"topic": "转专业", "applicable_grade": grade}}


def test_fixture_preserves_raw_query_and_only_rewrites_second():
    modes = queries(QUESTION)
    assert modes["split"] == modes["filtered"]
    assert "".join(modes["split"]) == QUESTION
    assert modes["inherit"][1] == "2025级转专业，" + modes["split"][1]
    with pytest.raises(ValueError):
        queries("2023级转专业？")


def test_round_robin_deduplicates_before_cutoff():
    groups = [[hit(i) for i in "abcde"], [hit(i) for i in "dbefg"]]
    assert [h["id"] for h in merge(groups)] == list("adbce")
    assert merge([[], [hit("x")]]) == [hit("x")]
    assert merge([]) == []


def test_scope_before_merge_blocks_wrong_grade_and_preserves_general():
    groups = [[hit("x", None)], [hit("old", 2023), hit("current")]]
    assert merge(filter_scope(groups, QUESTION)) == [hit("x", None), hit("current")]
    assert groups[1][0]["id"] == "old"


def test_target_ranks_are_global_and_one_based():
    assert ranks(["other", TARGETS[1] + "abcd"]) == [None, 2]
