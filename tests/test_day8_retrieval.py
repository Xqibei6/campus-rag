from copy import deepcopy
from hashlib import sha256

import pytest

from evaluation.retrieval import (
    ROOT, check_annotations, check_split, development, first_ranks, other_occurrences, read, score, summarize,
)


def interval(start, end, doc="a"):
    return {"doc_id": doc, "start": start, "end": end}


def test_two_facts_hand_calculation():
    evidence = [interval(12, 17), interval(30, 36)]
    ranked = [interval(0, 13), interval(11, 17), interval(12, 20),
              interval(30, 36), interval(1, 40, "b")]
    ranks = first_ranks(evidence, ranked)
    assert ranks == [2, 4]
    assert score(ranks, 1) == {"hit": 0, "recall": 0, "rr": 0}
    assert score(ranks, 3) == {"hit": 1, "recall": 0.5, "rr": 0.5}
    assert score(ranks, 5) == {"hit": 1, "recall": 1, "rr": 0.5}


def test_one_chunk_can_supply_two_facts_after_rechunking():
    gold = [interval(4, 6), interval(6, 10)]
    assert first_ranks(gold, [interval(4, 10)]) == [1, 1]
    assert first_ranks(gold, [interval(1, 6), interval(6, 11)]) == [1, 2]


def test_no_credit_for_different_doc_or_partial_fragments():
    assert first_ranks([interval(3, 8)], [
        interval(0, 8, "b"), interval(0, 6), interval(6, 8),
    ]) == [None]
    assert score(first_ranks([interval(3, 8)], []), 5)["rr"] == 0


@pytest.mark.parametrize("k", [0, -1, 1.2, True])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError):
        score([1], k)


def test_macro_average_includes_misses_and_excludes_nondirect_actions():
    rows = [
        {"id": "a", "action": "answer", "ranks": [2, None]},
        {"id": "b", "action": "answer", "ranks": [None]},
        {"id": "c", "action": "clarify", "ranks": [1]},
        {"id": "d", "action": "insufficient", "ranks": [1]},
    ]
    assert summarize(rows)["metrics"]["5"] == {
        "hit_rate": 0.5, "recall": 0.25, "mrr": 0.25, "complete": 0,
    }
    with pytest.raises(ValueError):
        summarize(rows[2:])
    with pytest.raises(ValueError):
        summarize(rows + rows)


def test_dataset_boundary():
    dev = development()
    reserved = read(ROOT / "holdout/final.jsonl")
    check_split(dev, reserved)
    assert len(dev) == 40 and len(reserved) == 10
    assert all(q["spans"] and q["group"] for q in dev + reserved)
    from scripts.day7_ask import select_questions
    with pytest.raises(ValueError):
        select_questions([reserved[0]["id"]])


@pytest.mark.parametrize("field", ["id", "group", "question", "spans", "evidence"])
def test_leakage(field):
    dev = development()[:1]
    held = read(ROOT / "holdout/final.jsonl")[:1]
    held[0][field] = dev[0][field]
    if field == "question":
        held[0][field] += "！？"
    with pytest.raises(ValueError):
        check_split(dev, held)


def test_annotation_integrity():
    doc = {"source_id": "s", "doc_id": "a", "url": "u",
           "blocks": [{"text": "标题"}, {"text": "正文"}]}
    span = dict(interval(3, 5), source_id="s", span_sha256=sha256("正文".encode()).hexdigest())
    case = {"id": "t", "group": "g", "expected_action": "answer",
            "spans": [span], "evidence": [{"url": "u"}]}
    check_annotations([case], [doc])
    for patch in [{"start": -1}, {"end": 6}, {"source_id": "x"}, {"doc_id": "b"},
                  {"span_sha256": "changed"}]:
        bad = deepcopy(case)
        bad["spans"][0].update(patch)
        with pytest.raises(ValueError):
            check_annotations([bad], [doc])
    for spans in [[], [span, span]]:
        with pytest.raises(ValueError):
            check_annotations([{**case, "spans": spans}], [doc])


def test_same_sentence_different_scope_is_diagnostic_only():
    text = "电脑端自愿预购，手机端自愿预购"
    gold = [interval(3, 7)]
    ranked = [dict(interval(8, 15), text=text[8:]), dict(interval(0, 7), text=text[:7])]
    assert first_ranks(gold, ranked) == [2]
    assert other_occurrences(gold, ranked, {"a": text}) == [{"evidence": 1, "rank": 1}]
