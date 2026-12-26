from copy import deepcopy
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest

from app.retrieval.hybrid import fuse
from scripts.day11_rerank import DENSE_REVISION, diagnose, measure, stats, validate


def test_trace_distinguishes_unavailable_cut_and_failed_promotion():
    assert diagnose([None, 11, 5, 1, 8, 9], [None, None, 8, 1, 4, 9], 10) == [
        "absent", "cut_before", "demoted", "kept", "rescued", "still_out",
    ]
    with pytest.raises(ValueError, match="候选外"):
        diagnose([11], [1], 10)
    with pytest.raises(ValueError, match="丢失"):
        diagnose([2], [None], 10)


def example():
    rows = [{"id": str(i), "distance": 1 / i} for i in range(1, 21)]
    chunks = {r["id"]: {"text": r["id"], "doc_id": r["id"], "start": 0, "end": 1}
              for r in rows}
    case = {"id": "test", "question": "问", "expected_action": "answer",
            "spans": [{"doc_id": "8", "start": 0, "end": 1}]}
    return case, fuse(rows, []), chunks


def test_live_tie_difference_does_not_change_frozen_quality():
    case, pool, chunks = example()
    chain = Mock()
    chain.invoke.return_value = {"candidates": pool[::-1]}
    scorer = Mock()
    scorer.score.side_effect = lambda q, texts: [float(t == "8") for t in texts]
    row = measure(case, pool, chunks, chain, scorer, 10)
    assert scorer.score.call_count == 2
    assert not row["live_same_ids"]
    assert row["outcomes"] == ["rescued"]
    assert row["top_ids"][0] == "8" and row["order"][0]["rank"] == 8
    assert row["total_ms"] == pytest.approx(row["retrieval_ms"] + row["rerank_ms"])


def test_depth_five_cannot_improve_coverage_and_no_double_scoring():
    case, pool, chunks = example()
    chain = Mock()
    chain.invoke.return_value = {"candidates": pool}
    scorer = Mock()
    scorer.score.return_value = list(range(5))
    row = measure(case, pool, chunks, chain, scorer, 5)
    assert scorer.score.call_count == 1
    assert row["outcomes"] == ["cut_before"]
    assert row["top_ids"] == list("54321")
    report = stats([row], 5)
    assert report["candidate"]["recall"] == report["final"]["recall"] == 0


def test_summary_percentile_uses_all_queries_quality_only_answer():
    results = [
        {"id": str(i), "action": "answer" if i == 1 else "clarify",
         "ranks": [1] if i == 1 else [None], "before": [8], "n": 10,
         "live_same_ids": True, "outcomes": ["rescued"],
         "total_ms": i, "rerank_ms": i - 1, "retrieval_ms": 1}
        for i in range(1, 21)
    ]
    result = stats(results, 10)
    assert result["outcomes"] == {"rescued": 1}
    assert result["total_ms"] == {"median": 10.5, "p95": 19}
    assert result["final"]["complete"] == 1
    assert result["pairs"] == 200
    assert result["short_pools"] == 0
    assert result["gained"] == ["1"] and not result["lost"]


def test_reject_mixed_or_corrupted_snapshot():
    case, pool, chunks = example()
    cases = [case]
    config = {"revision": DENSE_REVISION, "chunks_sha256": "abc", "c": 60,
              "dev_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              "mode": "bigram", "limit": 20, "top_k": 5}
    row = {"id": "test", "action": "answer", "top_ids": list("12345"),
           "candidates": pool, "ranks": {"rrf": [8]}}
    data = {"config": config, "full": {"results": [row]}}
    assert validate(data, cases, chunks, "abc") == {"test": row}
    with pytest.raises(ValueError, match="chunks_sha256"):
        validate(data, cases, chunks, "other")
    corrupted = deepcopy(data)
    corrupted["full"]["results"][0]["candidates"][-1]["score"] = 100
    with pytest.raises(ValueError, match="融合轨迹"):
        validate(corrupted, cases, chunks, "abc")
    with pytest.raises(ValueError, match="dev_sha256"):
        validate(data, [dict(case, question="变更")], chunks, "abc")


def test_short_pools_and_per_question_regressions():
    rows = [
        {"id": key, "action": "answer", "n": n, "before": before, "ranks": after,
         "live_same_ids": True, "outcomes": diagnose(before, after, 30),
         "total_ms": 7, "rerank_ms": 5, "retrieval_ms": 2}
        for key, n, before, after in [
            ("A", 23, [2, 5], [1, 6]),
            ("B", 30, [8, 4], [1, 2]),
            ("C", 26, [1, 6], [6, 1]),
        ]
    ]
    report = stats(rows, 30)
    assert report["short_pools"] == 2
    assert report["gained"] == ["B"]
    assert report["lost"] == ["A"]
    assert report["outcomes"] == {"kept": 2, "demoted": 2, "rescued": 2}
