from threading import Barrier

import numpy as np
import pytest

from app.retrieval.hybrid import build_hybrid, fuse
from scripts.day10_hybrid import e1_groups, evaluate


def test_dedup_per_branch_keeps_first_and_compacts_ranks():
    dense = [{"id": key, "distance": score, "entity": {"doc_id": "same"}}
             for key, score in [("a", .99), ("a", .98), ("b", .95)]]
    bm25 = [{"id": "b", "score": 10}, {"id": "b", "score": 9}]
    b, a = fuse(dense, bm25, c=0)
    assert b["id"] == "b" and b["rank"] == 1
    assert b["dense"] == {"rank": 2, "position": 3, "score": .95}
    assert b["bm25"]["score"] == 10
    assert b["score"] == 1.5
    assert a["id"] == "a" and a["score"] == 1 and a["bm25"] is None
    assert a["dense"]["score"] == .99


def test_both_branches_run_concurrently_and_tie_is_stable():
    barrier = Barrier(2)

    def branch(question, k, field, ids):
        assert (question, k) == ("转专业", 2)
        barrier.wait(timeout=5)
        return [{"id": key, field: value} for key, value in zip(ids, [3, 1])]

    chain = build_hybrid(lambda q, k: branch(q, k, "distance", "ba"),
                         lambda q, k: branch(q, k, "score", "ab"), limit=2, top_k=1)
    result = chain.invoke("转专业")
    assert [h["id"] for h in result["candidates"]] == ["a", "b"]
    assert result["hits"] == result["candidates"][:1]


@pytest.mark.parametrize("dense,bm25,expected", [
    ([], [], []),
    ([{"id": "x", "distance": .8}], [], ["x"]),
    ([], [{"id": "y", "score": 2}], ["y"]),
])
def test_no_padding_for_empty_branches(dense, bm25, expected):
    result = build_hybrid(lambda q, k: dense, lambda q, k: bm25).invoke("test")
    assert [h["id"] for h in result["hits"]] == expected


def test_unavailable_database_is_not_a_miss():
    def broken(question, k):
        raise RuntimeError("offline")

    with pytest.raises(RuntimeError, match="offline"):
        build_hybrid(broken, lambda q, k: []).invoke("test")


@pytest.mark.parametrize("args", [{"limit": 0}, {"top_k": -1}, {"c": -1}, {"c": True}])
def test_invalid_config(args):
    with pytest.raises(ValueError):
        build_hybrid(None, None, **args)


def test_empty_key():
    with pytest.raises(ValueError, match="chunk_id"):
        fuse([], [{"id": "", "score": 2}])


@pytest.mark.parametrize("milvus", [True, False])
def test_evaluation_rebuilds_branch_ranks_and_covers_two_chunks(monkeypatch, milvus):
    rows = [{"chunk_id": "a", "text": "转入", "embedding": [0, 1]},
            {"chunk_id": "b", "text": "转出", "embedding": [1, 0]}]
    chunks = {r["chunk_id"]: dict(r, doc_id="d", start=i*2, end=i*2+2)
              for i, r in enumerate(rows)}
    case = {"id": "q", "question": "转入", "expected_action": "answer",
            "spans": [dict(doc_id="d", start=i, end=i+2) for i in [0, 2]]}

    def search(client, vector, limit):
        assert client == "milvus" and limit == 20
        return [{"id": "b", "distance": 1}, {"id": "a", "distance": 0}]

    if milvus:
        monkeypatch.setattr("scripts.day10_hybrid.search_chunks", search)
    report = evaluate(rows, [case], chunks, {"d": "转入转出"}, lambda q: np.array([1, 0]),
                      "milvus" if milvus else None)
    row = report["results"][0]
    assert row["ranks"] == {"dense": [2, 1], "bm25": [1, None], "rrf": [1, 2]}
    assert row["top_ids"] == ["a", "b"]
    assert report["metrics"]["rrf"]["5"]["complete"] == 1


def test_e1_uses_equal_size_controls_and_preserves_source_order():
    rows = [{"source_id": name, "chunk_id": i} for i, name in enumerate([
        "cs-transfer-2025", "design-3d-2026", "cs-transfer-2023", "design-3d-2026",
    ])]
    groups = e1_groups(rows)
    assert groups == {"base": [rows[0]], "unrelated": rows[:2],
                      "other_year": [rows[0], rows[2]]}
    with pytest.raises(ValueError):
        e1_groups(rows[:2])


def test_t04_consensus_can_displace_one_of_two_required_blocks():
    dense = [{"id": str(i), "distance": 1 / i} for i in range(1, 21)]
    bm25 = [{"id": str(i), "score": 20 - rank}
            for rank, i in enumerate([4, 3, 21, 16, 2, 5, 7, 8])]
    bm25 += [{"id": str(i), "score": 12 - rank}
             for rank, i in enumerate([22, 23, 24, 25, 26, 27, 28, 1])]
    ranked = fuse(dense, bm25)
    assert ranked[4]["id"] == "7"
    assert ranked[7]["id"] == "16"
    assert ranked[7]["bm25"]["rank"] == 4
