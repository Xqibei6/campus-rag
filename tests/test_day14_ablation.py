from unittest.mock import Mock

import numpy as np
import pytest

from evaluation.retrieval import ROOT, check_split, development, read
from scripts import day14_ablation as bench


def test_expansion_preserves_original_and_split():
    old = development()
    full = bench.expanded()
    assert full[:len(old)] == old
    assert len(full) == 78
    check_split(full, read(ROOT / "holdout/final.jsonl"))
    assert sum(q["expected_action"] == "answer" for q in full) == 66
    for q in full[len(old):]:
        assert q["group"] and q["expected_points"] and q["errors_to_avoid"]
        assert len(q["spans"]) == len(q["evidence"]) > 0
        for span in q["spans"]:
            assert 0 <= span["start"] < span["end"]
            assert len(span["span_sha256"]) == 64


def test_duplicate_input_rejected(monkeypatch):
    monkeypatch.setattr(bench, "development", lambda root: [{"id": "1", "question": "问"}])
    monkeypatch.setattr(bench, "read", lambda path: [{"id": "2", "question": "问 "}])
    with pytest.raises(ValueError, match="重复问句"):
        bench.expanded()


def test_filter_runs_before_truncation_and_ties_keep_original_order():
    keys = [str(i) for i in range(25)]
    values = np.ones(len(keys))
    assert len(bench.dense_top(keys, values)) == 20
    selected = bench.dense_top(keys, values, {"24", "20"})
    assert [r["id"] for r in selected] == ["20", "24"]
    assert not bench.dense_top(keys, values, set())


def fixture():
    chunks = {k: dict(chunk_id=k, doc_id="d", start=i*10, end=(i+1)*10,
                      text="申请转入学院") for i, k in enumerate("abc")}
    case = {"id": "T00", "question": "2025级申请转入学院", "expected_action": "answer",
            "spans": [{"doc_id": "d", "start": 8, "end": 12},
                      {"doc_id": "d", "start": 11, "end": 13}]}
    encoder, scorer = Mock(), Mock()
    encoder.encode.return_value = np.array([[1.0]])
    scorer.score.side_effect = lambda q, docs: [1.0] * len(docs)
    return [case], chunks, np.array([[3.], [2.], [1.]]), encoder, scorer


def test_missing_span_counts_against_all_methods_and_preserves_trace():
    result = bench.evaluate(*fixture())
    assert result["uncovered"] == {"T00": [1]}
    assert result["stages"]["dense"][0]["ranks"] == [None, 2]
    for report in result["summary"].values():
        assert report["metrics"]["5"]["recall"] == 0.5
        assert report["metrics"]["5"]["complete"] == 0


def test_filter_applies_to_both_branches_with_unknown_kept():
    metadata = {"a": {"applicable_grade": 2023}, "b": {"applicable_grade": 2025}, "c": {}}
    result = bench.evaluate(*fixture(), metadata)
    for rows in result["stages"].values():
        assert set(rows[0]["ids"]) == {"b", "c"}


def test_inconsistent_matrices_or_metadata_rejected():
    cases, chunks, matrix, encoder, scorer = fixture()
    with pytest.raises(ValueError, match="向量行数"):
        bench.evaluate(cases, chunks, matrix[1:], encoder, scorer)
    with pytest.raises(ValueError, match="元数据"):
        bench.evaluate(cases, chunks, matrix, encoder, scorer, {})


def test_recall_denominator_excludes_clarification():
    rows = [{"id": "1", "action": "answer", "ranks": [1], "ms": 1},
            {"id": "2", "action": "clarify", "ranks": [None], "ms": 20}]
    report = bench.statistics(rows)
    assert report["metrics"]["5"]["recall"] == 1 and report["p95_ms"] == 20
