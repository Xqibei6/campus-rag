import json
from unittest.mock import Mock

import pytest

from scripts.day20_eval import case_sets, datasets, evaluate, measure


def test_dataset_sizes_and_split():
    dev, final = case_sets()
    assert (len(dev), len(final)) == (90, 10)
    assert len({r["id"] for r in dev + final}) == 100


def test_scoring_requires_source_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.day20_eval.DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="documents.jsonl"):
        datasets()
    (tmp_path / "documents.jsonl").write_text("")
    with pytest.raises(ValueError, match="空数据或重复 doc_id"):
        datasets()


def example():
    q = {"question": "学生问题", "expected_points": ["不得进入模型的标注"],
         "id": "demo", "expected_action": "answer",
         "spans": [dict(doc_id="a", start=0, end=20)]}
    chunks = {"x": dict(doc_id="a", start=0, end=19),
              "y": dict(doc_id="a", start=0, end=20)}
    result = dict(hits=[{"id": "x"}, {"id": "y"}], citations=[1],
                  answer="仅部分证据", action="partial")
    return q, {"result": result, "total_ms": 10}, chunks


def test_retrieval_and_citation_are_distinct(tmp_path):
    q, trace, chunks = example()
    service = Mock()
    service.inspect_answer.return_value = trace
    path = tmp_path / "result.jsonl"
    evaluate(service, [q], chunks, path)
    service.inspect_answer.assert_called_once_with("学生问题", "hybrid")
    row = json.loads(path.read_text())["row"]
    assert row["ranks"] == [2] and row["cited_ranks"] == [None]
    assert row["action"] != row["actual"]
    with pytest.raises(FileExistsError):
        evaluate(service, [q], chunks, path)
    assert service.inspect_answer.call_count == 1


@pytest.mark.parametrize("number", [True, 0, -1, 3])
def test_invalid_reference(number):
    q, trace, chunks = example()
    trace["result"]["citations"] = [number]
    with pytest.raises(ValueError, match="引用越界"):
        measure(q, trace, chunks)


def test_no_citation_does_not_remove_question():
    q, trace, chunks = example()
    trace["result"].update(citations=[], action="insufficient")
    row = measure(q, trace, chunks)
    assert row["cited_ranks"] == [None] and row["actual"] == "insufficient"
