from unittest.mock import Mock

import numpy as np

from evaluation.retrieval import first_ranks
from scripts.day12_chunks import BASE, CONFIGS, evaluate, make_chunks


def test_seven_one_factor_trials():
    assert BASE == (500, 50)
    assert len(CONFIGS) == len(set(CONFIGS)) == 7
    assert {s for s, o in CONFIGS if o == 50} == {200, 500, 800, 1000}
    assert {o for s, o in CONFIGS if s == 500} == {0, 50, 100, 150}


def test_evidence_is_remapped_by_source_interval():
    docs = [{"doc_id": "d", "source_id": "s", "sha256": "x", "blocks": [
        {"text": "甲乙丙丁戊己庚辛", "kind": "text", "locator": "p", "page": 1, "section": "a"}
    ]}]
    span = [{"doc_id": "d", "start": 3, "end": 5}]
    base = make_chunks(docs, 4, 0)
    other = make_chunks(docs, 4, 1)
    assert not base.keys() & other.keys()
    assert first_ranks(span, list(base.values())) == [None]
    assert first_ranks(span, list(other.values())) == [2]


def test_full_evidence_can_be_lost_in_final_five():
    chunks = {str(i): {"chunk_id": str(i), "doc_id": str(i), "text": "新生",
                       "start": 0, "end": 2} for i in range(6)}
    cases = [{"id": "Q", "expected_action": "answer", "question": "新生",
              "spans": [{"doc_id": "0", "start": 0, "end": 2}]}]
    encoder = Mock()
    encoder.encode.return_value = np.array([[1.]])
    scorer = Mock()
    scorer.score.return_value = list(range(6))
    report = evaluate(cases, chunks, np.arange(6, 0, -1).reshape(6, 1), encoder, scorer)
    row = report["results"][0]
    assert row["covered"] == [True]
    assert row["input_ranks"] == [1] and row["ranks"] == [None]
    assert report["metrics"]["5"]["recall"] == 0
    assert len(row["top_ids"]) == 5
