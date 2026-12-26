import pytest

from app.retrieval.rrf import rrf_scores


def test_t04_two_evidence_blocks():
    # T04 的两条证据保留原始排名，其他位置用占位 ID 代替。
    dense = [f"d{i}" for i in range(1, 17)]
    dense[1], dense[15] = "interview", "choices"
    bm25 = ["b1", "b2", "b3", "choices", "interview"]
    scores = rrf_scores([dense, bm25])
    assert scores["choices"] == pytest.approx(0.028782894736842105)
    assert scores["interview"] == pytest.approx(0.0315136476426799)


def test_cross_list_overlap_and_single_hits():
    scores = rrf_scores([["A", "B", "C"], ["B", "D", "A"]], c=1)
    assert scores == pytest.approx({"A": 0.75, "B": 5 / 6, "C": 0.25, "D": 1 / 3})


def test_one_empty_list_and_two_chunks_of_one_document():
    scores = rrf_scores([[], ["doc1-1", "doc1-2"]], c=0)
    assert scores == pytest.approx({"doc1-1": 1.0, "doc1-2": 0.5})


def test_empty_rankings():
    assert rrf_scores([]) == {}
    assert rrf_scores([[], []]) == {}


def test_tied_chunks_are_both_retained():
    assert rrf_scores([["X", "Y"], ["Y", "X"]], c=0) == pytest.approx(
        {"X": 1.5, "Y": 1.5}
    )


def test_negative_constant():
    with pytest.raises(ValueError):
        rrf_scores([["X"]], c=-1)
