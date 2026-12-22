import numpy as np
import pytest

from scripts.day5_dense import rank


def test_rank_keeps_original_evidence_and_handles_negative_scores():
    docs = {i: dict(doc_id=i, title=str(i), url=f"/{i}", applicable_grade=2025)
            for i in range(3)}
    chunks = [dict(doc_id=i, chunk_id=f"c{i}", source_id=str(i), text=f"text{i}",
                   sections=[str(i)], locators=[f"p{i}"]) for i in range(3)]
    query = np.array([1., 0.])
    vectors = np.array([[0., 1.], [-1., 0.], [1., 0.]])
    hits = rank(query, vectors, chunks, docs, k=3)
    assert [(h["row"], h["score"], h["text"], h["url"]) for h in hits] == [
        (2, 1., "text2", "/2"), (0, 0., "text0", "/0"), (1, -1., "text1", "/1"),
    ]
    assert rank(query, vectors, chunks, docs, k=1) == hits[:1]


@pytest.mark.parametrize("k", [0, 2])
def test_rank_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k 超出"):
        rank(np.ones(1), np.ones((1, 1)), [{}], {}, k=k)


@pytest.mark.parametrize("shape", [(1,), (1, 2), (2, 1)])
def test_rank_rejects_mismatched_rows_or_dimensions(shape):
    with pytest.raises(ValueError, match="形状"):
        rank(np.ones(1), np.ones(shape), [{}], {}, k=1)
