import pytest

from scripts.day6_parity import compare_hits


def example(scores):
    rows = {k: dict(text="原文", source_id=k, citation={"url": k}) for k in ("a", "b")}
    reference = [dict(chunk_id=k, score=s) for k, s in zip(rows, scores, strict=True)]
    hits = [dict(id=r["chunk_id"], distance=r["score"], entity=rows[r["chunk_id"]].copy())
            for r in reference]
    return reference, hits, rows


def test_exact_match():
    assert compare_hits(*example([0.9, 0.4]))["swaps"] == []


def test_near_tie_preserves_each_source():
    ref, hits, rows = example([0.5, 0.49999994])
    result = compare_hits(ref, hits[::-1], rows)
    assert result["ids"] == ["b", "a"]
    assert result["swaps"] == [{"rank": 1, "same_text": True}, {"rank": 2, "same_text": True}]


def test_real_inversion_fails():
    ref, hits, rows = example([0.9, 0.4])
    with pytest.raises(ValueError, match="非同分"):
        compare_hits(ref, hits[::-1], rows)


@pytest.mark.parametrize("bad", ["duplicate", "missing", "citation", "score", "nan"])
def test_bad_hit_fails(bad):
    ref, hits, rows = example([0.5, 0.5])
    if bad == "duplicate":
        hits[1] = hits[0]
    elif bad == "missing":
        hits.pop()
    elif bad == "citation":
        hits[1]["entity"]["citation"] = rows["a"]["citation"]
    else:
        hits[1]["distance"] = 0 if bad == "score" else float("nan")
    with pytest.raises(ValueError):
        compare_hits(ref, hits, rows)
