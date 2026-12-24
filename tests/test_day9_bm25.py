import math
from copy import deepcopy

import pytest

from app.retrieval.bm25 import BM25Index, tokenize
from scripts.day9_bm25 import compare, measure, validate_dense


def block(key, text):
    return {"chunk_id": key, "text": text, "doc_id": key, "start": 0, "end": len(text)}


def test_normalize_grades_numbers_and_letters():
    assert tokenize("２０２５级转专业 PC端") == ["2025级", "转专", "专业", "pc", "端"]
    assert tokenize("政教〔2018〕7号") == tokenize("政教[２０１８]７号") == ["政教", "[2018]7号"]
    assert tokenize("2023级") != tokenize("2025级")
    assert tokenize("政教〔2018〕8号") != tokenize("政教〔2018〕7号")


def test_no_cross_boundary_pairs():
    assert tokenize("转入，申请表") == ["转入", "申请", "请表"]
    assert tokenize("转入，申请表", "char") == list("转入申请表")
    with pytest.raises(ValueError):
        tokenize("测试", "word")


def test_hand_scored_bm25():
    # Three chunks, mean length 2. The first repeats a term present in two chunks.
    ix = BM25Index([block("a", "x x"), block("b", "x y z"), block("c", "y")])
    a, b = ix.search("x")
    assert [a["id"], b["id"]] == ["a", "b"]
    idf = math.log(1 + 1.5 / 2.5)
    assert a["score"] == pytest.approx(idf * 2 * 2.5 / (2 + 1.5))
    assert b["score"] == pytest.approx(idf * 2.5 / (1 + 1.5 * (.25 + .75 * 3 / 2)))
    assert ix.search("x x x") == [a, b]
    assert ix.search("x", 1) == [a]


def test_rare_terms_length_and_unmatched_tokens():
    ix = BM25Index([block("a", "x y"), block("b", "x"), block("c", "z")])
    assert ix.idf["y"] > ix.idf["x"]
    assert ix.search("x")[0]["id"] == "b"
    assert ix.search("y unseen") == ix.search("y")
    assert ix.search("unseen") == ix.search("！？") == []
    with pytest.raises(ValueError):
        ix.search("   ")


def test_ties_and_partial_document_number_match():
    chunks = [block("b", "政教[2018]7号"), block("a", "政教〔2018〕7号")]
    ix = BM25Index(chunks)
    assert ix.search("政教〔2018〕7号") == BM25Index(reversed(chunks)).search("政教[2018]7号")
    assert [h["id"] for h in ix.search("政教〔2018〕7号")] == ["a", "b"]
    assert ix.search("〔2018〕8号") == []
    assert ix.search("政教〔2018〕8号") == ix.search("政教")


@pytest.mark.parametrize("k", [-1, 0, 0.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        BM25Index([block("a", "转入")]).search("转入", k)


@pytest.mark.parametrize("kwargs", [{"k1": 0}, {"k1": math.inf}, {"b": -1}, {"b": 1.1}])
def test_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        BM25Index([block("a", "转入")], **kwargs)


def test_invalid_corpora():
    for chunks in [[], [block("a", "")], [block("a", "x"), block("a", "y")]]:
        with pytest.raises(ValueError):
            BM25Index(chunks)


def test_report_covers_missing_terms_without_padding():
    chunks = {"a": block("a", "转入")}
    record = measure(BM25Index(chunks.values()), "转出", chunks, [chunks["a"]])
    assert record["ids"] == record["scores"] == []
    assert record["ranks"] == [None]


def test_compare_by_id_excluding_clarification_and_distinguish_partial():
    def row(key, ranks, action="answer"):
        return {"id": key, "action": action, "ranks": ranks}

    dense = [row("a", [1, 8]), row("b", [2]), row("c", [1]), row("d", [6]), row("e", [1], "clarify")]
    lexical = [row("e", [1], "clarify"), row("b", [None]), row("a", [1, 5]),
               row("d", [None]), row("c", [4])]
    result = compare(dense, lexical)
    assert result["complete"] == {
        "both": ["c"], "dense_only": ["b"], "bm25_only": ["a"], "neither": ["d"],
    }
    assert result["recall"] == {"improved": ["a"], "worse": ["b"], "equal": ["c", "d"]}
    with pytest.raises(ValueError):
        compare(dense, lexical[1:])


def test_reject_changed_corpus_queries_and_ranks():
    chunks = {"a": block("a", "转入")}
    cases = [{"id": "q", "expected_action": "answer", "spans": [chunks["a"]]}]
    config = {"limit": 20, "dev_sha256": "dev", "chunks_sha256": "data"}
    dense = {"config": {**config, "retrieval": "dense FLAT/IP"},
             "results": [{"id": "q", "action": "answer", "ids": ["a"], "ranks": [1]}]}
    validate_dense(dense, config, cases, chunks)
    for field in config:
        with pytest.raises(ValueError):
            validate_dense(dense, {**config, field: "changed"}, cases, chunks)
    for patch in [{"ids": ["missing"]}, {"ranks": [None]}, {"action": "clarify"}]:
        bad = deepcopy(dense)
        bad["results"][0].update(patch)
        with pytest.raises(ValueError):
            validate_dense(bad, config, cases, chunks)
