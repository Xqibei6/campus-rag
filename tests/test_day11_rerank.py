from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding

from app.retrieval.rerank import CrossEncoder, rerank


def fixture_data():
    candidates = [{"id": str(i), "rank": i, "score": 1 / i} for i in range(1, 9)]
    chunks = {str(i): {"text": f"正文{i}"} for i in range(1, 9)}
    return candidates, chunks


def test_t04_eighth_block_needs_a_wide_enough_pool():
    candidates, chunks = fixture_data()
    before = deepcopy(candidates)
    scorer = Mock()
    scorer.score.side_effect = lambda q, texts: [float(t == "正文8") for t in texts]
    small = rerank("志愿", candidates, chunks, scorer, candidate_k=5)
    wide = rerank("志愿", candidates, chunks, scorer, candidate_k=10)
    assert [h["id"] for h in small["hits"]] == list("12345")
    assert [h["id"] for h in wide["hits"]] == list("81234")
    assert wide["hits"][0] == dict(before[7], rerank_score=1.0, rerank_rank=1)
    assert candidates == before
    assert len(wide["candidates"]) == 8
    scorer.score.assert_called_with("志愿", [f"正文{i}" for i in range(1, 9)])


def test_empty_candidates_do_not_call_model():
    scorer = Mock()
    assert rerank("问", [], {}, scorer, candidate_k=5) == {"candidates": [], "hits": []}
    scorer.score.assert_not_called()


@pytest.mark.parametrize("params", [{"candidate_k": 4}, {"candidate_k": True},
                                    {"candidate_k": 8, "top_k": 0}])
def test_invalid_limits(params):
    with pytest.raises(ValueError):
        rerank("问", [], {}, Mock(), **params)


def test_no_silent_drop_on_invalid_snapshot():
    candidates, chunks = fixture_data()
    with pytest.raises(KeyError):
        rerank("问", candidates, {}, Mock(), candidate_k=5)
    with pytest.raises(ValueError, match="重复"):
        rerank("问", candidates * 2, chunks, Mock(), candidate_k=10)
    with pytest.raises(ValueError, match="问题"):
        rerank(" ", [], {}, Mock(), candidate_k=5)


@pytest.mark.parametrize("bad", [[], [1.0] * 4, [1.0] * 4 + [float("nan")],
                                 [1.0] * 4 + [float("inf")]])
def test_invalid_logit_vector(bad):
    scorer = Mock()
    scorer.score.return_value = bad
    with pytest.raises(ValueError, match="精排分数"):
        rerank("问", *fixture_data(), scorer, candidate_k=5)


def fake_encoder():
    scorer = CrossEncoder.__new__(CrossEncoder)
    scorer.device = "cpu"
    scorer.batch_size = 2
    scorer.tokenizer = Mock()
    scorer.model = Mock()
    return scorer


def test_joint_encoding_preserves_negative_scores_and_last_batch():
    scorer = fake_encoder()
    scorer.tokenizer.side_effect = lambda qs, ts, **kw: BatchEncoding(
        {"input_ids": torch.ones(len(qs), 5, dtype=torch.long)})
    scorer.model.side_effect = [SimpleNamespace(logits=torch.tensor([[-3.], [1.]])),
                                SimpleNamespace(logits=torch.tensor([[-1.]]))]
    assert scorer.score("问", ["甲", "乙", "丙"]) == [-3, 1, -1]
    assert scorer.tokenizer.call_args_list[0].args == (["问", "问"], ["甲", "乙"])
    assert scorer.tokenizer.call_args_list[1].args == (["问"], ["丙"])
    assert scorer.tokenizer.call_args.kwargs["truncation"] is False


def test_no_silent_truncation_or_bad_output_shape():
    scorer = fake_encoder()
    scorer.tokenizer.return_value = BatchEncoding({"input_ids": torch.ones(1, 8193)})
    with pytest.raises(ValueError, match="长度"):
        scorer.score("问", ["甲"])
    scorer.model.assert_not_called()
    scorer.tokenizer.return_value = BatchEncoding({"input_ids": torch.ones(1, 5)})
    scorer.model.return_value = SimpleNamespace(logits=torch.ones(1, 2))
    with pytest.raises(ValueError, match="一个分数"):
        scorer.score("问", ["甲"])
    with pytest.raises(ValueError, match="空"):
        scorer.score("问", [" "])
