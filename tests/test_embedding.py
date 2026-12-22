from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from app.retrieval.embedding import DenseEncoder, normalize_cls
from scripts.day5_sample import EXAMPLES, select_chunks


def test_cls_pooling_normalizes_rows_independently():
    hidden = torch.tensor([[[3, 4], [7, 0]], [[-6, 0], [5, 5]]], dtype=torch.float16)
    vectors = normalize_cls(hidden)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [-1, 0]], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-6)


@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_bad_embedding_cannot_enter_search(value):
    with pytest.raises(ValueError, match="向量"):
        normalize_cls(torch.tensor([[[value, 0]]]))


@pytest.fixture
def encoder():
    # No network, model download or GPU required.
    stub = DenseEncoder.__new__(DenseEncoder)
    stub.device = "cpu"
    return stub


def test_batch_preserves_row_order_and_tail(encoder):
    calls = []

    def tokenize(texts, **options):
        calls.append(texts)
        assert not options["truncation"]
        return BatchEncoding({"input_ids": torch.tensor([[len(s), 1] for s in texts])})

    def model(input_ids):
        return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(1))

    encoder.tokenizer = tokenize
    encoder.model = model
    rows = encoder.encode(["一", "二二", "三三三"], batch_size=2)
    assert calls == [["一", "二二"], ["三三三"]]
    assert rows.shape == (3, 2)
    np.testing.assert_allclose(rows[:, 0] / rows[:, 1], [1, 2, 3])


@pytest.mark.parametrize("texts,size", [([], 1), (["", "甲"], 2), (["甲"], 0)])
def test_invalid_inputs(encoder, texts, size):
    with pytest.raises(ValueError):
        encoder.encode(texts, size)


def test_too_long_input_is_not_silently_truncated(encoder):
    encoder.tokenizer = lambda *args, **kwargs: BatchEncoding({"input_ids": torch.ones((1, 8193))})
    with pytest.raises(ValueError, match="8192"):
        encoder.encode(["长文本"])


def test_select_sample_in_declared_order():
    chunks = [{"source_id": source, "text": phrase} for _, source, phrase in EXAMPLES]
    assert select_chunks(list(reversed(chunks))) == chunks
    with pytest.raises(ValueError, match="0 块"):
        select_chunks(chunks[1:])
    with pytest.raises(ValueError, match="2 块"):
        select_chunks(chunks + [chunks[0]])
