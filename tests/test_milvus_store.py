from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest
from pymilvus import DataType, MilvusClient

from app.ingestion.milvus_rows import chunk_row, transfer_direction
from app.retrieval.milvus_store import COLLECTION, chunk_schema, ensure_collection


@pytest.fixture
def client():
    stub = Mock(spec=MilvusClient)
    stub.prepare_index_params.return_value = MilvusClient.prepare_index_params()
    stub.has_collection.return_value = True
    stub.describe_collection.return_value = chunk_schema().to_dict()
    stub.list_indexes.return_value = ["embedding"]
    stub.describe_index.return_value = dict(field_name="embedding", index_type="FLAT", metric_type="IP")
    return stub


def test_create_then_reuse(client):
    client.has_collection.side_effect = [False, True]
    assert ensure_collection(client) is True
    assert ensure_collection(client) is False
    client.create_collection.assert_called_once()
    kwargs = client.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == COLLECTION
    assert client.load_collection.call_count == 2
    client.drop_collection.assert_not_called()


@pytest.mark.parametrize("field,changed", [
    ("embedding", {"params": {"dim": 768}}),
    ("chunk_id", {"is_primary": False}),
    ("text", {"params": {"max_length": 500}}),
    ("applicable_grade", {"nullable": False}),
    ("publisher", {"type": DataType.INT64}),
])
def test_incompatible_schema_is_not_replaced(client, field, changed):
    fields = client.describe_collection.return_value["fields"]
    next(f for f in fields if f["name"] == field).update(changed)
    with pytest.raises(ValueError, match=field):
        ensure_collection(client)
    client.drop_collection.assert_not_called()
    client.create_collection.assert_not_called()
    client.load_collection.assert_not_called()


@pytest.mark.parametrize("indexes,metric", [([], "IP"), (["embedding"], "L2")])
def test_missing_or_incompatible_index(client, indexes, metric):
    client.list_indexes.return_value = indexes
    client.describe_index.return_value["metric_type"] = metric
    with pytest.raises(ValueError, match="索引"):
        ensure_collection(client)
    client.load_collection.assert_not_called()
    client.drop_index.assert_not_called()


def test_connection_error_does_not_trigger_creation(client):
    client.has_collection.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        ensure_collection(client)
    client.create_collection.assert_not_called()


@pytest.fixture
def sample():
    ids = dict(doc_id="d" * 64, source_id="college", sha256="a" * 64)
    doc = dict(**ids, title="示例", topic="转专业", publisher=None, applicable_grade=None,
               parent_url=None, notice_date=None, scope=None, url="https://example.org")
    chunk = dict(**ids, chunk_id="c" * 64, text="请到转入学院查询", start=0, end=8,
                 sections=["六、转出流程"], pages=[1], locators=["p1"])
    vector = np.zeros(1024, dtype=np.float32)
    vector[0] = 1
    return chunk, doc, vector


def test_row_preserves_unknown_grade_and_uses_heading(sample):
    row = chunk_row(*sample, revision="test")
    assert set(row) == {f["name"] for f in chunk_schema().to_dict()["fields"]}
    assert row["applicable_grade"] is None and row["publisher"] is None
    assert row["direction"] == "转出"
    assert row["citation"]["pages"] == [1]
    assert row["embedding_input_sha256"] == sha256(row["text"].encode()).hexdigest()
    assert row["document_sha256"] == "a" * 64
    assert row["embedding_revision"] == "test"


def test_direction_requires_clear_scope():
    assert transfer_direction("转专业", ["五、转入流程"]) == "转入"
    assert transfer_direction("转专业", []) is None
    assert transfer_direction("转专业", ["转入流程", "转出流程"]) is None
    assert transfer_direction("转专业", ["三、申请资格"]) is None
    assert transfer_direction("竞赛", ["转入流程"]) is None


@pytest.mark.parametrize("key", ["doc_id", "source_id", "sha256"])
def test_row_checks_source_identity(sample, key):
    sample[0][key] = "incorrect"
    with pytest.raises(ValueError, match=key):
        chunk_row(*sample, revision="test")


@pytest.mark.parametrize("vector", [np.zeros(1024), np.ones(512), np.full(1024, np.nan)])
def test_row_rejects_invalid_vectors(sample, vector):
    with pytest.raises(ValueError, match="向量"):
        chunk_row(*sample[:2], vector, revision="test")
