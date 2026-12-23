from hashlib import sha256
import json
from unittest.mock import Mock

import numpy as np
import pytest

from app.ingestion import import_snapshot as ingest
from app.retrieval.embedding import DIMENSION, REVISION


@pytest.fixture
def snapshot(tmp_path):
    directory = tmp_path / "day5_dense"
    directory.mkdir()
    doc = dict(doc_id="d"*64, source_id="test", sha256="a"*64, title="测试", url="example",
               publisher=None, topic="转专业", applicable_grade=2025, parent_url=None,
               notice_date=None, scope=None)
    chunks = [dict(doc_id=doc["doc_id"], source_id="test", sha256=doc["sha256"],
                   chunk_id=i*64, text="正文"+i, sections=[], pages=[], locators=[], start=0, end=3)
              for i in "12"]
    report = dict(model="BAAI/bge-m3", revision=REVISION, vector_shape=[2, DIMENSION], sha256={})
    for name, entries in [("documents.jsonl", [doc]), ("chunks.jsonl", chunks)]:
        raw = "".join(json.dumps(e) + "\n" for e in entries).encode()
        (tmp_path / name).write_bytes(raw)
        report["sha256"][name] = sha256(raw).hexdigest()
    (directory / "report.json").write_text(json.dumps(report))
    np.savez(directory / "vectors.npz", vectors=np.eye(2, DIMENSION, dtype=np.float32),
             chunk_ids=[c["chunk_id"] for c in chunks])
    return tmp_path


def test_load_rows_aligns_by_id(snapshot):
    first, second = ingest.load_rows(snapshot)
    assert first["embedding"][:2] == [1, 0]
    assert second["embedding"][:2] == [0, 1]
    assert second["text"] == "正文2"
    assert second["embedding_revision"] == REVISION


@pytest.mark.parametrize("name", ["documents.jsonl", "chunks.jsonl"])
def test_stale_snapshot(snapshot, name):
    (snapshot / name).write_bytes(b"")
    with pytest.raises(ValueError, match=name):
        ingest.load_rows(snapshot)


def test_other_embedding_space(snapshot):
    report = snapshot / "day5_dense/report.json"
    report.write_text(report.read_text().replace(REVISION, "changed"))
    with pytest.raises(ValueError, match="模型"):
        ingest.load_rows(snapshot)


@pytest.mark.parametrize("ids", [["2"*64, "1"*64], ["1"*64, "1"*64]])
def test_bad_vector_ids(snapshot, ids):
    np.savez(snapshot / "day5_dense/vectors.npz", vectors=np.eye(2, DIMENSION, dtype=np.float32),
             chunk_ids=ids)
    with pytest.raises(ValueError, match="ID"):
        ingest.load_rows(snapshot)


@pytest.mark.parametrize("ids", [[], ["a", "a"]])
def test_invalid_rows_never_reach_database(ids):
    client = Mock()
    with pytest.raises(ValueError):
        ingest.publish(client, [{"chunk_id": k} for k in ids])
    assert not client.mock_calls


def test_wrong_text_with_correct_count(snapshot):
    rows = ingest.load_rows(snapshot)
    client = Mock()
    client.query.return_value = [{"count(*)": 2}]
    client.get.return_value = list(reversed(rows))
    assert ingest.matches(client, "sample", rows)
    client.get.return_value[0] = dict(rows[1], text="错配")
    assert not ingest.matches(client, "sample", rows)


def test_last_partial_batch_and_check_before_publish(monkeypatch):
    client = Mock()
    client.upsert.side_effect = [{"upsert_count": 2}, {"upsert_count": 1}]
    monkeypatch.setattr(ingest, "matches", lambda *args: False)
    with pytest.raises(RuntimeError, match="写后校验"):
        ingest.write_batches(client, "test", [1, 2, 3], 2)
    assert [call.kwargs["data"] for call in client.upsert.call_args_list] == [[1, 2], [3]]


def test_failed_update_keeps_alias(monkeypatch):
    client = Mock()
    client.list_aliases.return_value = {"aliases": [ingest.LIVE]}
    client.describe_alias.return_value = {"collection_name": ingest.COLLECTION}
    monkeypatch.setattr(ingest, "ensure_collection", lambda *args: True)
    monkeypatch.setattr(ingest, "matches", lambda *args: False)
    client.upsert.side_effect = [{"upsert_count": 1}, TimeoutError]
    with pytest.raises(TimeoutError):
        ingest.publish(client, [{"chunk_id": "a"}, {"chunk_id": "b"}], batch_size=1)
    assert all(c.kwargs["collection_name"] != ingest.COLLECTION
               for c in client.upsert.call_args_list)
    client.alter_alias.assert_not_called()
    client.drop_collection.assert_not_called()


def test_identical_snapshot_is_skipped(monkeypatch):
    client = Mock()
    client.list_aliases.return_value = {"aliases": [ingest.LIVE]}
    client.describe_alias.return_value = {"collection_name": ingest.COLLECTION}
    monkeypatch.setattr(ingest, "ensure_collection", lambda *args: False)
    monkeypatch.setattr(ingest, "matches", lambda *args: True)
    assert ingest.publish(client, [{"chunk_id": "a"}])["written"] == 0
    client.upsert.assert_not_called()
    client.alter_alias.assert_not_called()
