"""Publish a complete local Day 5 snapshot. One writer, readers use the alias."""

import fcntl
import json
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from pymilvus import MilvusClient

from app.ingestion.milvus_rows import chunk_row
from app.retrieval.embedding import DIMENSION, REVISION
from app.retrieval.milvus_store import COLLECTION, LIVE, TIMEOUT, URI, ensure_collection

BATCH_SIZE = 128


def load_rows(root: Path = Path("data/processed")) -> list[dict]:
    """Check the original bytes before joining the three files by ID."""
    dense = root / "day5_dense"
    report = json.loads((dense / "report.json").read_text(encoding="utf-8"))
    if (report["model"], report["revision"]) != ("BAAI/bge-m3", REVISION):
        raise ValueError("模型或版本与 Day 5 不匹配")

    def verified_jsonl(name):
        raw = (root / name).read_bytes()
        if sha256(raw).hexdigest() != report["sha256"][name]:
            raise ValueError(f"{name} 与向量快照不一致")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    documents = verified_jsonl("documents.jsonl")
    docs = {doc["doc_id"]: doc for doc in documents}
    chunks = verified_jsonl("chunks.jsonl")
    if len(docs) != len(documents) or {c["doc_id"] for c in chunks} != docs.keys():
        raise ValueError("文档 ID 重复或文档与文本块不匹配")
    with np.load(dense / "vectors.npz", allow_pickle=False) as data:
        ids = data["chunk_ids"].tolist()
        vectors = data["vectors"]
    if not chunks or vectors.shape != (len(chunks), DIMENSION) or vectors.dtype != np.float32:
        raise ValueError("向量为空、形状或类型错误")
    if list(vectors.shape) != report["vector_shape"]:
        raise ValueError("向量数量或维度与报告不一致")
    if ids != [c["chunk_id"] for c in chunks] or len(set(ids)) != len(ids):
        raise ValueError("向量与文本块 ID 未对齐或重复")
    return [
        chunk_row(chunk, docs[chunk["doc_id"]], vector, revision=report["revision"])
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def row_count(client, name):
    result = client.query(name, filter="", output_fields=["count(*)"],
                          consistency_level="Strong", timeout=TIMEOUT)
    return result[0]["count(*)"]


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def matches(client, name, rows):
    """A count alone can't detect stale IDs or a vector assigned to the wrong text."""
    if row_count(client, name) != len(rows):
        return False
    for batch in batches(rows, BATCH_SIZE):
        records = client.get(name, ids=[r["chunk_id"] for r in batch], output_fields=["*"],
                             consistency_level="Strong", timeout=TIMEOUT)
        by_id = {r["chunk_id"]: r for r in records}
        for row in batch:
            saved = by_id.get(row["chunk_id"])
            if saved is None:
                return False
            for field, expected in row.items():
                if field == "embedding":
                    if not np.array_equal(saved[field], expected):
                        return False
                elif saved[field] != expected:
                    return False
    return True


def write_batches(client, name, rows, batch_size=BATCH_SIZE):
    """Write to an unpublished collection, never the active version."""
    for batch in batches(rows, batch_size):
        result = client.upsert(collection_name=name, data=batch, timeout=TIMEOUT)
        if result["upsert_count"] != len(batch):
            raise RuntimeError(f"{name} 批次写入数量不符")
    client.flush(name, timeout=TIMEOUT)
    if not matches(client, name, rows):
        raise RuntimeError(f"{name} 写后校验失败")


def active_collection(client, alias):
    aliases = client.list_aliases(timeout=TIMEOUT)["aliases"]
    if alias not in aliases:
        return None
    return client.describe_alias(alias, timeout=TIMEOUT)["collection_name"]


def publish(client, rows, *, alias=LIVE, initial=COLLECTION, batch_size=BATCH_SIZE):
    """Publish a full snapshot, retaining the previous collection for rollback."""
    if batch_size <= 0 or not rows or len({r["chunk_id"] for r in rows}) != len(rows):
        raise ValueError("需要非空完整快照、唯一块 ID 和正批量大小")
    current = active_collection(client, alias)
    target = current or initial
    if current and current != initial and not current.startswith(initial + "_"):
        raise RuntimeError(f"{alias} 指向非本项目集合，停止发布")
    ensure_collection(client, target)
    if matches(client, target, rows):
        if current:
            return {"collection": target, "previous": current, "written": 0}
        written = 0
    else:
        if current or row_count(client, target) != 0:
            target = initial + "_" + uuid4().hex
            if not ensure_collection(client, target):
                raise RuntimeError("新集合名称冲突")
        # A failed batch leaves the reader alias untouched. Keep staging data
        # for diagnosis, never delete a collection after an ambiguous RPC result.
        print(f"写入 {target}，共 {len(rows)} 条", flush=True)
        write_batches(client, target, rows, batch_size)
        written = len(rows)

    if active_collection(client, alias) != current:
        raise RuntimeError("发布期间别名已变化，停止切换")
    switch = client.alter_alias if current else client.create_alias
    switch(collection_name=target, alias=alias, timeout=TIMEOUT)
    if active_collection(client, alias) != target or not matches(client, alias, rows):
        raise RuntimeError("别名切换后校验失败，请核查当前别名和两份数据")
    return {"collection": target, "previous": current, "written": written}


def main():
    Path("logs").mkdir(exist_ok=True)
    with Path("logs/day6-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = load_rows()
        client = MilvusClient(uri=URI, timeout=8)
        try:
            result = publish(client, rows)
            print(json.dumps(dict(result, alias=LIVE, total=len(rows)), ensure_ascii=False))
        finally:
            client.close()


if __name__ == "__main__":
    main()
