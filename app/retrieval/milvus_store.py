"""Create or validate the CampusRAG Milvus collection without replacing data."""

import os

from pymilvus import DataType, MilvusClient

from app.retrieval.embedding import DIMENSION

URI = os.getenv("CAMPUS_MILVUS_URI", "http://127.0.0.1:19530")
COLLECTION = "campus_chunks_v1"
LIVE = "campus_chunks"
VECTOR_FIELD = "embedding"
INDEX_TYPE = "FLAT"
METRIC = "IP"
TIMEOUT = 30


def chunk_schema():
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("source_id", DataType.VARCHAR, max_length=256)
    schema.add_field("document_sha256", DataType.VARCHAR, max_length=64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192)
    schema.add_field("topic", DataType.VARCHAR, max_length=128)
    schema.add_field("publisher", DataType.VARCHAR, max_length=512, nullable=True)
    schema.add_field("applicable_grade", DataType.INT32, nullable=True)
    schema.add_field("direction", DataType.VARCHAR, max_length=32, nullable=True)
    schema.add_field("citation", DataType.JSON)
    schema.add_field("embedding_input_sha256", DataType.VARCHAR, max_length=64)
    schema.add_field("embedding_revision", DataType.VARCHAR, max_length=128)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=DIMENSION)
    return schema


def validate_schema(actual: dict) -> None:
    """Compare the properties we rely on, ignoring server-generated field IDs."""
    if actual.get("auto_id") or actual.get("enable_dynamic_field"):
        raise ValueError("需要手动指定主键并关闭动态字段")
    fields = {f["name"]: f for f in actual["fields"]}
    expected = {f["name"]: f for f in chunk_schema().to_dict()["fields"]}
    if fields.keys() != expected.keys():
        raise ValueError(f"集合字段不匹配：{sorted(fields.keys() ^ expected.keys())}")
    for name, spec in expected.items():
        field = fields[name]
        for key in ("type", "is_primary", "nullable"):
            if field.get(key, False) != spec.get(key, False):
                raise ValueError(f"{name} 的 {key} 不匹配")
        for key, value in spec.get("params", {}).items():
            if str(field.get("params", {}).get(key)) != str(value):
                raise ValueError(f"{name} 的 {key} 应为 {value}")


def ensure_collection(client: MilvusClient, name: str = COLLECTION) -> bool:
    """Return True on creation. Never drop or rewrite an existing collection."""
    created = not client.has_collection(name, timeout=TIMEOUT)
    if created:
        indexes = client.prepare_index_params()
        indexes.add_index(field_name=VECTOR_FIELD, index_type=INDEX_TYPE, metric_type=METRIC)
        client.create_collection(
            collection_name=name, schema=chunk_schema(), index_params=indexes, timeout=TIMEOUT,
        )
    validate_schema(client.describe_collection(name, timeout=TIMEOUT))
    names = client.list_indexes(name, field_name=VECTOR_FIELD, timeout=TIMEOUT)
    if len(names) != 1:
        raise ValueError(f"{name} 的 {VECTOR_FIELD} 需要一个向量索引，实际为 {names}")
    index = client.describe_index(name, index_name=names[0], timeout=TIMEOUT)
    if (index.get("field_name"), index.get("index_type"), index.get("metric_type")) != (
        VECTOR_FIELD, INDEX_TYPE, METRIC
    ):
        raise ValueError(f"{name} 的向量索引不匹配，需要 {INDEX_TYPE} + {METRIC}")
    client.load_collection(name, timeout=TIMEOUT)
    return created


def main():
    client = MilvusClient(uri=URI, timeout=8)
    try:
        created = ensure_collection(client)
        print(f"{'已创建' if created else '已复用'} {COLLECTION}，{DIMENSION} 维，{INDEX_TYPE} + {METRIC}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
