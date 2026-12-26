"""Exact dense retrieval with optional, explicit metadata constraints."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from app.retrieval.milvus_store import DIMENSION, LIVE, METRIC, TIMEOUT, VECTOR_FIELD


class SearchFilter(Protocol):
    def expression(self) -> tuple[str, dict]: ...


@dataclass(frozen=True)
class MetadataFilter:
    topic: str | None = None
    grades: tuple[int, ...] = ()
    publisher: str | None = None
    direction: str | None = None

    def expression(self) -> tuple[str, dict]:
        """Bind values through Milvus templates. Never accept a raw expression."""
        parts, params = [], {}
        if self.direction not in (None, "转入", "转出"):
            raise ValueError("方向必须是转入、转出或未指定")
        for field in ("topic", "publisher", "direction"):
            value = getattr(self, field)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} 不得为空")
                parts.append(f"{field} == {{{field}}}")
                params[field] = value.strip()
        if self.grades:
            if any(type(year) is not int or not 1000 <= year <= 9999 for year in self.grades):
                raise ValueError("年级应为四位整数")
            parts.append("(applicable_grade in {grades} or applicable_grade is null)")
            params["grades"] = sorted(set(self.grades))
        return " and ".join(parts), params


def search_chunks(
    client: MilvusClient,
    query: np.ndarray,
    k: int,
    *,
    filters: SearchFilter = MetadataFilter(),
) -> list[dict]:
    """Search one normalized query. Empty hits are distinct from a database failure."""
    if type(k) is not int or k <= 0:
        raise ValueError("k 必须是正整数")
    if not isinstance(query, np.ndarray) or query.shape != (DIMENSION,):
        raise ValueError(f"需要一条形状为 ({DIMENSION},) 的问题向量")
    if query.dtype.kind not in "fiu" or not np.isfinite(query).all():
        raise ValueError("查询向量必须是有限实数")
    if not np.isclose(np.linalg.norm(query), 1.0, atol=1e-5):
        raise ValueError("查询向量需先做 L2 归一化")

    expression, params = filters.expression()
    try:
        results = client.search(
            collection_name=LIVE,
            data=[query.tolist()],
            anns_field=VECTOR_FIELD,
            search_params={"metric_type": METRIC},
            limit=k,
            filter=expression,
            filter_params=params,
            output_fields=["text", "source_id", "citation", "doc_id", "topic",
                           "applicable_grade", "publisher", "direction"],
            consistency_level="Strong",
            timeout=TIMEOUT,
        )
    except (MilvusException, TimeoutError) as exc:
        raise RuntimeError(f"Milvus 查询 {LIVE} 失败：{exc}") from exc
    return [
        {"id": hit.id, "distance": hit.distance, "entity": hit["entity"]}
        for hit in results[0]
    ]
