from unittest.mock import Mock

import numpy as np
import pytest
from pymilvus.exceptions import MilvusException

from app.retrieval.search import MetadataFilter, search_chunks
from scripts.day6_filters import compare


@pytest.fixture
def query():
    q = np.zeros(1024, dtype=np.float32)
    q[0] = 1
    return q


def test_single_query_preserves_hit_and_does_not_filter_by_default(query):
    client = Mock()
    hit = dict(entity={"text": "申请表"})

    class Hit(dict):
        id = "my_chunk"
        distance = 0.8

    client.search.return_value = [[Hit(hit)]]
    results = search_chunks(client, query, 5)
    assert results == [{"id": "my_chunk", "distance": 0.8, **hit}]
    call = client.search.call_args.kwargs
    assert call["data"] == [query.tolist()]
    assert call["collection_name"] == "campus_chunks"
    assert call["anns_field"] == "embedding"
    assert call["limit"] == 5 and call["timeout"] > 0
    assert call["search_params"] == {"metric_type": "IP"}
    assert call["filter"] == "" and call["filter_params"] == {}


def test_filters_bind_values_and_retain_unknown_grades(query):
    client = Mock()
    client.search.return_value = [[]]
    publisher = '某学院" (示例)'
    f = MetadataFilter(topic="转专业", grades=(2025, 2023, 2025), publisher=publisher, direction="转入")
    assert search_chunks(client, query, 5, filters=f) == []
    args = client.search.call_args.kwargs
    assert args["filter"] == (
        "topic == {topic} and publisher == {publisher} and direction == {direction} "
        "and (applicable_grade in {grades} or applicable_grade is null)"
    )
    assert args["filter_params"] == {
        "topic": "转专业", "publisher": publisher, "direction": "转入", "grades": [2023, 2025]
    }
    client.search.assert_called_once()


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(query, k):
    with pytest.raises(ValueError, match="正整数"):
        search_chunks(Mock(), query, k)


@pytest.mark.parametrize("bad", [
    np.ones((1, 1024)), np.ones(768), np.zeros(0), np.zeros(1024),
    np.full(1024, np.nan), np.full(1024, np.inf), np.ones(1024),
])
def test_invalid_vector(bad):
    client = Mock()
    with pytest.raises(ValueError):
        search_chunks(client, bad, 5)
    client.search.assert_not_called()


@pytest.mark.parametrize("fields", [
    {"topic": " "}, {"publisher": ""}, {"grades": ("2025",)},
    {"grades": (99,)}, {"direction": "随意"},
])
def test_invalid_filters(query, fields):
    client = Mock()
    with pytest.raises(ValueError):
        search_chunks(client, query, 5, filters=MetadataFilter(**fields))
    client.search.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError(), MilvusException(message="unavailable")])
def test_failure_is_not_an_empty_result(query, error):
    client = Mock()
    client.search.side_effect = error
    with pytest.raises(RuntimeError, match="campus_chunks") as info:
        search_chunks(client, query, 5)
    assert info.value.__cause__ is error


def test_rank_cutoff_and_filtered_out_are_different(monkeypatch, query):
    rows = [
        dict(chunk_id=str(i), topic="转专业", applicable_grade=2025, direction="转入",
             embedding=query * (1 - i / 10))
        for i in range(6)
    ]
    rows.append(dict(rows[0], chunk_id="general", direction=None))
    hits = [dict(id=r["chunk_id"], distance=r["embedding"][0],
                 entity={"source_id": "test"}) for r in rows[:5]]
    monkeypatch.setattr("scripts.day6_filters.search_chunks", lambda *args, **kw: hits)
    result = compare(None, query, rows, {"低排名": "5", "通用": "general"},
                     MetadataFilter(direction="转入"))
    assert result["ranks"] == {"低排名": None, "通用": None}
    assert result["excluded"] == ["通用"]
