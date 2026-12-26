"""Reciprocal rank fusion for ranked chunk IDs."""


def rrf_scores(rankings: list[list[str]], c: int = 60) -> dict[str, float]:
    """返回每个 chunk_id 的 RRF 总分，暂不排序或截断。

    每个内层列表是一路从第 1 名开始的排名，单路内部已去重。
    同一块可以出现在多路，空榜合法。c 是非负整数。
    """
    if c < 0:
        raise ValueError("c 必须为非负数")

    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    return scores
