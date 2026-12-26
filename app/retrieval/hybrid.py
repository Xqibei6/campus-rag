"""Parallel retrieval with a trace of every candidate before truncation."""

from langchain_core.runnables import RunnableLambda, RunnableParallel

from app.retrieval.rrf import rrf_scores


def _unique(hits, field):
    """Keep the first occurrence, compact ranks and retain original positions."""
    result = {}
    for position, hit in enumerate(hits, 1):
        key = hit["id"]
        if not isinstance(key, str) or not key.strip():
            raise ValueError("chunk_id 不能为空")
        if key not in result:
            result[key] = {"rank": len(result) + 1, "position": position, "score": hit[field]}
    return result


def fuse(dense, bm25, *, c=60):
    """Use chunk IDs, never document IDs. Break equal RRF scores by chunk ID."""
    d = _unique(dense, "distance")
    b = _unique(bm25, "score")
    scores = rrf_scores([list(d), list(b)], c)
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [
        {"id": key, "rank": rank, "score": scores[key], "dense": d.get(key), "bm25": b.get(key)}
        for rank, key in enumerate(ordered, 1)
    ]


def build_hybrid(dense_search, bm25_search, *, limit=20, top_k=5, c=60):
    """Each branch accepts (question, limit). Propagate failures, allow empty lists."""
    if any(type(n) is not int or n < 1 for n in (limit, top_k)):
        raise ValueError("limit 和 top_k 必须为正整数")
    if type(c) is not int or c < 0:
        raise ValueError("c 必须为非负整数")

    def merge(branches):
        candidates = fuse(**branches, c=c)
        return {"candidates": candidates, "hits": candidates[:top_k]}

    return RunnableParallel(
        dense=lambda question: dense_search(question, limit),
        bm25=lambda question: bm25_search(question, limit),
    ) | RunnableLambda(merge)
