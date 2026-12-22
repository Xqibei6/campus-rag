"""Day 5：自己实现相似度计算和排序。只改 top_k，样本来自本地文件。"""

from pathlib import Path

import numpy as np


def top_k(query: np.ndarray, vectors: np.ndarray, k: int) -> list[int]:
    """输入已经归一化。query 形状 (D,)，vectors 形状 (N, D)。

    按余弦相似度从高到低，返回最相关的 k 个行号，从 0 开始。
    """
    scores = vectors @ query                   # 形状 (N,)
    ranking = np.argsort(scores)[::-1][:k]    # 降序后取前 k 个下标
    return ranking.tolist()                    # 返回 Python list


def check():
    query = np.array([1.0, 0.0])
    vectors = np.array([[0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
    for k, expected in [(1, [2]), (2, [2, 0]), (3, [2, 0, 1])]:
        actual = top_k(query, vectors, k)
        if not isinstance(actual, list) or actual != expected:
            print(f"k={k}，预期行号 {expected}，实际 {actual}")
            return False
    print("三个二维测试通过")
    return True


def show_results():
    with np.load(Path("data/processed/day5_sample.npz"), allow_pickle=False) as sample:
        query = sample["query"][0]
        vectors = sample["vectors"]
        ranking = top_k(query, vectors, len(vectors))
        if sorted(ranking) != list(range(len(vectors))):
            raise ValueError("每条证据的行号应该恰好出现一次")
        for rank, i in enumerate(ranking, 1):
            print(f"第 {rank} 名  {sample['labels'][i]}  {sample['chunk_ids'][i][:12]}")


if __name__ == "__main__":
    try:
        if not check():
            raise SystemExit(1)
        show_results()
    except NotImplementedError:
        print("待独立实现 top_k")
        raise SystemExit(1)
