"""Day 5 dense-only baseline. Rank raw chunk text with the learner's NumPy search."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from app.ingestion.collect import read_jsonl
from app.retrieval.embedding import DenseEncoder, REVISION
from practice.day5 import top_k

DATA = Path("data/processed")
SETS = Path("evaluation/datasets")
SEEDS = [SETS / "sdufe_rag_seed.jsonl", SETS / "sdufe_campus_seed.jsonl"]
BATCH = 8


def rank(query, vectors, chunks, docs, k=5):
    if vectors.ndim != 2 or len(vectors) != len(chunks) or query.shape != (vectors.shape[1],):
        raise ValueError("问题、向量和文本块的形状不匹配")
    if not 1 <= k <= len(chunks):
        raise ValueError("k 超出候选范围")
    hits = []
    for position, i in enumerate(top_k(query, vectors, k), 1):
        chunk = chunks[i]
        doc = docs[chunk["doc_id"]]
        hits.append({
            "rank": position, "row": i, "score": float(vectors[i] @ query),
            "chunk_id": chunk["chunk_id"], "doc_id": doc["doc_id"],
            "source_id": chunk["source_id"], "url": doc["url"],
            "title": doc["title"], "applicable_grade": doc["applicable_grade"],
            "sections": chunk["sections"], "locators": chunk["locators"],
            "text": chunk["text"],
        })
    return hits


def main():
    chunks = read_jsonl(DATA / "chunks.jsonl")
    docs = {d["doc_id"]: d for d in read_jsonl(DATA / "documents.jsonl")}
    cases = [c for path in SEEDS for c in read_jsonl(path) if c["expected_action"] == "answer"]
    ids = [c["chunk_id"] for c in chunks]
    qids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids) or len(set(qids)) != len(qids):
        raise ValueError("块或问题 ID 重复")
    paths = [DATA / "chunks.jsonl", DATA / "documents.jsonl", *SEEDS,
             Path(__file__), Path("practice/day5.py"), Path("app/retrieval/embedding.py")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    encoder = DenseEncoder()
    queries = encoder.encode([c["question"] for c in cases], batch_size=BATCH)
    gpu = encoder.device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    print(f"Encoding {len(chunks)} chunks on {encoder.device}", flush=True)
    start = perf_counter()
    vectors = encoder.encode([c["text"] for c in chunks], batch_size=BATCH)
    if gpu:
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    results = []
    for case, q in zip(cases, queries, strict=True):
        hits = rank(q, vectors, chunks, docs)
        results.append({"id": case["id"], "question": case["question"], "hits": hits})
        print(case["id"], [(h["row"], round(h["score"], 4)) for h in hits])
    report = {
        "model": "BAAI/bge-m3", "revision": REVISION, "sha256": hashes,
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "batch_size": BATCH, "dtype": str(vectors.dtype), "torch": str(torch.__version__),
        "numpy": np.__version__, "vector_shape": list(vectors.shape),
        "query_shape": list(queries.shape), "chunk_encoding_seconds": round(seconds, 3),
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if gpu else None,
        "mode": "dense only, chunk text, normalized dot product, answer dev queries", "k": 5,
    }
    out = DATA / "day5_dense"
    out.mkdir(exist_ok=True)
    np.savez(out / "vectors.npz", vectors=vectors, chunk_ids=ids, queries=queries, query_ids=qids)
    for key, obj in [("report", report), ("top5", results)]:
        (out / f"{key}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
