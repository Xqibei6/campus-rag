"""Prepare one query and three real chunks. Leave ranking to the learner."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from app.ingestion.collect import read_jsonl
from app.retrieval.embedding import DenseEncoder, REVISION

DATA = Path("data/processed")
EXAMPLES = (
    ("转出", "cs-transfer-2025", "8月24日）12:00前"),
    ("请假", "student-leave", "病假必须上传"),
    ("转入", "cs-transfer-2025", "8月24日16:00前"),
)


def select_chunks(chunks):
    selected = []
    for label, source, phrase in EXAMPLES:
        matches = [c for c in chunks if c["source_id"] == source and phrase in c["text"]]
        if len(matches) != 1:
            raise ValueError(f"{label} 匹配到 {len(matches)} 块，请复核切分版本")
        selected.append(matches[0])
    return selected


def main():
    chunks = select_chunks(read_jsonl(DATA / "chunks.jsonl"))
    cases = read_jsonl(Path("evaluation/datasets/sdufe_rag_seed.jsonl"))
    query = next(q["question"] for q in cases if q["id"] == "T01")
    texts = [c["text"] for c in chunks]
    encoder = DenseEncoder()
    query_vector = encoder.encode([query])
    encoder.encode(texts)  # Warm up before timing batches of the same shape.
    gpu = encoder.device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(3):
        start = perf_counter()
        vectors = encoder.encode(texts)
        if gpu:
            torch.cuda.synchronize()
        timings.append(round((perf_counter() - start) * 1000, 2))
    np.savez(
        DATA / "day5_sample.npz",
        query=query_vector, vectors=vectors, labels=[e[0] for e in EXAMPLES],
        chunk_ids=[c["chunk_id"] for c in chunks],
    )
    report = {
        "model": "BAAI/bge-m3", "revision": REVISION, "query_id": "T01",
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "dtype": str(vectors.dtype), "query_shape": list(query_vector.shape),
        "chunks_shape": list(vectors.shape), "chunk_ids": [c["chunk_id"] for c in chunks],
        "labels": [e[0] for e in EXAMPLES],
        "norms": np.linalg.norm(np.vstack([query_vector, vectors]), axis=1).tolist(),
        "batch_ms": timings,
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if gpu else None,
    }
    log = json.dumps(report, indent=2, ensure_ascii=False)
    (DATA / "day5_sample.json").write_text(log + "\n", encoding="utf-8")
    print(log)


if __name__ == "__main__":
    main()
