"""One immutable Day 5 snapshot and one pair of encoders per API process."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import logging
import os
import re
from threading import Lock
from time import monotonic, perf_counter

import numpy as np
from pymilvus import MilvusClient

from app.chains.evidence import assess, split_questions
from app.chains.transfer_facts import cover_fields, paired_fields
from app.chains.transfer_qa import build_transfer_chain
from app.ingestion.import_snapshot import load_rows, matches
from app.llm.backend import generation_client
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder
from app.retrieval.hybrid import fuse
from app.retrieval.milvus_store import LIVE, TIMEOUT, URI
from app.retrieval.search import MetadataFilter, search_chunks
from app.retrieval.rerank import CrossEncoder, rerank
from app.retrieval.transfer import extract_transfer_scope, select_transfer_hits


inference_deadline = ContextVar("inference_deadline", default=None)


@contextmanager
def stage(lock):
    """Do not start another expensive stage after the request budget expires."""
    deadline = inference_deadline.get()
    if deadline is None:
        with lock:
            yield
        return
    if not lock.acquire(timeout=max(0, deadline - monotonic())):
        raise TimeoutError
    try:
        if monotonic() >= deadline:
            raise TimeoutError
        yield
    finally:
        lock.release()


def is_transfer(question):
    return bool(re.search(r"转专业|转入|转出|转到|转进|转回|交表|转系", question))


class CampusService:
    # Only offline comparisons disable clause selection and extractive answers.
    paired_evidence = True

    def transfer_query(self, question):
        return is_transfer(question) or bool(
            self.paired_evidence and paired_fields(question, split_questions(question))
        )

    def __init__(self, rows, encoder, scorer, client, *, milvus=None):
        self.embedding_slot = Lock()
        self.rerank_slot = Lock()
        self.generation_slot = Lock()
        self.encoder = encoder
        self.scorer = scorer
        self.client = client
        self.milvus = milvus
        if milvus is None:
            self.matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        self.rows = {r["chunk_id"]: {k: v for k, v in r.items() if k != "embedding"}
                     for r in rows}
        self.keys = list(self.rows)
        self.lexical = BM25Index(self.rows.values())
        self.chain = build_transfer_chain(self.retrieve, self.generate)

    def dense_search(self, question, scope, allowed):
        with stage(self.embedding_slot):
            vector = self.encoder.encode([question])[0]
        if self.milvus is not None:
            hits = search_chunks(self.milvus, vector, 20, filters=scope or MetadataFilter())
            if any(h["id"] not in self.rows for h in hits):
                raise RuntimeError("Milvus 与本地快照不一致，请重启核验")
            logging.getLogger(__name__).info("Milvus %s returned %d hits", LIVE, len(hits))
            return hits
        scores = self.matrix @ vector
        order = np.argsort(-scores, kind="stable")
        return [{"id": self.keys[i], "distance": float(scores[i])}
                for i in order if allowed is None or self.keys[i] in allowed][:20]

    def retrieve(self, question, *, strategy="hybrid", stages=None):
        def record(name, start, hits):
            if stages is not None:
                stages.append({"name": name, "ms": (perf_counter() - start) * 1000,
                               "ids": [h["id"] for h in hits]})

        if strategy not in ("dense", "hybrid"):
            raise ValueError("未知的检索策略")
        start = perf_counter()
        scope = extract_transfer_scope(question) if self.transfer_query(question) else None
        allowed = ({k for k, row in self.rows.items() if scope.matches(row)}
                   if scope else None)
        dense = self.dense_search(question, scope, allowed)
        record("dense", start, dense)
        if strategy == "dense":
            hits = dense[:5]
        else:
            start = perf_counter()
            sparse = self.lexical.search(question, 20, allowed_ids=allowed)
            record("bm25", start, sparse)
            start = perf_counter()
            pool = fuse(dense, sparse)
            record("rrf", start, pool)
            start = perf_counter()
            with stage(self.rerank_slot):
                result = rerank(question, pool, self.rows, self.scorer, candidate_k=12)
            record("rerank", start, result["candidates"])
            hits = result["hits"]
            if scope:
                start = perf_counter()
                fields = paired_fields(question, split_questions(question)) if self.paired_evidence else ()
                ranked = select_transfer_hits(result["candidates"], self.rows, scope,
                                              top_k=12 if fields else 5)["hits"]
                hits = cover_fields(ranked, self.rows, fields, scope.grades[0]) if fields else ranked
                record("scope", start, hits)
        return [{"id": h["id"], "entity": self.rows[h["id"]]} for h in hits]

    def generate(self, question, hits):
        if not hits:
            return {"action": "insufficient", "answer": "未检索到相关资料。", "citations": []}
        with stage(self.generation_slot):
            return assess(question, hits, self.client, transfer_only=self.transfer_query(question),
                          paired_evidence=self.paired_evidence)

    def ask(self, question):
        return self.chain.invoke(question)

    def inspect_answer(self, question, strategy):
        """Keep each ranking with its own answer, without a second retrieval."""
        stages = []
        start = perf_counter()
        hits = self.retrieve(question, strategy=strategy, stages=stages)
        retrieved = perf_counter()
        result = build_transfer_chain(lambda _: hits, self.generate).invoke(question)
        end = perf_counter()
        return {
            "result": result, "strategy": strategy, "stages": stages,
            "backend": "milvus" if self.milvus is not None else "snapshot",
            "qa_ms": (end - retrieved) * 1000, "total_ms": (end - start) * 1000,
        }

    def close(self):
        try:
            self.client.close()
        finally:
            if self.milvus is not None:
                self.milvus.close()


def load_service():
    backend = os.environ.get("CAMPUS_DENSE_BACKEND", "snapshot")
    if backend not in ("snapshot", "milvus"):
        raise ValueError("CAMPUS_DENSE_BACKEND 仅支持 snapshot 或 milvus")
    rows = load_rows()
    with ExitStack() as cleanup:
        client = generation_client()
        cleanup.callback(client.close)
        milvus = None
        if backend == "milvus":
            milvus = MilvusClient(uri=URI, timeout=TIMEOUT)
            cleanup.callback(milvus.close)
            if not matches(milvus, LIVE, rows):
                raise RuntimeError("Milvus 与本地快照不一致，拒绝混用")
        encoder = DenseEncoder(device="cpu")
        scorer = CrossEncoder()
        service = CampusService(rows, encoder, scorer, client, milvus=milvus)
        cleanup.pop_all()
        return service
