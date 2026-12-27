"""One immutable Day 5 snapshot and one pair of encoders per API process."""

import re

import httpx
import numpy as np

from app.chains.evidence import assess
from app.chains.transfer_qa import build_transfer_chain
from app.ingestion.import_snapshot import load_rows
from app.llm.ollama import URL
from app.retrieval.bm25 import BM25Index
from app.retrieval.embedding import DenseEncoder
from app.retrieval.hybrid import fuse
from app.retrieval.rerank import CrossEncoder, rerank
from app.retrieval.transfer import extract_transfer_scope, select_transfer_hits


def is_transfer(question):
    return bool(re.search(r"转专业|转入|转出|转到|转进|转回|交表|转系", question))


class CampusService:
    def __init__(self, rows, encoder, scorer, client):
        self.encoder = encoder
        self.scorer = scorer
        self.client = client
        self.matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        self.rows = {r["chunk_id"]: {k: v for k, v in r.items() if k != "embedding"}
                     for r in rows}
        self.keys = list(self.rows)
        self.lexical = BM25Index(self.rows.values())
        self.chain = build_transfer_chain(self.retrieve, self.generate)

    def retrieve(self, question):
        scope = extract_transfer_scope(question) if is_transfer(question) else None
        allowed = ({k for k, row in self.rows.items() if scope.matches(row)}
                   if scope else None)
        scores = self.matrix @ self.encoder.encode([question])[0]
        order = np.argsort(-scores, kind="stable")
        dense = [{"id": self.keys[i], "distance": float(scores[i])}
                 for i in order if allowed is None or self.keys[i] in allowed][:20]
        sparse = self.lexical.search(question, 20, allowed_ids=allowed)
        result = rerank(question, fuse(dense, sparse), self.rows, self.scorer, candidate_k=12)
        hits = (select_transfer_hits(result["candidates"], self.rows, scope)["hits"]
                if scope else result["hits"])
        return [{"id": h["id"], "entity": self.rows[h["id"]]} for h in hits]

    def generate(self, question, hits):
        if not hits:
            return {"action": "insufficient", "answer": "未检索到相关资料。", "citations": []}
        return assess(question, hits, self.client, transfer_only=is_transfer(question))

    def ask(self, question):
        return self.chain.invoke(question)

    def close(self):
        self.client.close()


def load_service():
    rows = load_rows()
    encoder = DenseEncoder(device="cpu")
    scorer = CrossEncoder()
    client = httpx.Client(base_url=URL, timeout=45, trust_env=False)
    return CampusService(rows, encoder, scorer, client)
