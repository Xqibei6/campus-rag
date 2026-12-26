"""Cross-encoder scoring over a bounded prefix of a frozen fusion ranking."""

from math import isfinite
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("models/bge-reranker-v2-m3")
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"


class CrossEncoder:
    def __init__(self, model_dir=MODEL_DIR, *, device=None, batch_size=4):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须是正整数")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()

    @torch.inference_mode()
    def score(self, question: str, texts: list[str]) -> list[float]:
        """Uncalibrated logits. Never silently drop the end of an evidence span."""
        if not question.strip() or any(not t.strip() for t in texts):
            raise ValueError("问题与候选正文不能为空")
        scores = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            tokens = self.tokenizer([question] * len(batch), batch, padding=True,
                                    truncation=False, return_tensors="pt")
            if tokens.input_ids.shape[1] > 8192:
                raise ValueError("问题与候选合计超过模型输入长度")
            logits = self.model(**tokens.to(self.device)).logits
            if logits.shape != (len(batch), 1):
                raise ValueError("每对文本应返回一个分数")
            scores.extend(logits[:, 0].float().cpu().tolist())
        return scores


def rerank(question, candidates, chunks, scorer, *, candidate_k, top_k=5):
    """Preserve ID, RRF rank, and RRF score. Break logit ties in RRF order."""
    if any(type(n) is not int or n <= 0 for n in (candidate_k, top_k)) or candidate_k < top_k:
        raise ValueError("需要正整数且 candidate_k >= top_k")
    if not question.strip():
        raise ValueError("问题不能为空")
    pool = candidates[:candidate_k]
    ids = [hit["id"] for hit in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("送入精排的候选 ID 重复")
    texts = [chunks[key]["text"] for key in ids]
    scores = scorer.score(question, texts) if pool else []
    if len(scores) != len(pool) or not all(isfinite(s) for s in scores):
        raise ValueError("精排分数数量不匹配或存在非有限值")
    ranked = [dict(hit, rerank_score=float(s)) for hit, s in zip(pool, scores, strict=True)]
    ranked.sort(key=lambda hit: -hit["rerank_score"])
    for i, hit in enumerate(ranked, 1):
        hit["rerank_rank"] = i
    return {"candidates": ranked, "hits": ranked[:top_k]}
