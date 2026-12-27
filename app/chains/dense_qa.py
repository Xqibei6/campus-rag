"""Dense-only baseline. Keep ranked candidates and the rendered input for inspection."""

import json

from langchain_core.runnables import RunnableLambda

from app.llm.ollama import ask
from app.retrieval.search import search_chunks

K = 5


def render(question: str, hits: list[dict], *, allowed=None) -> str:
    """Expose evidence with stable, one-based numbers in retrieval order."""
    blocks = []
    for i, hit in enumerate(hits, 1):
        if allowed is not None and i not in allowed:
            continue
        entity = hit["entity"]
        citation = entity["citation"]
        fields = {"标题": citation["title"], "适用年级": entity["applicable_grade"],
                  "章节": citation["sections"], "原文": entity["text"]}
        blocks.append(f"[{i}] " + json.dumps(fields, ensure_ascii=False))
    return "学生问题\n" + question + "\n\n检索资料\n" + "\n".join(blocks)


def build_chain(encoder, milvus, ollama, system: str | None):
    if system is not None and not system.strip():
        raise ValueError("需要提供第一版提示词")

    def retrieve(question: str):
        if not question.strip():
            raise ValueError("问题为空")
        vector = encoder.encode([question])[0]
        hits = search_chunks(milvus, vector, K)
        return {"question": question, "hits": hits, "input": render(question, hits)}

    def generate(item: dict):
        response = ask(ollama, item["input"], system=system)
        return {**item, "system": system, "response": response}

    return RunnableLambda(retrieve) | RunnableLambda(generate)
