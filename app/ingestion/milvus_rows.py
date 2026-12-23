"""Map a verified Day 5 chunk and its aligned embedding to a Milvus entity."""

from hashlib import sha256

import numpy as np

from app.retrieval.embedding import DIMENSION


def transfer_direction(topic: str, sections: list[str]) -> str | None:
    """Only explicitly labelled transfer sections establish a direction."""
    if topic != "转专业" or len(sections) != 1:
        return None
    heading = sections[0].split("、", 1)[-1].strip()
    return {"转入流程": "转入", "转出流程": "转出"}.get(heading)


def chunk_row(chunk: dict, doc: dict, vector: np.ndarray, *, revision: str) -> dict:
    """The caller checks snapshot hashes and joins vector rows by chunk_id."""
    for key in ("doc_id", "source_id", "sha256"):
        if chunk[key] != doc[key]:
            raise ValueError(f"文本块与文档的 {key} 不匹配")
    if not revision.strip():
        raise ValueError("缺少向量模型版本")
    text = chunk["text"]
    if not text.strip():
        raise ValueError("文本块为空")
    if vector.shape != (DIMENSION,) or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
        raise ValueError(f"需要 {DIMENSION} 维归一化向量")

    return {
        "chunk_id": chunk["chunk_id"],
        "doc_id": doc["doc_id"],
        "source_id": doc["source_id"],
        "document_sha256": doc["sha256"],
        "text": text,
        "topic": doc["topic"],
        "publisher": doc["publisher"],
        "applicable_grade": doc["applicable_grade"],
        "direction": transfer_direction(doc["topic"], chunk["sections"]),
        "citation": {
            "title": doc["title"], "url": doc["url"], "parent_url": doc["parent_url"],
            "notice_date": doc["notice_date"], "scope": doc["scope"],
            "sections": chunk["sections"], "pages": chunk["pages"],
            "locators": chunk["locators"], "start": chunk["start"], "end": chunk["end"],
        },
        "embedding_input_sha256": sha256(text.encode("utf-8")).hexdigest(),
        "embedding_revision": revision,
        "embedding": vector.tolist(),
    }
