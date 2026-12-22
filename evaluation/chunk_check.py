"""Measure evidence co-location for the two directional deadline questions."""

from app.ingestion.chunk import split_document
from app.ingestion.collect import read_jsonl
from app.ingestion.parse import PROCESSED

CASES = {
    "T01": ("五、转入流程", "8月24日16:00前"),
    "T02": ("六、转出流程", "8月24日）12:00前"),
}


def measure(doc):
    text = "\n".join(b["text"] for b in doc["blocks"])
    for case, phrases in CASES.items():
        if any(text.count(p) != 1 for p in phrases):
            raise ValueError(f"{case} 原件已变动或解析丢失证据，请先核对标注")
    for strategy in ("fixed", "recursive", "section"):
        for size in (200, 500, 1000):
            for overlap in (0, 50):
                chunks = split_document(doc, size, overlap, strategy)
                hits = {
                    key: any(all(s in c.text for s in phrases) for c in chunks)
                    for key, phrases in CASES.items()
                }
                yield strategy, size, overlap, len(chunks), hits


if __name__ == "__main__":
    documents = read_jsonl(PROCESSED / "documents.jsonl")
    target = next(d for d in documents if d["source_id"] == "cs-transfer-2025" and d["kind"] == "html")
    print("method size overlap chunks T01 T02")
    for method, size, overlap, count, hits in measure(target):
        print(method, size, overlap, count, int(hits["T01"]), int(hits["T02"]))
