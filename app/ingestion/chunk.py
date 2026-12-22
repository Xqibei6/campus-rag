"""Split parsed text while retaining offsets, block locators and version identity."""

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from hashlib import sha256

from .collect import read_jsonl
from .parse import PROCESSED, write_jsonl

SEPARATORS = ("\n", "。！？", "；", "，", " ")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_id: str
    sha256: str
    text: str
    start: int
    end: int
    locators: list[str]
    pages: list[int]
    sections: list[str]
    strategy: str
    size: int
    overlap: int


def boundary(text: str, low: int, high: int, separators=SEPARATORS) -> int:
    """Prefer paragraph or sentence endings, then fall back to characters."""
    if not separators:
        return high
    last = max(text.rfind(char, low, high) for char in separators[0])
    if last >= low:
        return last + 1
    return boundary(text, low, high, separators[1:])


def spans(text, start, stop, size, overlap, strategy):
    covered_until = start
    while start < stop:
        end = min(start + size, stop)
        if strategy != "fixed" and end < stop:
            # Keep enough new content to avoid emitting overlap-only fragments.
            low = start + max(size // 2, overlap)
            end = boundary(text, low, end)
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        # Trimming a newline can turn a window into a duplicate of the last one.
        if left < right and right > covered_until:
            yield left, right
            covered_until = right
        if end == stop:
            break
        start = end - overlap


def split_document(doc: dict, size=500, overlap=50, strategy="section") -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("必须满足 0 <= overlap < size")
    if strategy not in {"fixed", "recursive", "section"}:
        raise ValueError("未知切分方式")

    blocks = doc["blocks"]
    text = "\n".join(b["text"] for b in blocks)
    starts = []
    sections = [0]
    offset = 0
    for block in blocks:
        if strategy == "section" and offset and block["kind"] == "heading":
            sections.append(offset)
        starts.append(offset)
        offset += len(block["text"]) + 1
    sections.append(len(text))

    chunks = []
    for first, last in zip(sections, sections[1:]):
        for start, end in spans(text, first, last, size, overlap, strategy):
            # Half-open offsets refer to the normalized text, never to raw file bytes.
            covered = blocks[bisect_right(starts, start) - 1:bisect_left(starts, end)]
            content = text[start:end]
            identity = f"{doc['doc_id']}:{doc['sha256']}:{strategy}:{size}:{overlap}:{start}:{end}:{content}"
            chunks.append(Chunk(
                chunk_id=sha256(identity.encode()).hexdigest(),
                doc_id=doc["doc_id"],
                source_id=doc["source_id"],
                sha256=doc["sha256"],
                text=content,
                start=start,
                end=end,
                locators=[b["locator"] for b in covered],
                pages=sorted({b["page"] for b in covered if b["page"] is not None}),
                sections=list(dict.fromkeys(b["section"] for b in covered if b["section"])),
                strategy=strategy,
                size=size,
                overlap=overlap,
            ))
    return chunks


def main():
    docs = read_jsonl(PROCESSED / "documents.jsonl")
    chunks = [c for doc in docs for c in split_document(doc)]
    write_jsonl(PROCESSED / "chunks.jsonl", (asdict(c) for c in chunks))
    print(f"{len(docs)} 份文档，{len(chunks)} 个文本块")


if __name__ == "__main__":
    main()
