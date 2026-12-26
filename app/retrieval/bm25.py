"""In-memory BM25 over raw chunk text. Rebuild once per corpus snapshot."""

from collections import Counter, defaultdict
from heapq import nsmallest
from math import isfinite, log1p
import re
import unicodedata

# Keep document numbers, grades, and Latin abbreviations intact in both modes.
PART = re.compile(
    r"[\[〔]\s*(\d{4})\s*[\]〕]\s*(\d+)\s*号"
    r"|\d+级?|[a-z]+|[\u3400-\u9fff]+"
)


def tokenize(text: str, mode: str = "bigram") -> list[str]:
    """Use sliding Chinese pairs without joining text across punctuation."""
    if mode not in ("bigram", "char"):
        raise ValueError("未知切词模式")
    tokens = []
    for match in PART.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match[0]
        if match[1]:
            tokens.append(f"[{match[1]}]{match[2]}号")
        elif "\u3400" <= word[0] <= "\u9fff":
            if mode == "char" or len(word) == 1:
                tokens.extend(word)
            else:
                tokens.extend(word[i:i+2] for i in range(len(word) - 1))
        else:
            tokens.append(word)
    return tokens


class BM25Index:
    def __init__(self, chunks, *, mode="bigram", k1=1.5, b=0.75):
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("需要 k1 > 0 且 0 <= b <= 1")
        self.mode = mode
        self.k1 = k1
        self.b = b
        lengths = {}
        postings = defaultdict(list)
        for chunk in chunks:
            key = chunk["chunk_id"]
            if not isinstance(key, str) or not key or key in lengths:
                raise ValueError("块 ID 为空或重复")
            counts = Counter(tokenize(chunk["text"], mode))
            lengths[key] = counts.total()
            for term, freq in counts.items():
                postings[term].append((key, freq))
        n = len(lengths)
        if not postings:
            raise ValueError("语料中没有可索引的词")
        self.avg_len = sum(lengths.values()) / n
        self.norm = {
            key: k1 * (1 - b + b * length / self.avg_len)
            for key, length in lengths.items()
        }
        self.idf = {
            term: log1p((n - len(entries) + 0.5) / (len(entries) + 0.5))
            for term, entries in postings.items()
        }
        self.postings = dict(postings)

    def search(self, question: str, k: int = 5, *, allowed_ids: set[str] | None = None) -> list[dict]:
        """One vote per distinct query term. No padding with zero-score chunks."""
        if type(k) is not int or k < 1:
            raise ValueError("k 必须为正整数")
        if not question.strip():
            raise ValueError("问题为空")
        scores = defaultdict(float)
        for term in sorted(set(tokenize(question, self.mode))):
            for key, tf in self.postings.get(term, ()):
                if allowed_ids is not None and key not in allowed_ids:
                    continue
                scores[key] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[key])
        ranked = nsmallest(k, scores, key=lambda key: (-scores[key], key))
        return [{"id": key, "score": scores[key]} for key in ranked]
