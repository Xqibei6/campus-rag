from dataclasses import asdict

import pytest

from app.ingestion.chunk import split_document
from app.ingestion.extract import Block
from evaluation.chunk_check import measure


def make_doc(*blocks):
    return dict(doc_id="a", source_id="sample", sha256="v1", blocks=[asdict(b) for b in blocks])


def test_transfer_deadline_separated_from_direction_by_fixed_cut():
    heading = "五、转入流程"
    doc = make_doc(
        Block("甲" * 486, "intro"),
        Block(heading, "h1", "heading", heading),
        Block("（一）申请转入学院各专业的学生" + "乙" * 100 + "8月24日16:00前", "in", section=heading),
        Block("六、转出流程", "h2", "heading", "六、转出流程"),
        Block("8月24日）12:00前", "out", section="六、转出流程"),
    )
    first, second = split_document(doc, 500, 0, "fixed")
    assert first.text.endswith("申请转")
    assert second.text.startswith("入学院")
    scores = {(method, size, overlap): hits for method, size, overlap, _, hits in measure(doc)}
    assert not scores["fixed", 500, 0]["T01"]
    assert scores["fixed", 500, 50]["T01"]
    assert all(scores["section", 500, 0].values())
    for chunk in split_document(doc, 500, 50, "section"):
        assert len(chunk.sections) <= 1


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "section"])
@pytest.mark.parametrize("size,overlap", [(1, 0), (5, 4), (15, 2), (100, 0)])
def test_offsets_and_full_nonblank_coverage(strategy, size, overlap):
    doc = make_doc(Block("甲乙。丙丁，戊己。", "p1", page=1),
                   Block("二、转入", "p2", "heading", page=2),
                   Block("长" * 24, "p3", page=2))
    text = "\n".join(b["text"] for b in doc["blocks"])
    chunks = split_document(doc, size, overlap, strategy)
    assert chunks == split_document(doc, size, overlap, strategy)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    used = set()
    for c in chunks:
        assert 0 < len(c.text) <= size
        assert c.text == text[c.start:c.end]
        assert c.locators
        assert (1 in c.pages) == ("p1" in c.locators)
        assert (2 in c.pages) == bool({"p2", "p3"} & set(c.locators))
        used.update(range(c.start, c.end))
    assert all(i in used or char.isspace() for i, char in enumerate(text))


def test_invalid_empty_and_version_change():
    assert not split_document(make_doc())
    doc = make_doc(Block("原文", "p"))
    first = split_document(doc)[0]
    assert split_document(dict(doc, sha256="v2"))[0].chunk_id != first.chunk_id
    for size, overlap in [(0, 0), (1, 1), (100, -1)]:
        with pytest.raises(ValueError):
            split_document(doc, size, overlap)
    with pytest.raises(ValueError):
        split_document(doc, strategy="unknown")
    with pytest.raises(ValueError, match="标注"):
        list(measure(doc))
