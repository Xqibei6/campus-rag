from hashlib import sha256

import pytest

from app.chains.dense_qa import K, render
from scripts.day7_replay import validate


@pytest.fixture
def baseline():
    hits = [{"id": str(i), "entity": {"citation": {"title": "通知", "sections": []},
             "text": f"第{i}段", "applicable_grade": 2025}} for i in range(K)]
    version = {"model": {"digest": "abc"}, "ollama": "test", "options": {"seed": 42}}
    row = dict(version, id="T01", question="问题", hits=hits, k=K, system="V1",
               collection="baseline", embedding_revision="same",
               prompt_sha256=sha256(b"V1").hexdigest(), input=render("问题", hits))
    return row, version


def test_same_evidence_and_settings(baseline):
    row, version = baseline
    validate([row], version)


@pytest.mark.parametrize("field,value", [
    ("model", {"digest": "other"}), ("options", {"seed": 1}),
    ("ollama", "changed"), ("system", "V3"), ("k", 10), ("input", "其他输入"),
])
def test_changed_baseline_rejected(baseline, field, value):
    row, version = baseline
    with pytest.raises(ValueError):
        validate([{**row, field: value}], version)


def test_reordered_evidence_rejected(baseline):
    row, version = baseline
    with pytest.raises(ValueError, match="原文"):
        validate([dict(row, hits=row["hits"][::-1])], version)


def test_empty_or_repeated_baseline_rejected(baseline):
    row, version = baseline
    for records in ([], [row, row]):
        with pytest.raises(ValueError, match="题号"):
            validate(records, version)


@pytest.mark.parametrize("field", ["embedding_revision", "collection"])
def test_mixed_or_missing_snapshot_rejected(baseline, field):
    row, version = baseline
    for value in ["other", None]:
        with pytest.raises(ValueError, match=field):
            validate([row, {**row, "id": "T02", field: value}], version)
