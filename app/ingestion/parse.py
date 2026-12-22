"""Build a local document snapshot from the current catalog and collection history."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .collect import CATALOG, RAW, read_jsonl
from .extract import Block, extract

PROCESSED = Path("data/processed")


@dataclass
class Document:
    doc_id: str
    source_id: str
    title: str
    url: str
    parent_url: str | None
    topic: str
    publisher: str | None
    scope: str | None
    applicable_grade: int | None
    notice_date: str | None
    checked_at: str
    sha256: str
    kind: str
    blocks: list[Block]
    warnings: list[str]


def current_files(catalog: list[dict], history: list[dict]):
    """A failed refresh supersedes old success. Retired attachments stay out."""
    latest = {(r["source_id"], r["url"], r["kind"]): r for r in history}
    for source in catalog:
        sid = source["id"]
        kind = "pdf" if source["url"].split("?")[0].lower().endswith(".pdf") else "html"
        key = sid, source["url"], kind
        page = latest.get(key, dict(source_id=sid, url=source["url"], kind=kind, status="missing"))
        yield source, page, page
        if page["status"] == "ok":
            for link in page.get("links", []):
                key = sid, link["url"], link["kind"]
                row = latest.get(key, dict(source_id=sid, **link, status="missing"))
                yield source, page, row


def parse_document(source: dict, page: dict, row: dict, raw: Path) -> Document:
    data = (raw / row["file"]).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("校验值不匹配，请重新采集")
    result = extract(data, row["kind"])
    # The URL identifies a document. Keep its byte version separate.
    identity = f'{source["id"]}\n{row["url"]}'
    return Document(
        doc_id=sha256(identity.encode()).hexdigest(),
        source_id=source["id"],
        title=row.get("title") or row.get("label") or source["title_hint"],
        url=row["url"],
        parent_url=row.get("parent_url"),
        topic=source["topic"],
        publisher=source.get("publisher"),
        scope=source.get("scope"),
        applicable_grade=source.get("applicable_grade"),
        notice_date=page.get("published_at"),
        checked_at=row["checked_at"],
        sha256=row["sha256"],
        kind=row["kind"],
        blocks=result.blocks,
        warnings=result.warnings,
    )


def write_jsonl(path: Path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(out.name).replace(path)


def build(catalog: Path = CATALOG, raw: Path = RAW, output: Path = PROCESSED) -> list[dict]:
    reports = []
    documents = []
    files = current_files(read_jsonl(catalog), read_jsonl(raw / "manifest.jsonl"))
    for source, page, row in files:
        report = {key: row[key] for key in ("source_id", "url", "kind")}
        reports.append(report)
        if row["status"] != "ok":
            status = "skipped" if row["status"] == "skipped" else "error"
            report.update(status=status, reason=row.get("reason", "缺少采集记录"))
            continue
        try:
            document = parse_document(source, page, row, raw)
        except Exception as exc:
            # Corrupt files must be visible, without losing unrelated documents.
            report.update(status="error", reason=f"{type(exc).__name__}: {exc}")
            continue
        if document.blocks:
            documents.append(document)
            status = "partial" if document.warnings else "ok"
        elif row.get("links"):
            status = "attachment_only"
        else:
            status = "review"
            document.warnings.append("未提取正文，不进入文档集")
        report.update(
            status=status, blocks=len(document.blocks), warnings=document.warnings,
            doc_id=document.doc_id, sha256=document.sha256,
        )
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "documents.jsonl", (asdict(doc) for doc in documents))
    write_jsonl(output / "parse_report.jsonl", reports)
    return reports


def main() -> int:
    reports = build()
    counts = Counter(row["status"] for row in reports)
    for row in reports:
        if row["status"] == "error":
            print(row["source_id"], row["kind"], row["reason"])
    print(f"生成 {counts['ok'] + counts['partial']} 份文档，详见 {PROCESSED}/parse_report.jsonl")
    print(dict(counts))
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
