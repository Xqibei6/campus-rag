"""Download the curated public sources. Run from the project root."""

import argparse
import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import httpx

from .notices import check_attachment, inspect_notice

CATALOG = Path("data/sources.jsonl")
RAW = Path("data/raw")
HOSTS = {f"{name}.sdufe.edu.cn" for name in ("cs", "jwc", "student", "www")}
MAX_BYTES = 20 * 1024 * 1024


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def download(client: httpx.Client, url: str, parent_url: str | None = None) -> bytes:
    target = httpx.URL(url)
    if target.scheme != "https" or target.host not in HOSTS or target.port or target.userinfo:
        raise ValueError("仅采集清单中的学校公开站点")
    headers = {}
    if parent_url and httpx.URL(parent_url).host == target.host:
        headers["Referer"] = parent_url
    for attempt in range(3):
        time.sleep(2**attempt)
        try:
            with client.stream("GET", target, headers=headers, follow_redirects=False) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > MAX_BYTES:
                        raise ValueError(f"文件超过限制 {MAX_BYTES} 字节")
                    data.extend(chunk)
                return bytes(data)
        except httpx.HTTPStatusError as exc:
            if attempt == 2 or exc.response.status_code not in {500, 502, 503, 504}:
                raise
        except httpx.TransportError:
            if attempt == 2:
                raise


class Collector:
    def __init__(self, client: httpx.Client, root: Path, refresh: bool = False):
        self.client = client
        self.root = root
        self.refresh = refresh
        self.manifest = root / "manifest.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)
        history = read_jsonl(self.manifest) if self.manifest.exists() else []
        self.cache = {(row["source_id"], row["url"], row["kind"]): row for row in history}

    def cached_bytes(self, previous: dict | None) -> bytes | None:
        if self.refresh or not previous or previous["status"] != "ok":
            return None
        path = self.root / previous["file"]
        if path.is_file():
            data = path.read_bytes()
            if sha256(data).hexdigest() == previous["sha256"]:
                return data
        return None

    def fetch(self, source_id: str, url: str, kind: str, **metadata) -> dict:
        key = (source_id, url, kind)
        previous = self.cache.get(key)
        row = dict(source_id=source_id, url=url, kind=kind, **metadata)
        row["checked_at"] = datetime.now(timezone.utc).isoformat()
        if kind not in {"html", "pdf", "docx"}:
            if previous and previous["status"] == "skipped" and not self.refresh:
                return previous
            row.update(status="skipped", reason="暂不支持该附件格式")
        else:
            try:
                data = self.cached_bytes(previous)
                if data is None:
                    data = download(self.client, url, metadata.get("parent_url"))
                else:
                    # Recompute metadata locally without changing the acquisition time.
                    row["checked_at"] = previous["checked_at"]
                if kind == "html":
                    row.update(inspect_notice(data, url))
                else:
                    check_attachment(data, kind)
                digest = sha256(data).hexdigest()
                path = self.root / f"{digest}.{kind}"
                row.update(status="ok", file=path.name, sha256=digest, size=len(data))
                if row == previous:
                    print("cached", source_id, kind, path)
                    return row
                if not path.exists() or sha256(path.read_bytes()).hexdigest() != digest:
                    path.write_bytes(data)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
                row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                if isinstance(exc, httpx.HTTPStatusError):
                    row["http_status"] = exc.response.status_code
        with self.manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.cache[key] = row
        print(row["status"], source_id, kind, row.get("reason") or self.root / row["file"])
        return row

    def collect(self, source: dict) -> list[dict]:
        url = source["url"]
        kind = "pdf" if httpx.URL(url).path.lower().endswith(".pdf") else "html"
        page = self.fetch(source["id"], url, kind)
        rows = [page]
        for link in page.get("links", []):
            rows.append(self.fetch(source["id"], **link, parent_url=url))
        return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", action="append", help="只采集指定来源，可重复使用")
    parser.add_argument("--refresh", action="store_true", help="重新请求已有样本")
    args = parser.parse_args()
    sources = read_jsonl(CATALOG)
    ids = {source["id"] for source in sources}
    if len(ids) != len(sources) or len({s["url"] for s in sources}) != len(sources):
        parser.error("来源 ID 或 URL 重复")
    if args.id and set(args.id) - ids:
        parser.error(f"未知来源 {set(args.id) - ids}")

    rows = []
    with httpx.Client(timeout=15, headers={"User-Agent": "CampusRAG/0.1 (student project)"}) as client:
        collector = Collector(client, RAW, args.refresh)
        for source in sources:
            if not args.id or source["id"] in args.id:
                rows.extend(collector.collect(source))
    counts = {key: sum(r["status"] == key for r in rows) for key in ("ok", "error", "skipped")}
    print(counts)
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
