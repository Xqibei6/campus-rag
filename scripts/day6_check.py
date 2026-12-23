"""Opt-in live regression with disposable collections and the saved Day 5 vectors."""

from pathlib import Path
import json
from uuid import uuid4

from pymilvus import MilvusClient

from app.ingestion.import_snapshot import (
    active_collection, load_rows, matches, publish, row_count, write_batches,
)
from app.retrieval.milvus_store import URI, TIMEOUT, ensure_collection


class InterruptedWriter:
    """Send a real first batch, then fail before sending the next batch."""

    def __init__(self, client):
        self.client = client
        self.target = None

    def __getattr__(self, name):
        return getattr(self.client, name)

    def upsert(self, collection_name, data, timeout):
        if self.target is not None:
            raise InterruptedError("模拟第二批写入中断")
        self.target = collection_name
        return self.client.upsert(collection_name=collection_name, data=data, timeout=timeout)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def exercise(client, prefix):
    rows = load_rows()
    alias = prefix + "_live"
    first = prefix + "_v1"
    options = dict(alias=alias, initial=first, batch_size=4)
    ten = [r for r in rows if r["source_id"] == "cs-transfer-2025"
           and r["citation"]["parent_url"] is None]
    extra = [r for r in rows if r["source_id"] == "student-leave"]
    check(len(ten) == 10 and len(extra) == 3, "测试资料已变化，请复核样例")
    seven = ten[:7]  # Keep seven IDs unchanged to isolate stale rows.
    stats = {}

    naive = prefix + "_upsert"
    check(ensure_collection(client, naive), "测试集合已存在")
    write_batches(client, naive, ten, 4)
    write_batches(client, naive, ten, 4)
    stats["repeat_upsert"] = row_count(client, naive)
    client.upsert(collection_name=naive, data=seven, timeout=TIMEOUT)
    stats["upsert_only_after_shrink"] = row_count(client, naive)
    check(matches(client, naive, ten), "单纯 upsert 的对照结果不符合预期")

    publish(client, ten, **options)
    second = publish(client, ten, **options)
    check(second["written"] == 0 and matches(client, alias, ten), "重复发布结果异常")
    faulty = InterruptedWriter(client)
    try:
        publish(faulty, seven, **options)
    except InterruptedError:
        stats["staged_before_failure"] = row_count(client, faulty.target)
        stats["visible_after_failure"] = row_count(client, alias)
        check(stats["staged_before_failure"] == 4 and matches(client, alias, ten),
              "中断影响当前版本")
    else:
        raise RuntimeError("没有触发预期的中断")

    publish(client, seven, **options)
    stats["visible_after_shrink"] = row_count(client, alias)
    check(matches(client, alias, seven) and matches(client, first, ten), "切换或旧版本保留失败")
    publish(client, seven + extra, **options)
    stats["after_add"] = row_count(client, alias)
    check(matches(client, alias, seven + extra), "添加第二份文档失败")
    publish(client, seven, **options)
    stats["after_remove"] = row_count(client, alias)
    check(matches(client, alias, seven), "撤下第二份文档失败")
    return stats


def main():
    prefix = "day6_check_" + uuid4().hex
    client = MilvusClient(uri=URI, timeout=8)
    try:
        result = exercise(client, prefix)
        print(json.dumps(result, indent=2))
        Path("logs").mkdir(exist_ok=True)
        Path("logs/day6-check.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        try:
            alias = prefix + "_live"
            if active_collection(client, alias):
                client.drop_alias(alias, timeout=TIMEOUT)
            for name in client.list_collections(timeout=TIMEOUT):
                if name.startswith(prefix + "_"):
                    client.drop_collection(name, timeout=TIMEOUT)
        finally:
            client.close()


if __name__ == "__main__":
    main()
