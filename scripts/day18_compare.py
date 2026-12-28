"""Replay one public evidence chunk without rerunning retrieval or changing the API."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from app.chains.evidence import assess
from app.ingestion.import_snapshot import load_rows
from app.llm.backend import VLLMClient, generation_client
from app.llm.ollama import MODEL
from app.retrieval.transfer import extract_transfer_scope

QUESTION = "山财2025级转专业能填几个志愿？"
CHUNK = "bd17d37a593adbc7b202c245d0958b2c8bf0d6deb99aee7d29686af105c64d89"


def fixed_hits():
    for row in load_rows():
        if row["chunk_id"] == CHUNK:
            if (row.get("topic") != "转专业" or not row.get("citation")
                    or not extract_transfer_scope(QUESTION).matches(row)):
                raise RuntimeError("固定证据元数据缺失或适用范围错误")
            return [{"id": CHUNK, "entity": row}]
    raise RuntimeError("未找到固定证据，请检查快照版本")


def check_vllm(client):
    """Reject an unprotected endpoint before sending a key or evidence."""
    probe = client.build_request("GET", "/v1/models")
    del probe.headers["authorization"]
    if client.send(probe).status_code != 401:
        raise RuntimeError("无密钥请求未返回 401，请检查隧道和服务鉴权")
    payload = client.get("/v1/models").raise_for_status().json()
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list) or not any(
        isinstance(item, dict) and item.get("id") == client.model for item in models
    ):
        raise RuntimeError("服务未列出预期模型，请核对 CAMPUS_VLLM_MODEL")


def passed_case(result, evidence):
    """Conservative check for this one fixture, not a general answer judge."""
    if result["action"] != "answer" or result["citations"] != [1]:
        return False
    answer = re.sub(r"\s+|\[1\]", "", result["answer"]).rstrip("。.!！")
    number = r"(?:2|二|两)"
    return bool(
        "二个志愿专业" in evidence
        and re.fullmatch(
            r"(?:转专业报名学生|学生|你)?(?:可以|最多可以|可|能|最多)?(?:同时)?"
            r"(?:选择)?(?:填报|填|报)?(?:最多)?" + number + r"个(?:志愿专业|志愿|专业志愿)?",
            answer,
        )
    )


def compare(target, path):
    hits = fixed_hits()
    print(QUESTION, CHUNK, flush=True)
    passed = True
    with path.open("x", encoding="utf-8") as log:
        for backend in ("ollama", target):
            row = dict(backend=backend, question=QUESTION, chunk_id=CHUNK,
                       started_utc=datetime.now(timezone.utc).isoformat(), passed=False)
            try:
                client = (VLLMClient("11434", MODEL, "local-only")
                          if backend == "local-compat" else generation_client(backend))
                with client:
                    row["model"] = getattr(client, "model", MODEL)
                    if backend == "vllm":
                        check_vllm(client)
                        row["preflight"] = "anonymous_401_and_model_verified"
                    result = assess(QUESTION, hits, client)
                    row.update(action=result["action"], answer=result["answer"],
                               citations=result["citations"],
                               passed=passed_case(result, hits[0]["entity"]["text"]))
            except Exception as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(backend, row["model"], row["action"], row["answer"], flush=True)
            passed &= row["passed"]
    if not passed:
        raise SystemExit("至少一路回答未通过固定题数量或引用检查，请人工复核")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["local-compat", "vllm"], required=True)
    args = parser.parse_args()
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path("logs") / f"day18-{args.target}-{now}.jsonl"
    path.parent.mkdir(exist_ok=True)
    print(path, flush=True)
    compare(args.target, path)


if __name__ == "__main__":
    main()
